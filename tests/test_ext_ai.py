#
# This source file is part of the EdgeDB open source project.
#
# Copyright 2023-present MagicStack Inc. and the EdgeDB authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
import pathlib
import re
import textwrap
import unittest

import edgedb

from edb.common import assert_data_shape

from edb.server.protocol import ai_ext
from edb.testbase import http as tb


class TestExtAI(tb.BaseHttpExtensionTest):
    EXTENSIONS = ['pgvector', 'ai']
    BACKEND_SUPERUSER = True
    TRANSACTION_ISOLATION = False
    PARALLELISM_GRANULARITY = 'suite'

    SCHEMA = pathlib.Path(__file__).parent / 'schemas' / 'ext_ai.esdl'

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.mock_server = tb.MockHttpServer()
        cls.mock_server.start()
        base_url = cls.mock_server.get_base_url().rstrip("/")

        cls.mock_server.register_route_handler(
            "POST",
            base_url,
            "/v1/embeddings",
        )(cls.mock_api_embeddings)

        async def _setup():
            await cls.con.execute(cls.get_ai_config(base_url))

            await cls._wait_for_db_config('ext::ai::Config::providers')

        cls.loop.run_until_complete(_setup())

    @staticmethod
    def get_ai_config(base_url):
        return textwrap.dedent(f"""\
            CONFIGURE CURRENT DATABASE
            INSERT ext::ai::CustomProviderConfig {{
                name := 'custom::test',
                secret := 'very secret',
                api_url := '{base_url}/v1',
                api_style := ext::ai::ProviderAPIStyle.OpenAI,
            }};

            CONFIGURE CURRENT DATABASE
                SET ext::ai::Config::indexer_naptime := <duration>'100ms';
        """)

    @classmethod
    def tearDownClass(cls):
        cls.mock_server.stop()
        super().tearDownClass()

    @classmethod
    def get_setup_script(cls):
        res = super().get_setup_script()

        # HACK: As a debugging cycle hack, when RELOAD is true, we reload the
        # extension package from the file, so we can test without a bootstrap.
        RELOAD = False

        if RELOAD:
            root = pathlib.Path(__file__).parent.parent
            with open(root / 'edb/lib/ext/ai.edgeql') as f:
                contents = f.read()
            to_add = (
                '''
                drop extension package ai version '1.0';
                create extension ai;
            '''
                + contents
            )
            splice = '__internal_testmode := true;'
            res = res.replace(splice, splice + to_add)

        return res

    _embeddings_log: list[list[str]] = []

    @classmethod
    def mock_api_embeddings(
        cls,
        handler: tb.MockHttpServerHandler,
        request_details: tb.RequestDetails,
    ) -> tb.ResponseType:
        assert request_details.body is not None
        inputs: list[str] = json.loads(request_details.body)['input']
        cls._embeddings_log.append(inputs)
        # Produce a dummy embedding as the number of occurences of the first ten
        # letters of the alphabet.
        response_data = [
            {
                "object": "embedding",
                "index": 0,
                "embedding": [
                    input.count(chr(ord('a') + c))
                    for c in range(10)
                ],
            }
            for input in inputs
        ]
        return (
            json.dumps({
                "object": "list",
                "data": response_data,
            }),
            200,
        )

    async def test_ext_ai_indexing_01(self):
        # Index on non-computed pointer
        try:
            await self.con.execute(
                """
                insert Astronomy {
                    content := 'Skies on Mars are red'
                };
                insert Astronomy {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            await self.assert_query_result(
                '''
                select _ := ext::ai::to_context((select Astronomy))
                order by _
                ''',
                [
                    'Skies on Earth are blue',
                    'Skies on Mars are red',
                ],
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        with
                            result := ext::ai::search(
                                Astronomy, <array<float32>>$qv)
                        select
                            result.object {
                                content,
                                distance := result.distance,
                            }
                        order by
                            result.distance asc empty last
                            then result.object.content
                        ''',
                        [
                            {
                                'content': 'Skies on Earth are blue',
                                'distance': 0.3675444679663241,
                            },
                            {
                                'content': 'Skies on Mars are red',
                                'distance': 0.4284523933505918,
                            },
                        ],
                        variables={
                            "qv": [1 for i in range(10)],
                        }
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

    async def test_ext_ai_indexing_02(self):
        # Index on expression
        try:
            qry = '''
                with
                    result := ext::ai::search(
                        OnExpression, <array<float32>>$qv)
                select
                    result.object {
                        content,
                        content2,
                        distance := result.distance,
                    }
                order by
                    result.distance asc empty last
                    then result.object.content;
            '''
            qv = [1 for i in range(10)]

            await self.assert_query_result(
                """
                insert OnExpression {
                    content := 'Skies on Mars',
                    content2 := ' are red',
                };
                insert OnExpression {
                    content := 'Skies on Earth',
                    content2 := ' are blue',
                };
                """ + qry,
                [],
                variables=dict(qv=qv),
            )

            await self.assert_query_result(
                '''
                select _ := ext::ai::to_context((select OnExpression))
                order by _
                ''',
                [
                    'Skies on Earth are blue',
                    'Skies on Mars are red',
                ],
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        qry,
                        [
                            {
                                'content': 'Skies on Earth',
                                'content2': ' are blue',
                                'distance': 0.3675444679663241,
                            },
                            {
                                'content': 'Skies on Mars',
                                'content2': ' are red',
                                'distance': 0.4284523933505918,
                            },
                        ],
                        variables=dict(qv=qv),
                    )

            # updating an object should make it disappear from results.
            # (the read is done in the same tx, so there is no possible
            # race where the worker picks it up before the read)
            async for tr in self.try_until_succeeds(
                ignore=(
                    edgedb.TransactionConflictError,
                    edgedb.TransactionSerializationError,
                ),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        """
                        update OnExpression filter .content like '%Earth'
                        set { content2 := ' are often grey' };
                        """ + qry,
                        [
                            {
                                'content': 'Skies on Mars',
                                'content2': ' are red',
                                'distance': 0.4284523933505918,
                            },
                        ],
                        variables=dict(qv=qv),
                    )

        finally:
            await self.con.execute('''
                delete OnExpression;
            ''')

    async def test_ext_ai_indexing_03(self):
        # Index on computed pointer
        try:
            qry = '''
                with
                    result := ext::ai::search(
                        OnComputed, <array<float32>>$qv)
                select
                    result.object {
                        content,
                        content2,
                        distance := result.distance,
                    }
                order by
                    result.distance asc empty last
                    then result.object.content;
            '''
            qv = [1 for i in range(10)]

            await self.assert_query_result(
                """
                insert OnComputed {
                    content := 'Skies on Mars',
                    content2 := ' are red',
                };
                insert OnComputed {
                    content := 'Skies on Earth',
                    content2 := ' are blue',
                };
                """ + qry,
                [],
                variables=dict(qv=qv),
            )

            await self.assert_query_result(
                '''
                select _ := ext::ai::to_context((select OnComputed))
                order by _
                ''',
                [
                    'Skies on Earth are blue',
                    'Skies on Mars are red',
                ],
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        qry,
                        [
                            {
                                'content': 'Skies on Earth',
                                'content2': ' are blue',
                                'distance': 0.3675444679663241,
                            },
                            {
                                'content': 'Skies on Mars',
                                'content2': ' are red',
                                'distance': 0.4284523933505918,
                            },
                        ],
                        variables=dict(qv=qv),
                    )

            # updating an object should make it disappear from results.
            # (the read is done in the same tx, so there is no possible
            # race where the worker picks it up before the read)
            async for tr in self.try_until_succeeds(
                ignore=(
                    edgedb.TransactionConflictError,
                    edgedb.TransactionSerializationError,
                ),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        """
                        update OnComputed filter .content like '%Earth'
                        set { content2 := ' are often grey' };
                        """ + qry,
                        [
                            {
                                'content': 'Skies on Mars',
                                'content2': ' are red',
                                'distance': 0.4284523933505918,
                            },
                        ],
                        variables=dict(qv=qv),
                    )

        finally:
            await self.con.execute('''
                delete OnComputed;
            ''')

    async def test_ext_ai_indexing_04(self):
        # Inherited index
        try:
            await self.con.execute(
                """
                insert Star {
                    content := 'Skies on Mars are red'
                };
                insert Supernova {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            await self.assert_query_result(
                '''
                select _ := ext::ai::to_context((select Star))
                order by _
                ''',
                [
                    'Skies on Earth are blue',
                    'Skies on Mars are red',
                ],
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        with
                            result := ext::ai::search(
                                Star, <array<float32>>$qv)
                        select
                            result.object {
                                content,
                                distance := result.distance,
                            }
                        order by
                            result.distance asc empty last
                            then result.object.content
                        ''',
                        [
                            {
                                'content': 'Skies on Earth are blue',
                                'distance': 0.3675444679663241,
                            },
                            {
                                'content': 'Skies on Mars are red',
                                'distance': 0.4284523933505918,
                            },
                        ],
                        variables={
                            "qv": [1 for i in range(10)],
                        }
                    )

        finally:
            await self.con.execute('''
                delete Star;
                delete Supernova;
            ''')

    async def _assert_index_use(self, query, *args):
        def look(obj):
            if isinstance(obj, dict) and obj.get('plan_type') == "IndexScan":
                return any(
                    prop['title'] == 'index_name'
                    and f'ai::index' in prop['value']
                    for prop in obj.get('properties', [])
                )

            if isinstance(obj, dict):
                return any([look(v) for v in obj.values()])
            elif isinstance(obj, list):
                return any(look(v) for v in obj)
            else:
                return False

        async with self._run_and_rollback():
            await self.con.query_single(
                'select _set_config("enable_seqscan", "off")'
            )
            plan = await self.con.query_json(f'analyze {query};', *args)
        if not look(json.loads(plan)):
            raise AssertionError(f'query did not use ext::ai::index index')

    async def test_ext_ai_indexing_05(self):
        # Index use
        qv = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0]

        await self._assert_index_use(
            f'''
            with vector := <array<float32>>$0
            select ext::ai::search(OnExpression, vector) limit 5;
            ''',
            qv,
        )
        await self._assert_index_use(
            f'''
            with vector := <array<float32>>$0
            select ext::ai::search(OnExpression, vector).object limit 5;
            ''',
            qv,
        )
        await self._assert_index_use(
            f'''
            select ext::ai::search(OnExpression, <array<float32>>$0) limit 5;
            ''',
            qv,
        )

        await self._assert_index_use(
            f'''
            with vector := <array<float32>><json>$0
            select ext::ai::search(OnExpression, vector) limit 5;
            ''',
            json.dumps(qv),
        )
        await self._assert_index_use(
            f'''
            select ext::ai::search(OnExpression, <array<float32>><json>$0)
            limit 5;
            ''',
            json.dumps(qv),
        )

    async def test_ext_ai_indexing_05f(self):
        async with self._run_and_rollback():
            await self.con.execute('''
                alter type Astronomy
                drop index
                  ext::ai::index(embedding_model := 'text-embedding-test')
                on (.content);
            ''')

            qv = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0]

            await self._assert_index_use(
                f'''
                with vector := <array<float32>>$0
                select ext::ai::search(OnExpression, vector) limit 5;
                ''',
                qv,
            )

    async def test_ext_ai_indexing_06(self):
        # Index on mixed inherited types
        try:
            await self.con.execute(
                """
                insert Astronomy {
                    content := 'Skies on Venus are orange'
                };
                insert OnExpression {
                    content := 'Skies on Mars',
                    content2 := ' are red',
                };
                insert OnComputed {
                    content := 'Skies on Pluto',
                    content2 := ' are black and starry',
                };
                insert Star {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        with
                            result := ext::ai::search(
                                Astronomy, <array<float32>>$qv)
                        select
                            result.object {
                                content,
                                distance := result.distance,
                            }
                        order by
                            result.distance asc empty last
                            then result.object.content
                        ''',
                        [
                            {
                                'content': (
                                    'Skies on Pluto'
                                ),
                                'distance': 0.3545027756320972,
                            },
                            {
                                'content': 'Skies on Earth are blue',
                                'distance': 0.3675444679663241,
                            },
                            {
                                'content': 'Skies on Mars',
                                'distance': 0.4284523933505918,
                            },
                            {
                                'content': 'Skies on Venus are orange',
                                'distance': 0.4606401100294063,
                            },
                        ],
                        variables={
                            "qv": [1 for i in range(10)],
                        }
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

    async def test_ext_ai_batch_embeddings_01(self):
        # Content that can be batched without being truncated
        #
        # Note:
        #   ai_ext.py: TestTokenizer counts each char as a separate token
        #   ext_ai.esdl: TestEmbeddingModel has a max input token length 100
        #   ext_ai.esdl: TestEmbeddingModel has a max batch token length 500

        content_prefix = 'batch_01_'
        entry_count = 20

        contents = [
            f"{content_prefix}{str(n).zfill(3)}{'a' * (50 + n)}"
            for n in range(entry_count)
        ]

        expected_batches = [
            [19, 0, 1, 2, 3, 4, 5],
            [18, 6, 7, 8, 9, 10],
            [17, 11, 12, 13, 14, 15],
            [16],
        ]

        try:
            await self.con.execute(
                f"""
                for c in {{{", ".join(f'"{c}"' for c in contents)}}}
                    insert Astronomy {{ content := c }};
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        select count(
                            ext::ai::search(Astronomy, <array<float32>>$qv)
                        )
                        ''',
                        [entry_count],
                        variables={"qv": [1 for i in range(10)]}
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

        # Check embeddings were batched correctly
        current_requests = [
            embeddings_request
            for embeddings_request in TestExtAI._embeddings_log
            if any(
                entry.startswith(content_prefix)
                for entry in embeddings_request
            )
        ]

        prefix_length = len(content_prefix)
        actual_batches = [
            [
                int(entry[prefix_length:prefix_length + 3])
                for entry in embeddings_request
            ]
            for embeddings_request in current_requests
        ]

        assert_data_shape.assert_data_shape(
            actual_batches,
            expected_batches,
            self.fail,
            message='Embeddings not batched correctly.'
        )

    async def test_ext_ai_batch_embeddings_02(self):
        # Content that can be batched, some entries are too long
        #
        # Note:
        #   ai_ext.py: TestTokenizer counts each char as a separate token
        #   ext_ai.esdl: TestEmbeddingModel has a max input token length 100
        #   ext_ai.esdl: TestEmbeddingModel has a max batch token length 500

        content_prefix = 'batch_02_'
        short_entry_count = 10
        long_entry_count = 10

        # 10 entries to get embeddings and 10 entries which are too long
        contents = (
            [
                f"{content_prefix}{str(n).zfill(3)}{'a' * (50 + n)}"
                for n in range(short_entry_count)
            ]
            + [
                f"{content_prefix}{str(n).zfill(3)}{'a' * (200 + n)}"
                for n in range(
                    short_entry_count,
                    short_entry_count + long_entry_count
                )
            ]
        )

        expected_batches = [
            [9, 0, 1, 2, 3, 4, 5],
            [8, 6, 7],
        ]

        try:
            await self.con.execute(
                f"""
                for c in {{{", ".join(f'"{c}"' for c in contents)}}}
                    insert Astronomy {{ content := c }};
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        select count(
                            ext::ai::search(Astronomy, <array<float32>>$qv)
                        )
                        ''',
                        [short_entry_count],
                        variables={"qv": [1 for i in range(10)]}
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

        # Check embeddings were batched correctly
        current_requests = [
            embeddings_request
            for embeddings_request in TestExtAI._embeddings_log
            if any(
                entry.startswith(content_prefix)
                for entry in embeddings_request
            )
        ]

        prefix_length = len(content_prefix)
        actual_batches = [
            [
                int(entry[prefix_length:prefix_length + 3])
                for entry in embeddings_request
            ]
            for embeddings_request in current_requests
        ]

        assert_data_shape.assert_data_shape(
            actual_batches,
            expected_batches,
            self.fail,
            message='Embeddings not batched correctly.'
        )

    async def test_ext_ai_batch_embeddings_03(self):
        # Content that can be batched, some entries to be truncated
        #
        # Note:
        #   ai_ext.py: TestTokenizer counts each char as a separate token
        #   ext_ai.esdl: TestEmbeddingModel has a max input token length 100
        #   ext_ai.esdl: TestEmbeddingModel has a max batch token length 500

        content_prefix = 'batch_03_'
        short_entry_count = 10
        long_entry_count = 10

        # 10 entries to get embeddings and 10 entries which are too long
        contents = (
            [
                f"{content_prefix}{str(n).zfill(3)}{'a' * (50 + n)}"
                for n in range(short_entry_count)
            ]
            + [
                f"{content_prefix}{str(n).zfill(3)}{'a' * (200 + n)}"
                for n in range(
                    short_entry_count,
                    short_entry_count + long_entry_count
                )
            ]
        )

        expected_batches = [
            [19, 0, 1, 2, 3, 4, 5],
            [18, 6, 7, 8, 9, 10],
            [17, 11, 12, 13, 14],
            [16, 15],
        ]

        try:
            await self.con.execute(
                f"""
                for c in {{{", ".join(f'"{c}"' for c in contents)}}}
                    insert Truncated {{ content := c }};
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        select count(
                            ext::ai::search(Truncated, <array<float32>>$qv)
                        )
                        ''',
                        [short_entry_count + long_entry_count],
                        variables={"qv": [1 for i in range(10)]}
                    )

        finally:
            await self.con.execute('''
                delete Truncated;
            ''')

        # Check embeddings were batched correctly
        current_requests = [
            embeddings_request
            for embeddings_request in TestExtAI._embeddings_log
            if any(
                entry.startswith(content_prefix)
                for entry in embeddings_request
            )
        ]

        prefix_length = len(content_prefix)
        actual_batches = [
            [
                int(entry[prefix_length:prefix_length + 3])
                for entry in embeddings_request
            ]
            for embeddings_request in current_requests
        ]

        assert_data_shape.assert_data_shape(
            actual_batches,
            expected_batches,
            self.fail,
            message='Embeddings not batched correctly.'
        )

    async def test_ext_ai_index_custom_dimensions(self):
        await self.assert_query_result(
            """
            WITH
                Index := (
                    SELECT (
                        SELECT schema::ObjectType
                        FILTER .name = 'default::CustomDimensions').indexes
                    FILTER
                        .name = 'ext::ai::index'
                )
            SELECT
                Index {
                    annotations: {
                        @value
                    }
                    FILTER
                        .name = 'ext::ai::embedding_dimensions'
                }
            """,
            [{
                "annotations": [{
                    "@value": "9",
                }],
            }],
        )

    async def test_ext_ai_text_search_01(self):
        try:
            await self.con.execute(
                """
                insert Astronomy {
                    content := 'Skies on Venus are orange'
                };
                insert Astronomy {
                    content := 'Skies on Mars are red'
                };
                insert Astronomy {
                    content := 'Skies on Pluto are black and starry'
                };
                insert Astronomy {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        r'''
                        with
                            result := ext::ai::search(
                                Astronomy, <str>$qv)
                        select
                            result.object {
                                content,
                                distance := result.distance,
                            }
                        order by
                            result.distance asc empty last
                            then result.object.content
                        ''',
                        [
                            {
                                'content': 'Skies on Earth are blue',
                                'distance': 0.09861218113400261,
                            },
                            {
                                'content': 'Skies on Venus are orange',
                                'distance': 0.11303140601637596,
                            },
                            {
                                'content': 'Skies on Mars are red',
                                'distance': 0.14066215115268055,
                            },
                            {
                                'content': (
                                    'Skies on Pluto are black and starry'
                                ),
                                'distance': 0.32063377951324246,
                            },
                        ],
                        variables={
                            "qv": "Nice weather",
                        }
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

    async def test_ext_ai_text_search_02(self):
        # Ai text search calls batch their embeddings requests
        # with short inputs
        #
        # Some parameters are repeated.
        query_prefix = 'text_search_02_'

        try:
            await self.con.execute(
                """
                insert Astronomy {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        f'''
                        select (
                            assert_single(ext::ai::search(
                                Astronomy, <str>$qa
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, <str>$qa
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, <str>$qb
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, <str>$qb
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, <str>$qb
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, <str>$qc
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, '{query_prefix + "Always night"}'
                            ).distance),
                            assert_single(ext::ai::search(
                                Astronomy, '{query_prefix + "Always night"}'
                            ).distance),
                        )
                        ''',
                        [(
                            0.10778218378080595,
                            0.10778218378080595,
                            0.350480947161671,
                            0.350480947161671,
                            0.350480947161671,
                            0.1513315752084945,
                            0.16085360832172635,
                            0.16085360832172635,
                        )],
                        variables={
                            "qa": query_prefix + "Nice weather",
                            "qb": query_prefix + "Lots of clouds",
                            "qc": query_prefix + "Dust everywhere",
                        }
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

        # Check search embeddings were batched correctly
        current_requests = [
            embeddings_request
            for embeddings_request in TestExtAI._embeddings_log
            if any(
                entry.startswith(query_prefix)
                for entry in embeddings_request
            )
        ]

        prefix_length = len(query_prefix)
        actual_batches = [
            [
                entry[prefix_length:]
                for entry in embeddings_request
            ]
            for embeddings_request in current_requests
        ]

        # These will be embedded repeatedly in try_until_succeeds
        expected_batches = [[
            "Dust everywhere",
            "Always night",
            "Always night",
            "Nice weather",
            "Lots of clouds",
        ]]
        expected_batches = (
            expected_batches * (len(actual_batches) // len(expected_batches))
        )

        assert_data_shape.assert_data_shape(
            actual_batches,
            expected_batches,
            self.fail,
            message='Embeddings not batched correctly.'
        )

    async def test_ext_ai_text_search_03(self):
        # Ai text search calls batch their embeddings requests
        # with long inputs, no truncation needed
        #
        # Note:
        #   ai_ext.py: TestTokenizer counts each char as a separate token
        #   ext_ai.esdl: TestEmbeddingModel has a max input token length 100
        #   ext_ai.esdl: TestEmbeddingModel has a max batch token length 500
        query_prefix = 'text_search_03_'
        entry_count = 20

        queries = [
            f"{query_prefix}{str(n).zfill(3)}{'a' * (50 + n)}"
            for n in range(entry_count)
        ]

        try:
            await self.con.execute(
                """
                insert Astronomy {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        f'''
                        select ({
                            ", ".join(
                                f"assert_single(ext::ai::search("
                                f"    Astronomy, <str>${n}"
                                f").distance)"
                                for n in range(len(queries))
                            )
                        })
                        ''',
                        [(
                            0.4663014891358067,
                            0.4669372419132616,
                            0.4675494836157368,
                            0.46813949300135127,
                            0.46870845787047366,
                            0.469257483000719,
                            0.4697875972666343,
                            0.47029976004002993,
                            0.4707948669542362,
                            0.4712737551047398,
                            0.471737207749386,
                            0.472185958563376,
                            0.47262069549743413,
                            0.4730420642816191,
                            0.47345067161213195,
                            0.47384708805405473,
                            0.4742318506890981,
                            0.4746054655340881,
                            0.4749684097530038,
                            0.4753211336828156,
                        )],
                        variables=tuple(queries)
                    )

        finally:
            await self.con.execute('''
                delete Astronomy;
            ''')

        # Check search embeddings were batched correctly
        current_requests = [
            embeddings_request
            for embeddings_request in TestExtAI._embeddings_log
            if any(
                entry.startswith(query_prefix)
                for entry in embeddings_request
            )
        ]

        prefix_length = len(query_prefix)
        actual_batches = [
            [
                int(entry[prefix_length:prefix_length + 3])
                for entry in embeddings_request
            ]
            for embeddings_request in current_requests
        ]

        # These will be embedded repeatedly in try_until_succeeds
        expected_batches = [
            [19, 0, 1, 2, 3, 4],
            [18, 5, 6, 7, 8, 9],
            [17, 10, 11, 12, 13, 14],
            [16, 15],
        ]
        expected_batches = (
            expected_batches * (len(actual_batches) // len(expected_batches))
        )

        assert_data_shape.assert_data_shape(
            actual_batches,
            expected_batches,
            self.fail,
            message='Embeddings not batched correctly.'
        )

    async def test_ext_ai_text_search_04(self):
        # Ai text search calls batch their embeddings requests
        # with long inputs, and truncation needed
        #
        # Note:
        #   ai_ext.py: TestTokenizer counts each char as a separate token
        #   ext_ai.esdl: TestEmbeddingModel has a max input token length 100
        #   ext_ai.esdl: TestEmbeddingModel has a max batch token length 500
        query_prefix = 'text_search_04_'
        short_entry_count = 10
        long_entry_count = 10

        # 10 entries to get embeddings and 10 entries which are too long
        contents = (
            [
                f"{query_prefix}{str(n).zfill(3)}{'a' * (50 + n)}"
                for n in range(short_entry_count)
            ]
            + [
                f"{query_prefix}{str(n).zfill(3)}{'a' * (200 + n)}"
                for n in range(
                    short_entry_count,
                    short_entry_count + long_entry_count
                )
            ]
        )

        try:
            await self.con.execute(
                """
                insert Truncated {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            async for tr in self.try_until_succeeds(
                ignore=(AssertionError,),
                timeout=30.0,
            ):
                async with tr:
                    await self.assert_query_result(
                        f'''
                        select ({
                            ", ".join(
                                f"assert_single(ext::ai::search("
                                f"    Truncated, <str>${n}"
                                f").distance)"
                                for n in range(len(contents))
                            )
                        })
                        ''',
                        [(
                            0.4663014891358067,
                            0.4669372419132616,
                            0.4675494836157368,
                            0.46813949300135127,
                            0.46870845787047366,
                            0.469257483000719,
                            0.4697875972666343,
                            0.47029976004002993,
                            0.4707948669542362,
                            0.4712737551047398,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                            0.47914243469471374,
                        )],
                        variables=tuple(contents)
                    )

        finally:
            await self.con.execute('''
                delete Truncated;
            ''')

        # Check search embeddings were batched correctly
        current_requests = [
            embeddings_request
            for embeddings_request in TestExtAI._embeddings_log
            if any(
                entry.startswith(query_prefix)
                for entry in embeddings_request
            )
        ]

        prefix_length = len(query_prefix)
        actual_batches = [
            [
                int(entry[prefix_length:prefix_length + 3])
                for entry in embeddings_request
            ]
            for embeddings_request in current_requests
        ]

        # These will be embedded repeatedly in try_until_succeeds
        expected_batches = [
            [19, 0, 1, 2, 3, 4],
            [18, 5, 6, 7, 8, 9],
            [17, 10, 11, 12, 13],
            [16, 14, 15],
        ]
        expected_batches = (
            expected_batches * (len(actual_batches) // len(expected_batches))
        )

        assert_data_shape.assert_data_shape(
            actual_batches,
            expected_batches,
            self.fail,
            message='Embeddings not batched correctly.'
        )

    async def test_ext_ai_text_search_05(self):
        # Ai text search calls batch their embeddings requests
        # with long inputs, and truncation not allowed
        #
        # Note:
        #   ai_ext.py: TestTokenizer counts each char as a separate token
        #   ext_ai.esdl: TestEmbeddingModel has a max input token length 100
        #   ext_ai.esdl: TestEmbeddingModel has a max batch token length 500
        query_prefix = 'text_search_05_'
        short_entry_count = 10
        long_entry_count = 10

        # 10 entries to get embeddings and 10 entries which are too long
        contents = (
            [
                f"{query_prefix}{str(n).zfill(3)}{'a' * (50 + n)}"
                for n in range(short_entry_count)
            ]
            + [
                f"{query_prefix}{str(n).zfill(3)}{'a' * (200 + n)}"
                for n in range(
                    short_entry_count,
                    short_entry_count + long_entry_count
                )
            ]
        )

        try:
            await self.con.execute(
                """
                insert Astronomy {
                    content := 'Skies on Earth are blue'
                };
                """,
            )

            async with self.assertRaisesRegexTx(
                edgedb.QueryError,
                r"Search text exceeds maximum input token length: "
                r"text_search_05_"
            ):
                await self.con.execute(
                    f'''
                    select ({
                        ", ".join(
                            f"assert_single(ext::ai::search("
                            f"    Astronomy, <str>${n}"
                            f").distance)"
                            for n in range(len(contents))
                        )
                    })
                    ''',
                    *contents
                )

        finally:
            await self.con.execute('''
                delete Truncated;
            ''')


class CharacterTokenizer(ai_ext.Tokenizer):
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def encode_padding(self) -> int:
        return 0

    def decode(self, tokens: list[int]) -> str:
        return str(chr(t) for t in tokens)


class TestExtAIUtils(unittest.TestCase):

    def test_batch_embeddings_inputs_01(self):
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                [],
                10,
                None,
            ),
            [],
        )
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                ['1', '22', '333', '4444'],
                10,
                None,
            ),
            [([3, 0, 1, 2], 10)],
        )
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                ['1', '22', '333', '4444', '55555'],
                10,
                None,
            ),
            [
                ([4, 0, 1], 8),
                ([3, 2], 7),
            ],
        )
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                ['1', '22', '333', '4444', '55555', '666666'],
                10,
                None,
            ),
            [
                ([5, 0, 1], 9),
                ([4, 2], 8),
                ([3], 4),
            ],
        )
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                ['1', '22', '333', '4444', '55555', '666666'],
                10,
                None,
            ),
            [
                ([5, 0, 1], 9),
                ([4, 2], 8),
                ([3], 4),
            ],
        )
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                ['1', '22', '333', '4444', '55555', '121212121212'],
                10,
                None,
            ),
            [
                ([4, 0, 1], 8),
                ([3, 2], 7),
            ],
        )
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                [
                    '1',
                    '22',
                    '333',
                    '4444',
                    '55555',
                    '666666',
                    '7777777',
                    '88888888',
                ],
                12,
                3,
            ),
            [
                ([7, 0, 1], 11),
                ([6, 2], 10),
                ([5, 3], 10),
                ([4], 5),
            ],
        )
        # Text is alphabetically ordered to ensure consistent batching
        self.assertEqual(
            ai_ext._batch_embeddings_inputs(
                CharacterTokenizer(),
                ['AAA', 'CCC', 'EEE', 'BBB', 'DDD'],
                10,
                None,
            ),
            [
                ([2, 0, 3], 9),
                ([4, 1], 6),
            ],
        )


class _FakeHttpResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    @property
    def text(self):
        return self._payload

    def bytes(self):
        return self._payload.encode()


class _FakeHttpClient:
    # Records the request a provider sends and returns a canned response.
    def __init__(self, response):
        self._response = response
        self.headers = None
        self.base_url = None
        self.calls = []

    def with_context(self, *, headers, base_url):
        self.headers = headers
        self.base_url = base_url
        return self

    async def post(self, endpoint, *, json):
        self.calls.append((endpoint, json))
        return self._response


class TestExtAIVoyage(unittest.IsolatedAsyncioTestCase):

    DEFAULT_URL = 'https://api.voyageai.com/v1'

    def _provider(self, *, secret='pa-test', api_url=DEFAULT_URL):
        return ai_ext.ProviderConfig(
            name='builtin::voyageai',
            display_name='Voyage AI by MongoDB',
            api_url=api_url,
            client_id='',
            secret=secret,
            api_style=ai_ext.ApiStyle.VoyageAI,
        )

    def _contextualized_response(self, chunks_per_document):
        return _FakeHttpResponse(200, json.dumps({
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "index": doc_index,
                    "data": [
                        {
                            "object": "embedding",
                            "index": chunk_index,
                            "embedding": [float(doc_index), float(chunk_index)],
                            "text": "chunk",
                        }
                        for chunk_index in range(chunks)
                    ],
                }
                for doc_index, chunks in enumerate(chunks_per_document)
            ],
        }))

    async def _embed(self, provider, model, inputs, client, **kwargs):
        kwargs.setdefault('input_type', 'document')
        return await ai_ext._generate_embeddings(
            provider, model, inputs, kwargs.pop('shortening', None), None,
            client, **kwargs,
        )

    async def test_ext_ai_voyage_contextualized_document(self):
        # The API answers 400 to auto-chunking with nested inputs, so a
        # document is a flat string.
        client = _FakeHttpClient(self._contextualized_response([1, 1]))
        result = await self._embed(
            self._provider(), 'voyage-context-4', ['doc a', 'doc b'], client,
        )

        endpoint, params = client.calls[0]
        self.assertEqual(endpoint, '/contextualizedembeddings')
        self.assertEqual(params['inputs'], ['doc a', 'doc b'])
        self.assertEqual(params['input_type'], 'document')
        self.assertIs(params['enable_auto_chunking'], True)
        self.assertEqual(params['chunk_size'], 32_000)
        self.assertNotIn('truncation', params)
        self.assertEqual(
            result.provider_cfg.get_embeddings_from_result(
                result.data.embeddings
            ),
            [[0.0, 0.0], [1.0, 0.0]],
        )
        self.assertEqual(
            [e['index'] for e in json.loads(result.data.embeddings)['data']],
            [0, 1],
        )

    async def test_ext_ai_voyage_contextualized_query(self):
        # The API answers 400 to auto-chunking without `document` input type.
        client = _FakeHttpClient(self._contextualized_response([1]))
        await self._embed(
            self._provider(), 'voyage-context-4', ['what is it'], client,
            input_type='query',
        )

        _, params = client.calls[0]
        self.assertEqual(params['inputs'], [['what is it']])
        self.assertEqual(params['input_type'], 'query')
        self.assertNotIn('enable_auto_chunking', params)
        self.assertNotIn('chunk_size', params)

    async def test_ext_ai_voyage_contextualized_many_chunks(self):
        # An input is one embedding, so a split document must not be
        # flattened into the embeddings of the inputs after it.
        client = _FakeHttpClient(self._contextualized_response([2, 1]))
        result = await self._embed(
            self._provider(), 'voyage-context-4', ['long', 'short'], client,
        )

        self.assertIsInstance(result.data, ai_ext.rs.Error)
        self.assertFalse(result.data.retry)
        self.assertIn('2 chunks', result.data.message)

    async def test_ext_ai_voyage_embeddings_request(self):
        client = _FakeHttpClient(_FakeHttpResponse(200, json.dumps({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
        })))
        await self._embed(
            self._provider(), 'voyage-4', ['hi'], client,
            shortening=256, input_type=None,
        )

        endpoint, params = client.calls[0]
        self.assertEqual(endpoint, '/embeddings')
        self.assertEqual(
            params,
            {
                'input': ['hi'],
                'model': 'voyage-4',
                'truncation': False,
                'output_dimension': 256,
            },
        )

    async def test_ext_ai_voyage_headers(self):
        # Voyage requires the model in a header of every request, equal to
        # the model in the body, for both endpoints.
        ok = _FakeHttpResponse(200, json.dumps({"data": []}))
        for model in ('voyage-4', 'voyage-context-4'):
            with self.subTest(model=model):
                client = _FakeHttpClient(ok)
                await self._embed(self._provider(), model, ['hi'], client)

                _, params = client.calls[0]
                self.assertEqual(client.headers['X-Voyage-Model'], model)
                self.assertEqual(params['model'], model)
                self.assertRegex(
                    client.headers['X-Voyage-Wrapper'], r'^gel/[^/|]+$'
                )
                # The User-Agent is left to the HTTP client of the server.
                self.assertNotIn('User-Agent', client.headers)

    async def test_ext_ai_voyage_error(self):
        client = _FakeHttpClient(_FakeHttpResponse(
            400, json.dumps({"detail": "Model nope is not supported."}),
        ))
        result = await self._embed(
            self._provider(), 'nope', ['hi'], client,
        )
        self.assertEqual(result.provider_cfg.name, 'builtin::voyageai')
        self.assertEqual(
            result.data.message,
            'API call to generate embeddings failed with status 400: '
            'Model nope is not supported.',
        )
        self.assertFalse(result.data.retry)

        # A body that is not a Voyage error is reported as it is.
        client = _FakeHttpClient(_FakeHttpResponse(429, 'slow down'))
        result = await self._embed(
            self._provider(), 'voyage-4', ['hi'], client,
        )
        self.assertTrue(result.data.retry)
        self.assertTrue(result.data.message.endswith('429: slow down'))

    async def test_ext_ai_voyage_api_url(self):
        ok = _FakeHttpResponse(200, json.dumps({"data": []}))
        cases = [
            # `al-` keys use the MongoDB host by default.
            ('al-key', self.DEFAULT_URL, 'https://ai.mongodb.com/v1'),
            ('pa-key', self.DEFAULT_URL, self.DEFAULT_URL),
            # An explicit API URL always wins.
            ('al-key', 'https://proxy.test/v1', 'https://proxy.test/v1'),
        ]
        for secret, api_url, expected in cases:
            with self.subTest(secret=secret, api_url=api_url):
                client = _FakeHttpClient(ok)
                await self._embed(
                    self._provider(secret=secret, api_url=api_url),
                    'voyage-4', ['hi'], client,
                )
                self.assertEqual(client.base_url, expected)

    def test_ext_ai_voyage_batching(self):
        tokenizer = ai_ext.get_model_tokenizer(
            'builtin::voyageai', 'voyage-4'
        )
        self.assertIsInstance(tokenizer, ai_ext.VoyageAITokenizer)

        texts = [
            ('aa', True),
            ('bb', True),
            ('cc', True),
            ('abcdefgh', True),   # too long, truncated
            ('longlong', False),  # too long, excluded
        ]
        batches, excluded = ai_ext.batch_texts(
            texts,
            tokenizer,
            max_input_tokens=5,
            max_batch_tokens=1000,
            max_batch_size=2,
        )

        self.assertEqual(excluded, [4])
        by_index = {
            entry.input_index: entry.input_text
            for batch in batches for entry in batch.entries
        }
        self.assertEqual(
            by_index, {0: 'aa', 1: 'bb', 2: 'cc', 3: 'abcde'}
        )
        self.assertTrue(all(len(batch.entries) <= 2 for batch in batches))

        # The token limit of a request splits the batches as well.
        batches, _ = ai_ext.batch_texts(
            [('aaaa', False)] * 5,
            tokenizer,
            max_input_tokens=5,
            max_batch_tokens=10,
            max_batch_size=1000,
        )
        self.assertEqual([len(batch.entries) for batch in batches], [2, 2, 1])

    def test_ext_ai_voyage_model_limits(self):
        # A model whose batch limit is below its input limit would silently
        # lose the inputs between the two. Dimensions above 1024 would not
        # match what Voyage returns without `output_dimension`.
        schema = (
            pathlib.Path(ai_ext.__file__).parent.parent.parent
            / 'lib' / 'ext' / 'ai.edgeql'
        ).read_text()
        models = re.findall(
            r'create abstract type ext::ai::Voyage\w+EmbedModel'
            r'(.*?)\n    \};',
            schema,
            flags=re.S,
        )
        self.assertGreaterEqual(len(models), 12)
        for model in models:
            anns = dict(re.findall(
                r'ext::ai::(embedding_model_\w+) := "(\w+)"', model
            ))
            self.assertGreaterEqual(
                int(anns['embedding_model_max_batch_tokens']),
                int(anns['embedding_model_max_input_tokens']),
            )
            self.assertEqual(anns['embedding_model_max_batch_size'], '1000')
            self.assertEqual(
                anns['embedding_model_max_output_dimensions'], '1024'
            )
