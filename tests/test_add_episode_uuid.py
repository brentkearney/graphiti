"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j.operations.episode_node_ops import Neo4jEpisodeNodeOperations
from graphiti_core.driver.neo4j.operations.graph_ops import Neo4jGraphMaintenanceOperations
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.tracer import NoOpTracer
from tests.helpers_test import group_id
from tests.llm_runtime_helpers import make_llm_runtime

pytest_plugins = ('pytest_asyncio',)


@pytest.fixture
def empty_extraction_llm_client():
    """LLM mock that extracts nothing, so add_episode's real pipeline runs LLM-free."""
    llm = Mock(spec=LLMClient)
    llm.generate_response = AsyncMock(
        return_value={'extracted_entities': [], 'edges': [], 'entity_resolutions': []}
    )
    return llm


@pytest.fixture
def null_embedder():
    embedder = Mock(spec=EmbedderClient)
    embedder.create = AsyncMock(return_value=[0.0] * 1024)
    embedder.create_batch = AsyncMock(return_value=[])
    return embedder


@pytest.fixture
def null_cross_encoder():
    return Mock(spec=CrossEncoderClient)


def make_graphiti(graph_driver, llm, embedder, cross_encoder) -> Graphiti:
    return Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(llm),
        embedder=embedder,
        cross_encoder=cross_encoder,
    )


def scoped_driver(graphiti: Graphiti):
    """The driver add_episode wrote through: group_id routes to its own graph on FalkorDB."""
    return graphiti._resolve_request_scope(group_id)[1]


@pytest.mark.asyncio
async def test_add_episode_with_fresh_uuid_creates_episode(
    graph_driver, empty_extraction_llm_client, null_embedder, null_cross_encoder
):
    """A client-supplied uuid that does not exist yet must CREATE the episode
    with exactly that uuid instead of raising NodeNotFoundError."""
    graphiti = make_graphiti(
        graph_driver, empty_extraction_llm_client, null_embedder, null_cross_encoder
    )
    supplied_uuid = str(uuid4())

    result = await graphiti.add_episode(
        name='fresh-uuid episode',
        episode_body='episode created with a client-supplied uuid',
        source_description='test',
        reference_time=datetime.now(UTC),
        source=EpisodeType.text,
        group_id=group_id,
        uuid=supplied_uuid,
    )

    assert result.episode.uuid == supplied_uuid
    stored = await graphiti.nodes.episode.get_by_uuid(supplied_uuid, group_id=group_id)
    assert stored.uuid == supplied_uuid
    assert stored.name == 'fresh-uuid episode'
    assert stored.content == 'episode created with a client-supplied uuid'
    assert stored.group_id == group_id


@pytest.mark.asyncio
async def test_add_episode_with_existing_uuid_reprocesses_in_place(
    graph_driver, empty_extraction_llm_client, null_embedder, null_cross_encoder
):
    """Upstream semantics preserved: an existing uuid loads the stored episode
    (its stored content wins) and does not create a duplicate node."""
    graphiti = make_graphiti(
        graph_driver, empty_extraction_llm_client, null_embedder, null_cross_encoder
    )
    now = datetime.now(UTC)
    stored = await graphiti.add_episode(
        name='stored episode',
        episode_body='stored content',
        source_description='test',
        reference_time=now,
        source=EpisodeType.text,
        group_id=group_id,
    )
    existing_uuid = stored.episode.uuid

    result = await graphiti.add_episode(
        name='ignored name',
        episode_body='ignored body',
        source_description='test',
        reference_time=now,
        source=EpisodeType.text,
        group_id=group_id,
        uuid=existing_uuid,
    )

    assert result.episode.uuid == existing_uuid
    assert result.episode.content == 'stored content'
    records, _, _ = await scoped_driver(graphiti).execute_query(
        'MATCH (e:Episodic {uuid: $uuid}) RETURN count(e) AS n',
        uuid=existing_uuid,
    )
    assert records[0]['n'] == 1


class OwnedElsewhereDriver:
    """A shared-database driver (Neo4j-like): one episode exists, and group-b owns it."""

    provider = GraphProvider.NEO4J

    def __init__(self, owner_group: str, owned_uuid: str):
        self.owner_group = owner_group
        self.owned_uuid = owned_uuid
        self.queries: list[str] = []
        self.episode_node_ops = Neo4jEpisodeNodeOperations()
        self.graph_ops = Neo4jGraphMaintenanceOperations()

    async def execute_query(self, query: str, **params):
        self.queries.append(query)
        if 'MERGE' in query or 'SET ' in query:
            return [], None, None
        if 'RETURN DISTINCT n.group_id AS group_id' in query:
            if params.get('uuid') == self.owned_uuid:
                return [{'group_id': self.owner_group}], None, None
            return [], None, None
        if params.get('uuid') == self.owned_uuid and (
            params.get('group_id') in (None, self.owner_group)
        ):
            now = datetime(2026, 1, 1, tzinfo=UTC)
            record = {
                'uuid': self.owned_uuid,
                'name': 'owned',
                'group_id': self.owner_group,
                'created_at': now,
                'source': EpisodeType.text.value,
                'source_description': 'test',
                'content': 'owned content',
                'valid_at': now,
                'entity_edges': [],
            }
            return [record], None, None
        return [], None, None

    def writes(self) -> list[str]:
        return [query for query in self.queries if 'MERGE' in query or 'SET ' in query]


def graphiti_over(driver, concurrent: bool) -> Graphiti:
    graphiti = Graphiti.__new__(Graphiti)
    graphiti.tracer = NoOpTracer()
    graphiti._resolve_request_scope = lambda gid: (gid, driver, object())  # type: ignore[method-assign]
    graphiti._concurrent_ingestion_enabled = lambda gid: concurrent  # type: ignore[method-assign]
    return graphiti


async def add_with_uuid(graphiti: Graphiti, supplied_uuid: str, gid: str):
    return await graphiti.add_episode(
        name='episode',
        episode_body='caller content',
        source_description='test',
        reference_time=datetime(2026, 1, 1, tzinfo=UTC),
        group_id=gid,
        uuid=supplied_uuid,
    )


@pytest.mark.asyncio
async def test_sequential_add_episode_rejects_uuid_owned_by_another_group():
    """The uuid exists in group-b. Creating it for group-a would re-home group-b's episode
    on shared-database backends, so add_episode must raise and write nothing."""
    driver = OwnedElsewhereDriver('group-b', 'episode-b')
    graphiti = graphiti_over(driver, concurrent=False)

    with pytest.raises(NodeNotFoundError, match='episode-b'):
        await add_with_uuid(graphiti, 'episode-b', 'group-a')

    assert driver.writes() == []


@pytest.mark.asyncio
async def test_concurrent_add_episode_accepts_unused_uuid():
    """An unused uuid passes the pre-check and reaches the scheduler with that uuid."""
    driver = OwnedElsewhereDriver('group-b', 'episode-b')
    graphiti = graphiti_over(driver, concurrent=True)
    ingestor = Mock()
    ingestor.add_episode = AsyncMock(return_value='scheduled')
    graphiti._get_concurrent_ingestor = lambda: ingestor  # type: ignore[method-assign]

    result = await add_with_uuid(graphiti, 'unused-uuid', 'group-a')

    assert result == 'scheduled'
    assert ingestor.add_episode.await_args.kwargs['uuid'] == 'unused-uuid'
    assert driver.writes() == []
