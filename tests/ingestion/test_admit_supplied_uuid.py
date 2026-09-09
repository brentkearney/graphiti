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

# Tests for the episode uuid that the caller gives to the admission.

from unittest.mock import AsyncMock

import pytest

from graphiti_core.errors import NodeNotFoundError
from graphiti_core.ingestion.phases import admit_episode
from graphiti_core.nodes import EpisodicNode
from tests.ingestion.ingestion_fixtures import GROUP, T0, Harness, make_episode


@pytest.fixture(autouse=True)
def single_episode_lookup(monkeypatch):
    """Make a lookup of one episode by uuid read the fake graph, like the lookup of many."""

    async def by_uuid(driver, uuid, group_id=None):
        (episode,) = await EpisodicNode.get_by_uuids(driver, [uuid], group_id, require_all=True)
        return episode

    monkeypatch.setattr(EpisodicNode, 'get_by_uuid', by_uuid)


async def admit(h: Harness, unit_id: str, **values):
    return await admit_episode(
        h.graphiti,
        h.store,
        h.config,
        unit_id=unit_id,
        group_id=GROUP,
        name='episode',
        episode_body='caller content',
        source_description='test',
        reference_time=T0,
        **values,
    )


async def test_admission_creates_the_episode_with_an_unused_supplied_uuid(monkeypatch):
    h = Harness(monkeypatch)
    h.graphiti.retrieve_episodes = AsyncMock(return_value=[])

    unit = await admit(h, 'u1', uuid='caller-uuid')

    assert unit.episodes[0].uuid == 'caller-uuid'
    assert set(h.graph.episodes) == {'caller-uuid'}
    assert h.graph.episodes['caller-uuid'].content == 'caller content'
    assert h.graph.episodes['caller-uuid'].entity_edges == []


async def test_a_retry_with_the_same_supplied_uuid_does_not_write_again(monkeypatch):
    h = Harness(monkeypatch)
    h.graphiti.retrieve_episodes = AsyncMock(return_value=[])
    await admit(h, 'u1', uuid='caller-uuid')
    h.graph.log.clear()

    unit = await admit(h, 'u2', uuid='caller-uuid')

    assert unit.episodes[0].uuid == 'caller-uuid'
    assert 'write:bulk' not in h.graph.log
    assert set(h.graph.episodes) == {'caller-uuid'}


async def test_an_existing_supplied_uuid_keeps_the_stored_episode(monkeypatch):
    h = Harness(monkeypatch)
    h.graphiti.retrieve_episodes = AsyncMock(return_value=[])
    h.graph.episodes['stored'] = make_episode('stored', content='stored content')

    unit = await admit(h, 'u1', uuid='stored')

    assert unit.episodes[0].content == 'stored content'
    assert h.graph.episodes['stored'].content == 'stored content'
    assert 'write:bulk' not in h.graph.log


async def test_admission_rejects_a_supplied_uuid_that_another_group_owns(monkeypatch):
    h = Harness(monkeypatch)
    h.graphiti.retrieve_episodes = AsyncMock(return_value=[])
    foreign = make_episode('foreign', content='foreign content')
    foreign.group_id = 'other-group'
    h.graph.episodes['foreign'] = foreign

    with pytest.raises(NodeNotFoundError, match='foreign'):
        await admit(h, 'u1', uuid='foreign')

    assert h.graph.episodes['foreign'].group_id == 'other-group'
    assert h.graph.episodes['foreign'].content == 'foreign content'
    assert 'write:bulk' not in h.graph.log
