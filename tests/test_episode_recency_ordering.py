"""Unit tests for ``EpisodeNodeOperations.get_recent_by_group_ids`` and ``EpisodeNodeNamespace``.

``get_by_group_ids`` orders by uuid because it backs keyset pagination. Browsing
callers that want the most recent episodes need a time ordering, and because
``LIMIT`` is applied inside the query they cannot get one by re-sorting the page
they were handed. These tests lock in the emitted ``ORDER BY``, the uuid
tiebreak, multi-group FalkorDB routing, and the fact that the pagination helper
is left alone.

They use a ``spec=GraphDriver`` mock, so they need no database and run in CI.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.falkordb.operations.episode_node_ops import FalkorEpisodeNodeOperations
from graphiti_core.driver.neo4j.operations.episode_node_ops import Neo4jEpisodeNodeOperations
from graphiti_core.driver.neptune.operations.episode_node_ops import NeptuneEpisodeNodeOperations
from graphiti_core.driver.relate.operations.episode_node_ops import RelateEpisodeNodeOperations
from graphiti_core.errors import GroupIdValidationError
from graphiti_core.namespaces.nodes import EpisodeNodeNamespace

pytestmark = pytest.mark.asyncio

GROUP_IDS = ['group-a']


def _make_driver(provider=GraphProvider.NEO4J, records=None, database='neo4j'):
    driver = MagicMock(spec=GraphDriver)
    driver.provider = provider
    driver.database = database
    driver.execute_query = AsyncMock(return_value=(records or [], None, None))
    driver.clone = MagicMock(return_value=driver)
    return driver


def _episode_record(
    uuid: str, created_at: datetime, valid_at: datetime, group_id: str = 'group-a'
) -> dict:
    return {
        'uuid': uuid,
        'name': f'Episode {uuid}',
        'group_id': group_id,
        'created_at': created_at,
        'valid_at': valid_at,
        'source': 'text',
        'source_description': 'test',
        'content': 'some content',
        'entity_edges': [],
    }


def _emitted_query(driver) -> str:
    return driver.execute_query.await_args.args[0]


def _emitted_kwargs(driver) -> dict:
    return driver.execute_query.await_args.kwargs


async def test_defaults_to_valid_at_with_uuid_tiebreak():
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS)

    query = _emitted_query(driver)
    assert 'ORDER BY valid_at DESC, uuid DESC' in query


async def test_created_at_ordering():
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS, order_by='created_at')

    assert 'ORDER BY created_at DESC, uuid DESC' in _emitted_query(driver)


async def test_uuid_ordering_remains_available():
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS, order_by='uuid')

    query = _emitted_query(driver)
    assert 'ORDER BY uuid DESC' in query
    assert 'valid_at DESC' not in query
    assert 'created_at DESC' not in query


async def test_invalid_order_by_raises_before_querying():
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    with pytest.raises(ValueError, match='Invalid order_by'):
        await ops.get_recent_by_group_ids(driver, GROUP_IDS, order_by='name')  # type: ignore[arg-type]

    driver.execute_query.assert_not_called()


async def test_limit_is_applied_in_query_not_client_side():
    """The LIMIT has to sit inside the ordered query — that is why a caller cannot
    fix the ordering by re-sorting the page it received."""
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS, limit=5)

    query = _emitted_query(driver)
    assert 'LIMIT $limit' in query
    assert query.index('ORDER BY') < query.index('LIMIT $limit')
    assert _emitted_kwargs(driver)['limit'] == 5


async def test_no_limit_clause_when_limit_omitted():
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS)

    assert 'LIMIT' not in _emitted_query(driver)


async def test_takes_no_cursor():
    """This is a browsing read, not a paged one: no cursor predicate is emitted."""
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS)

    query = _emitted_query(driver)
    assert 'e.uuid <' not in query
    assert 'uuid' not in _emitted_kwargs(driver)


async def test_neo4j_routes_reads_to_a_replica():
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS)

    assert _emitted_kwargs(driver)['routing_'] == 'r'
    assert _emitted_kwargs(driver)['group_ids'] == GROUP_IDS


async def test_neptune_keeps_its_return_clause():
    driver = _make_driver(provider=GraphProvider.NEPTUNE)
    ops = NeptuneEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS)

    query = _emitted_query(driver)
    assert 'split(e.entity_edges' in query
    assert 'ORDER BY valid_at DESC, uuid DESC' in query


async def test_relate_uses_aliased_order_by():
    driver = _make_driver(provider=GraphProvider.RELATE)
    ops = RelateEpisodeNodeOperations()

    await ops.get_recent_by_group_ids(driver, GROUP_IDS, order_by='created_at')

    assert 'ORDER BY e.created_at DESC, e.uuid DESC' in _emitted_query(driver)


async def test_records_are_returned_in_driver_order():
    """No client-side re-sort: the database's ordering is the answer."""
    now = datetime.now(UTC)
    records = [
        _episode_record('zzz', created_at=now - timedelta(days=9), valid_at=now),
        _episode_record('aaa', created_at=now, valid_at=now - timedelta(days=9)),
    ]
    driver = _make_driver(records=records)
    ops = Neo4jEpisodeNodeOperations()

    episodes = await ops.get_recent_by_group_ids(driver, GROUP_IDS)

    assert [episode.uuid for episode in episodes] == ['zzz', 'aaa']


async def test_pagination_helper_still_orders_by_uuid():
    """Regression guard: the keyset helper and its cursor are deliberately untouched."""
    driver = _make_driver()
    ops = Neo4jEpisodeNodeOperations()

    await ops.get_by_group_ids(driver, GROUP_IDS, limit=5, uuid_cursor='some-uuid')

    query = _emitted_query(driver)
    assert 'ORDER BY uuid DESC' in query
    assert 'AND e.uuid < $uuid' in query
    assert 'valid_at DESC' not in query


async def test_namespace_validates_groups_and_merges_falkordb_by_order_by():
    now = datetime.now(UTC)
    early = now - timedelta(days=5)
    late = now
    by_db = {
        'group-a': [_episode_record('a', created_at=late, valid_at=early, group_id='group-a')],
        'group-b': [_episode_record('b', created_at=early, valid_at=late, group_id='group-b')],
    }

    def make_falkor_driver(db: str):
        d = MagicMock(spec=GraphDriver)
        d.provider = GraphProvider.FALKORDB
        d.database = db
        d.execute_query = AsyncMock(return_value=(by_db.get(db, []), None, None))
        d.clone = MagicMock(side_effect=lambda database: make_falkor_driver(database))
        return d

    ns = EpisodeNodeNamespace(make_falkor_driver('default_db'), FalkorEpisodeNodeOperations())

    by_valid = await ns.get_recent_by_group_ids(['group-a', 'group-b'], limit=1, order_by='valid_at')
    assert [e.uuid for e in by_valid] == ['b']

    by_created = await ns.get_recent_by_group_ids(
        ['group-a', 'group-b'], limit=1, order_by='created_at'
    )
    assert [e.uuid for e in by_created] == ['a']

    with pytest.raises(GroupIdValidationError):
        await ns.get_recent_by_group_ids([])
