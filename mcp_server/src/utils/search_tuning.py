"""Search-config and filter helpers for the MCP search tools.

Composes graphiti_core primitives without mutating the shared recipe
singletons: every builder returns a deep copy.
"""

from __future__ import annotations

from datetime import UTC, datetime

from graphiti_core.search.search_config import (
    Reranker,
    SearchConfig,
    SearchScope,
    build_search_config,
)
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
)

VALID_RERANKERS = {'rrf', 'mmr', 'cross_encoder'}

# graphiti_core's maximal_marginal_relevance uses -2.0 as its "keep everything"
# sentinel. MMR scores span negatives (the diversity penalty can exceed the
# small query-similarity term), so any min_score >= 0 silently drops most
# candidates. reranker_min_score is only meaningful for the cross-encoder's
# calibrated 0-1 scores; for MMR we always disable filtering and let it reorder.
MMR_NO_FILTER_SCORE = -2.0


def _build_scoped_search_config(
    scope: SearchScope,
    reranker: str,
    mmr_lambda: float,
    limit: int,
    min_score: float,
    center_node_uuid: str | None = None,
) -> SearchConfig:
    if reranker not in VALID_RERANKERS:
        raise ValueError(f'unknown reranker: {reranker!r}')

    if center_node_uuid is not None:
        selected_reranker = Reranker.node_distance
    elif reranker == 'cross_encoder':
        selected_reranker = Reranker.cross_encoder
    elif reranker == 'mmr':
        selected_reranker = Reranker.mmr
        min_score = MMR_NO_FILTER_SCORE  # MMR must not filter; it only reorders
    else:  # 'rrf'
        selected_reranker = Reranker.rrf

    return build_search_config(
        scopes=[scope],
        reranker=selected_reranker,
        limit=limit,
        mmr_lambda=mmr_lambda,
        reranker_min_score=min_score,
        center_node_uuid=center_node_uuid,
    )


def build_edge_search_config(
    reranker: str,
    mmr_lambda: float,
    limit: int,
    min_score: float,
    center_node_uuid: str | None = None,
) -> SearchConfig:
    return _build_scoped_search_config(
        SearchScope.edges,
        reranker=reranker,
        mmr_lambda=mmr_lambda,
        limit=limit,
        min_score=min_score,
        center_node_uuid=center_node_uuid,
    )


def build_node_search_config(
    reranker: str,
    mmr_lambda: float,
    limit: int,
    min_score: float,
    center_node_uuid: str | None = None,
) -> SearchConfig:
    return _build_scoped_search_config(
        SearchScope.nodes,
        reranker=reranker,
        mmr_lambda=mmr_lambda,
        limit=limit,
        min_score=min_score,
        center_node_uuid=center_node_uuid,
    )


def apply_liveness_filter(search_filter: SearchFilters | None) -> SearchFilters:
    """Return a copy of ``search_filter`` that excludes superseded/expired edges.

    Adds ``expired_at IS NULL`` and ``(invalid_at IS NULL OR invalid_at > now)``
    unless the caller already constrained those fields (explicit caller intent
    wins). Node search is unaffected — only edges carry temporal invalidation.
    """
    sf = search_filter.model_copy(deep=True) if search_filter is not None else SearchFilters()
    now = datetime.now(UTC)

    if sf.expired_at is None:
        sf.expired_at = [[DateFilter(comparison_operator=ComparisonOperator.is_null)]]

    if sf.invalid_at is None:
        sf.invalid_at = [
            [DateFilter(comparison_operator=ComparisonOperator.is_null)],
            [DateFilter(date=now, comparison_operator=ComparisonOperator.greater_than)],
        ]

    return sf
