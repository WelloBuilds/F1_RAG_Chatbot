"""Compatibility module for the project's existing `from retrieval import retrieve` imports.

The single QUERIES dictionary and the routing implementation live in queries.py.
This module re-exports them without defining or duplicating QUERIES.
"""

from queries import (
    INTENT_QUERY_MAP,
    QUERIES,
    QuerySelectionError,
    retrieve,
    select_query,
)

__all__ = [
    "QUERIES",
    "INTENT_QUERY_MAP",
    "QuerySelectionError",
    "select_query",
    "retrieve",
]
