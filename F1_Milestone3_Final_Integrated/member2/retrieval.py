"""Compatibility module for Member 2's documented public retrieval API."""
from .queries import (
    QUERIES, INTENT_QUERY_MAP, QUERY_PARAMETER_NAMES, QUERY_REQUIRED_PARAMETERS,
    QuerySelectionError, select_query, retrieve,
)

__all__ = [
    "QUERIES", "INTENT_QUERY_MAP", "QUERY_PARAMETER_NAMES", "QUERY_REQUIRED_PARAMETERS",
    "QuerySelectionError", "select_query", "retrieve",
]
