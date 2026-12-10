
from __future__ import annotations
from html import escape

import pandas as pd
import streamlit as st

from .contracts import RetrievalResult

def _node_key(node: dict) -> str:
    return str(
        node.get("id")
        or node.get("element_id")
        or node.get("key")
        or node.get("name")
        or node
    )

def render_graph_drawing(nodes: list[dict], edges: list[dict]) -> None:
    lines = ["digraph G {", 'rankdir="LR";']
    for node in nodes:
        key = _node_key(node)
        label = node.get("label") or node.get("type") or "Node"
        display = node.get("name") or node.get("title") or key
        lines.append(
            f'"{escape(key)}" [label="{escape(str(label))}\\n{escape(str(display))}"];'
        )
    for edge in edges:
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        rel = edge.get("relationship") or edge.get("type") or "REL"
        lines.append(
            f'"{escape(source)}" -> "{escape(target)}" [label="{escape(str(rel))}"];'
        )
    lines.append("}")
    st.graphviz_chart("\n".join(lines), use_container_width=True)

def render_retrieval_trace(*, intent: str, entities: dict, retrieval: RetrievalResult) -> None:
    with st.expander("Retrieval trace", expanded=False):
        st.markdown("**Detected intent**")
        st.code(intent)

        st.markdown("**Extracted / cached entities**")
        st.json(entities)

        st.markdown("**Cypher query**")
        st.code(retrieval.cypher, language="cypher")

        st.markdown("**Query parameters**")
        st.json(retrieval.parameters)

        st.markdown("**Raw results**")
        st.dataframe(pd.DataFrame(retrieval.rows), use_container_width=True)

        if retrieval.graphical:
            st.markdown("### Retrieved subgraph")
            if retrieval.nodes and retrieval.edges:
                render_graph_drawing(retrieval.nodes, retrieval.edges)

            st.markdown("**Node table**")
            st.dataframe(pd.DataFrame(retrieval.nodes), use_container_width=True)

            st.markdown("**Edge table**")
            st.dataframe(pd.DataFrame(retrieval.edges), use_container_width=True)

            st.markdown("**Relationship statements**")
            for edge in retrieval.edges:
                source_label = edge.get("source_label", "Node")
                rel = edge.get("relationship") or edge.get("type") or "REL"
                target_label = edge.get("target_label", "Node")
                st.code(f"({source_label})-[:{rel}]->({target_label})")
