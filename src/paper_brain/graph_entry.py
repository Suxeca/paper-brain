"""
Knowledge graph entry generation.

Extract paper nodes, concept/method/phenomenon nodes, and typed edges
from a processed paper card.
"""

import json
import logging
from typing import Any, Dict

from paper_brain.local_llm import LocalLLM
from paper_brain.prompts import SYSTEM_GRAPH, PROMPT_GRAPH
from paper_brain.storage import log_api_call, slugify

logger = logging.getLogger(__name__)


def generate_graph_entry(
    llm: LocalLLM,
    paper_title: str,
    paper_card_markdown: str,
    classification: Dict[str, Any],
    logs_dir: str,
) -> Dict[str, Any]:
    """
    Generate a knowledge graph entry JSON from a paper card and classification.

    Returns a dict with keys: paper, nodes, edges.
    On failure, returns a minimal entry with an error note.
    """
    classification_str = json.dumps(classification, ensure_ascii=False, indent=2)
    user_prompt = PROMPT_GRAPH.format(
        paper_card=paper_card_markdown[:12000],
        classification=classification_str,
    )

    result = llm.chat_json(
        messages=[{"role": "user", "content": user_prompt}],
        system_prompt=SYSTEM_GRAPH,
        label="graph_entry",
    )

    log_api_call(
        logs_dir,
        "graph_entry",
        json.dumps(result, ensure_ascii=False)[:2000],
        llm.model,
        0,
        True,
    )

    # Validate structure
    graph = _validate_graph(result, slugify(paper_title))
    return graph


def _validate_graph(
    data: Dict[str, Any],
    paper_id: str,
) -> Dict[str, Any]:
    """
    Ensure the graph entry has valid structure.

    Falls back gracefully if the LLM returns malformed JSON.
    """
    if "_parse_error" in data:
        logger.warning(f"Graph entry parse error: {data['_parse_error']}")
        return _minimal_entry(paper_id)

    paper = data.get("paper", {})
    if not isinstance(paper, dict):
        paper = {}

    if "paper_id" not in paper:
        paper["paper_id"] = paper_id
    if "title" not in paper:
        paper["title"] = paper_id.replace("_", " ").title()

    nodes = data.get("nodes", [])
    if not isinstance(nodes, list):
        nodes = []

    edges = data.get("edges", [])
    if not isinstance(edges, list):
        edges = []

    # Validate node structure
    valid_nodes = []
    for n in nodes:
        if isinstance(n, dict) and "id" in n and "label" in n:
            valid_nodes.append({
                "id": str(n["id"]),
                "type": str(n.get("type", "concept")),
                "label": str(n["label"]),
            })

    # Validate edge structure
    valid_edges = []
    for e in edges:
        if isinstance(e, dict) and "source" in e and "target" in e:
            valid_edges.append({
                "source": str(e["source"]),
                "target": str(e["target"]),
                "relation": str(e.get("relation", "relates_to")),
            })

    return {
        "paper": paper,
        "nodes": valid_nodes,
        "edges": valid_edges,
    }


def _minimal_entry(paper_id: str) -> Dict[str, Any]:
    """Return a minimal valid graph entry."""
    return {
        "paper": {
            "title": paper_id.replace("_", " ").title(),
            "paper_id": paper_id,
        },
        "nodes": [
            {"id": f"{paper_id}_paper", "type": "paper", "label": paper_id},
        ],
        "edges": [],
    }