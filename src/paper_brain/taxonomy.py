"""
Taxonomy module: classify a paper into the existing taxonomy,
and propose new categories when necessary.
"""

import json
import logging
from typing import Any, Dict, List

from paper_brain.local_llm import LocalLLM
from paper_brain.prompts import SYSTEM_CLASSIFICATION, PROMPT_CLASSIFICATION_JSON
from paper_brain.storage import load_taxonomy, save_taxonomy, log_api_call, slugify

logger = logging.getLogger(__name__)


def classify_paper(
    llm: LocalLLM,
    paper_title: str,
    paper_card_markdown: str,
    taxonomy_path: str,
    logs_dir: str,
) -> Dict[str, Any]:
    """
    Classify a paper using the local LLM and the existing taxonomy.

    Returns a dict with classification results and a category update proposal.
    """
    # Load existing taxonomy
    taxonomy = load_taxonomy(taxonomy_path)

    # Build a summary for the classification prompt
    summary = _extract_summary(paper_card_markdown)

    # Format the existing categories
    cats = taxonomy.get("categories", [])
    methods = taxonomy.get("method_types", [])
    objects = taxonomy.get("research_objects", [])
    tools = taxonomy.get("math_tools", [])

    categories_text = (
        "=== Categories ===\n" +
        "\n".join(f"- {c}" for c in cats) +
        "\n\n=== Method Types ===\n" +
        "\n".join(f"- {m}" for m in methods) +
        "\n\n=== Research Objects ===\n" +
        "\n".join(f"- {o}" for o in objects) +
        "\n\n=== Math Tools ===\n" +
        "\n".join(f"- {t}" for t in tools)
    )

    system_prompt = SYSTEM_CLASSIFICATION.format(categories_list=categories_text)
    user_prompt = PROMPT_CLASSIFICATION_JSON.format(
        title=paper_title,
        paper_summary=summary,
    )

    result = llm.chat_json(
        messages=[{"role": "user", "content": user_prompt}],
        system_prompt=system_prompt,
        label="classification",
    )

    log_api_call(logs_dir, "classification", json.dumps(result, ensure_ascii=False),
                 llm.model, 0, True)

    # Validate and sanitize the result
    classification = _sanitize_classification(result, cats)

    # If a new category was proposed, consider adding it
    primary = classification.get("primary_category", "")
    if primary and primary not in cats:
        proposal = classification.get("category_update_proposal", "")
        logger.info(
            f"New category proposed: '{primary}'. "
            f"Proposal: {proposal[:200]}"
        )
        # We DO add it to the taxonomy for future reuse
        taxonomy["categories"].append(primary)
        save_taxonomy(taxonomy_path, taxonomy)
        logger.info(f"Added new category '{primary}' to taxonomy.")

    # Also add new method types if proposed
    method_type = classification.get("method_type", "")
    if method_type and method_type not in methods:
        taxonomy["method_types"].append(method_type)
        save_taxonomy(taxonomy_path, taxonomy)

    return classification


def _extract_summary(card_markdown: str) -> str:
    """Extract a plain-text summary from the Paper Card Markdown."""
    # Take the Core Problem and Method sections as summary
    lines = card_markdown.split("\n")
    summary_parts: List[str] = []
    in_section = False
    for line in lines:
        if line.startswith("## 1. Core Problem") or line.startswith("## 2. Method"):
            in_section = True
            continue
        if line.startswith("## ") and in_section:
            break
        if in_section and line.strip():
            summary_parts.append(line.strip())
    text = " ".join(summary_parts)
    return text[:3000] if text else card_markdown[:3000]


def _sanitize_classification(
    result: Dict[str, Any],
    existing_categories: List[str],
) -> Dict[str, Any]:
    """Ensure classification has all required keys and falls back sensibly."""
    sanitized: Dict[str, Any] = {
        "primary_category": "Unclassified",
        "secondary_tags": [],
        "method_type": "",
        "research_objects": [],
        "math_tools": [],
        "category_update_proposal": "",
    }

    # Check for parse errors
    if "_parse_error" in result:
        logger.warning(f"Classification JSON parse error: {result['_parse_error']}")
        return sanitized

    if "primary_category" in result:
        pc = str(result["primary_category"])
        sanitized["primary_category"] = pc

    if "secondary_tags" in result and isinstance(result["secondary_tags"], list):
        sanitized["secondary_tags"] = [str(t) for t in result["secondary_tags"]]

    if "method_type" in result:
        sanitized["method_type"] = str(result["method_type"])

    if "research_objects" in result and isinstance(result["research_objects"], list):
        sanitized["research_objects"] = [str(o) for o in result["research_objects"]]

    if "math_tools" in result and isinstance(result["math_tools"], list):
        sanitized["math_tools"] = [str(t) for t in result["math_tools"]]

    if "category_update_proposal" in result:
        sanitized["category_update_proposal"] = str(result["category_update_proposal"])

    return sanitized


def list_categories(taxonomy_path: str) -> List[str]:
    """Return the list of existing categories."""
    tax = load_taxonomy(taxonomy_path)
    return tax.get("categories", [])