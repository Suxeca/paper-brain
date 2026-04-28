"""
Paper card generation: orchestrates LLM calls to produce a structured
Markdown paper card from extracted PDF text.
"""

import json
import logging
import time
from typing import List, Optional

from paper_brain.chunker import chunk_text
from paper_brain.local_llm import LocalLLM
from paper_brain.prompts import (
    SYSTEM_PAPER_CARD,
    PROMPT_PAPER_CARD,
    SYSTEM_CHUNK_ANALYSIS,
    PROMPT_CHUNK_ANALYSIS,
    SYSTEM_AGGREGATE_CARD,
    PROMPT_AGGREGATE_CARD,
    SYSTEM_METADATA,
    PROMPT_METADATA,
)
from paper_brain.storage import log_api_call, slugify

logger = logging.getLogger(__name__)


def generate_paper_card(
    llm: LocalLLM,
    raw_text: str,
    pdf_path: str,
    logs_dir: str,
    chunk_size: int = 6000,
    chunk_overlap: int = 200,
) -> str:
    """
    Generate a full Paper Card in Markdown from raw PDF text.

    Strategy:
      - If the text is short enough, send it all in one call.
      - Otherwise, chunk -> analyse each chunk -> aggregate.

    Returns the Markdown string.
    """
    filename = pdf_path.split("\\")[-1].split("/")[-1]

    if len(raw_text) < chunk_size * 1.5:
        # Short paper: single call
        logger.info("Paper fits in single chunk; generating card directly.")
        card = _single_call_card(llm, raw_text, filename, logs_dir)
    else:
        # Long paper: chunked approach
        logger.info("Paper is long; using chunk-then-aggregate strategy.")
        card = _chunked_card(llm, raw_text, filename, logs_dir, chunk_size, chunk_overlap)

    return card


def _single_call_card(
    llm: LocalLLM,
    text: str,
    filename: str,
    logs_dir: str,
) -> str:
    """Generate a paper card in a single LLM call."""
    start = time.time()
    response = llm.chat(
        messages=[{"role": "user", "content": PROMPT_PAPER_CARD.format(paper_text=text)}],
        system_prompt=SYSTEM_PAPER_CARD,
        label="paper_card_single",
    )
    elapsed = (time.time() - start) * 1000
    log_api_call(logs_dir, "paper_card_single", response,
                 llm.model, elapsed, True)
    return response


def _chunked_card(
    llm: LocalLLM,
    text: str,
    filename: str,
    logs_dir: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Split paper into chunks, analyse each, then aggregate into one card."""
    chunks = chunk_text(text, chunk_size, chunk_overlap)
    logger.info(f"Processing {len(chunks)} chunks")

    summaries: List[str] = []
    for i, chunk in enumerate(chunks):
        start = time.time()
        response = llm.chat(
            messages=[
                {"role": "user", "content": PROMPT_CHUNK_ANALYSIS.format(chunk_text=chunk)}
            ],
            system_prompt=SYSTEM_CHUNK_ANALYSIS,
            label=f"chunk_{i+1}_of_{len(chunks)}",
        )
        elapsed = (time.time() - start) * 1000
        log_api_call(logs_dir, f"chunk_{i}", response,
                     llm.model, elapsed, True)

        summaries.append(f"=== Chunk {i+1}/{len(chunks)} ===\n{response}")

    # Aggregate
    aggregated = "\n\n".join(summaries)
    start = time.time()
    card = llm.chat(
        messages=[
            {"role": "user", "content": PROMPT_AGGREGATE_CARD.format(chunk_summaries=aggregated)}
        ],
        system_prompt=SYSTEM_AGGREGATE_CARD,
        label="aggregate_card",
    )
    elapsed = (time.time() - start) * 1000
    log_api_call(logs_dir, "aggregate", card, llm.model, elapsed, True)

    return card


def extract_metadata_from_text(
    llm: LocalLLM,
    raw_text: str,
    logs_dir: str,
) -> dict:
    """Extract bibliographic metadata from the first ~3000 chars of text."""
    first_page = raw_text[:3000]
    start = time.time()
    result = llm.chat_json(
        messages=[
            {"role": "user", "content": PROMPT_METADATA.format(text=first_page)}
        ],
        system_prompt=SYSTEM_METADATA,
        label="metadata_extraction",
    )
    elapsed = (time.time() - start) * 1000
    log_api_call(logs_dir, "metadata", json.dumps(result, ensure_ascii=False), llm.model, elapsed, True)
    return result