#!/usr/bin/env python3
"""
local-paper-brain: Local-only research paper processing pipeline.

Usage:
    python run.py --input path/to/paper.pdf
    python run.py --batch data/papers_in/
    python run.py --batch "D:\\path\\to\\paper\\library\\"

Processes PDF papers through:
  1. PDF text extraction
  2. Chunking (for long papers)
  3. Local LLM analysis (http://127.0.0.1:8080/v1)
  4. Paper Card generation (structured Markdown)
  5. Taxonomy classification
  6. Knowledge graph entry generation
  7. Saving all outputs + API call logs
"""

import argparse
import glob
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

# Ensure direct connection to local LLM server (bypass system proxies)
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import yaml

from paper_brain.pdf_loader import extract_text
from paper_brain.local_llm import LocalLLM
from paper_brain.paper_card import generate_paper_card, extract_metadata_from_text
from paper_brain.taxonomy import classify_paper
from paper_brain.graph_entry import generate_graph_entry
from paper_brain.storage import (
    slugify,
    save_paper_card,
    save_graph_entry,
    paper_card_exists,
    load_taxonomy,
    save_taxonomy,
    log_api_call,
    INITIAL_TAXONOMY,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class _GbkSafeHandler(logging.StreamHandler):
    """A StreamHandler that replaces characters not encodable in the
    console's encoding (e.g., GBK on Windows) instead of crashing."""

    def emit(self, record):
        try:
            super().emit(record)
        except UnicodeEncodeError:
            # Fall back: replace unencodable chars
            try:
                msg = self.format(record)
                stream = self.stream
                encoded = msg.encode(
                    stream.encoding or "utf-8", errors="replace"
                )
                stream.write(encoded.decode(stream.encoding or "utf-8") + "\n")
                self.flush()
            except Exception:
                self.handleError(record)


def setup_logging(log_dir: str, verbose: bool = False) -> None:
    """Configure logging to both console and a rotating log file."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    level = logging.DEBUG if verbose else logging.INFO
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Console handler (GBK-safe)
    console = _GbkSafeHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    root_logger.addHandler(console)

    # File handler (UTF-8)
    log_file = os.path.join(
        log_dir,
        f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root_logger.addHandler(file_handler)

    logging.getLogger().info(f"Logging to {log_file}")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _resolve(path: str) -> str:
    """Resolve a path relative to PROJECT_ROOT if not absolute."""
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


def load_config(config_path: str = "") -> dict:
    """Load YAML configuration."""
    if not config_path:
        config_path = os.path.join(PROJECT_ROOT, "config.yaml")
    if not os.path.isfile(config_path):
        logging.warning(f"Config file not found: {config_path}. Using defaults.")
        return {}

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logging.info(f"Configuration loaded from {config_path}")
    return config or {}


# ---------------------------------------------------------------------------
# Pipeline: process a single paper
# ---------------------------------------------------------------------------

def process_paper(
    pdf_path: str,
    llm: LocalLLM,
    config: dict,
) -> bool:
    """
    Process a single PDF through the full pipeline.

    Args:
        pdf_path: Absolute path to the PDF.
        llm: Initialised LocalLLM client.
        config: Full configuration dict.

    Returns:
        True if processing succeeded, False otherwise.
    """
    paths = config.get("paths", {})
    chunking = config.get("chunking", {})
    pipeline = config.get("pipeline", {})

    cards_dir = paths.get("paper_cards", "data/paper_cards")
    graph_dir = paths.get("graph", "data/graph")
    tax_path = os.path.join(paths.get("taxonomy", "data/taxonomy"), "taxonomy.json")
    logs_dir = paths.get("logs", "data/logs")
    chunk_size = chunking.get("max_chunk_size", 6000)
    chunk_overlap = chunking.get("overlap", 200)
    skip_existing = pipeline.get("skip_existing", True)
    log_api = pipeline.get("log_api_calls", True)

    filename = os.path.basename(pdf_path)
    logging.info(f"{'='*60}")
    logging.info(f"Processing: {filename}")

    # ---- Step 0: Extract text ----
    try:
        raw_text = extract_text(pdf_path)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        logging.error(f"Failed to extract text from {filename}: {e}")
        return False

    # ---- Step 1: Extract metadata for filename ----
    metadata = extract_metadata_from_text(llm, raw_text, logs_dir)
    paper_title = metadata.get("title", "") or filename.replace(".pdf", "")
    paper_slug = slugify(paper_title)

    # ---- Step 1.5: Skip if already processed ----
    if skip_existing and paper_card_exists(cards_dir, paper_title):
        logging.info(f"Paper card already exists for '{paper_title}'. Skipping.")
        return True

    # ---- Step 2: Generate Paper Card ----
    logging.info("Generating Paper Card...")
    try:
        card_markdown = generate_paper_card(
            llm=llm,
            raw_text=raw_text,
            pdf_path=pdf_path,
            logs_dir=logs_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception as e:
        logging.error(f"Paper card generation failed for {filename}: {e}")
        return False

    # ---- Step 3: Save Paper Card ----
    card_path = save_paper_card(cards_dir, paper_title, card_markdown)
    logging.info(f"Paper card saved: {card_path}")

    # ---- Step 4: Classify ----
    logging.info("Classifying paper into taxonomy...")
    try:
        classification = classify_paper(
            llm=llm,
            paper_title=paper_title,
            paper_card_markdown=card_markdown,
            taxonomy_path=tax_path,
            logs_dir=logs_dir,
        )
        logging.info(f"Primary category: {classification.get('primary_category', 'N/A')}")
    except Exception as e:
        logging.error(f"Classification failed for {filename}: {e}")
        classification = {"primary_category": "Unclassified", "secondary_tags": []}

    # ---- Step 5: Generate Graph Entry ----
    logging.info("Generating knowledge graph entry...")
    try:
        graph_entry = generate_graph_entry(
            llm=llm,
            paper_title=paper_title,
            paper_card_markdown=card_markdown,
            classification=classification,
            logs_dir=logs_dir,
        )
        graph_path = save_graph_entry(
            graph_dir, paper_title, graph_entry
        )
        logging.info(f"Graph entry saved: {graph_path}")
    except Exception as e:
        logging.error(f"Graph generation failed for {filename}: {e}")

    # ---- Step 6: Ensure taxonomy file exists ----
    if not os.path.isfile(tax_path):
        save_taxonomy(tax_path, INITIAL_TAXONOMY)
        logging.info(f"Initial taxonomy created at {tax_path}")

    logging.info(f"Completed: {filename}")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="local-paper-brain: Local-only research paper processing pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --input paper.pdf
  python run.py --batch data/papers_in/
  python run.py --input paper.pdf --verbose
        """,
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input", "-i",
        type=str,
        help="Path to a single PDF file to process",
    )
    input_group.add_argument(
        "--batch", "-b",
        type=str,
        help="Directory containing PDF files to batch-process",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Path to YAML config file (default: PROJECT_ROOT/config.yaml)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug-level logging",
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Resolve all data paths relative to PROJECT_ROOT
    if "paths" in config:
        for key in list(config["paths"]):
            config["paths"][key] = _resolve(config["paths"][key])

    # Setup logging
    logs_dir = config.get("paths", {}).get("logs", os.path.join(PROJECT_ROOT, "data", "logs"))
    setup_logging(logs_dir, verbose=args.verbose)

    # Collect PDF files
    pdf_files: List[str] = []
    if args.input:
        if not os.path.isfile(args.input):
            logging.error(f"Input file not found: {args.input}")
            sys.exit(1)
        pdf_files.append(args.input)
    else:
        batch_dir = args.batch
        if not os.path.isdir(batch_dir):
            logging.error(f"Batch directory not found: {batch_dir}")
            sys.exit(1)
        # Recursively find all PDFs
        pdf_files = sorted(glob.glob(os.path.join(batch_dir, "**", "*.pdf"), recursive=True))
        if not pdf_files:
            logging.warning(f"No PDF files found in {batch_dir}")
            sys.exit(0)
        logging.info(f"Found {len(pdf_files)} PDF(s) in {batch_dir}")

    # Initialise LLM
    llm_config = config.get("llm", {})
    llm = LocalLLM(
        base_url=llm_config.get("base_url", "http://127.0.0.1:8080/v1"),
        api_key=llm_config.get("api_key", "local-not-needed"),
        model=llm_config.get(
            "model",
            "Qwen3.6-35B-A3B-APEX-I-Balanced.gguf",
        ),
        temperature=llm_config.get("temperature", 0.2),
        top_p=llm_config.get("top_p", 0.8),
        max_tokens=llm_config.get("max_tokens", 8192),
        timeout=llm_config.get("timeout", 600),
        max_retries=llm_config.get("max_retries", 3),
    )

    # Ensure taxonomy directory exists and write initial taxonomy if missing
    tax_dir = config.get("paths", {}).get(
        "taxonomy", os.path.join(PROJECT_ROOT, "data", "taxonomy")
    )
    tax_path = os.path.join(tax_dir, "taxonomy.json")
    Path(tax_path).parent.mkdir(parents=True, exist_ok=True)
    if not os.path.isfile(tax_path):
        from paper_brain.storage import INITIAL_TAXONOMY
        with open(tax_path, "w", encoding="utf-8") as f:
            import json
            json.dump(INITIAL_TAXONOMY, f, ensure_ascii=False, indent=2)
        logging.info(f"Initial taxonomy written to {tax_path}")

    # Warm up the LLM with a simple request (cold start can be slow)
    logging.info("Warming up LLM (cold start may take ~60s)...")
    try:
        llm.chat(
            messages=[{"role": "user", "content": "Warm-up: respond with OK."}],
            label="warm_up",
        )
        logging.info("LLM ready.")
    except Exception as e:
        logging.warning(f"LLM warm-up failed (continuing anyway): {e}")

    # Process papers
    success_count = 0
    fail_count = 0

    for pdf_path in pdf_files:
        start = time.time()
        ok = process_paper(pdf_path, llm, config)
        elapsed = time.time() - start

        if ok:
            success_count += 1
            logging.info(f"Time: {elapsed:.1f}s")
        else:
            fail_count += 1
            logging.error(f"FAILED: {pdf_path} ({elapsed:.1f}s)")

        logging.info("")

    # Summary
    logging.info("=" * 60)
    logging.info("Pipeline complete.")
    logging.info(f"  Successful: {success_count}")
    logging.info(f"  Failed:     {fail_count}")
    logging.info(f"  Total:      {success_count + fail_count}")

    if fail_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()