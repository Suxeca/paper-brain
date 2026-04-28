"""
Text chunking module.

Splits long paper text into chunks that fit comfortably within
a 32k-context window.  The chunk size is specified in characters
(configurable in config.yaml) with configurable overlap.
"""

import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)


def chunk_text(text: str, max_chunk_size: int = 6000, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks at sensible break points.

    Strategy:
      1. First try to split on double newlines (paragraph boundaries).
      2. If a paragraph exceeds max_chunk_size, split on single newlines.
      3. If still too large, split on sentence boundaries.
      4. Last resort: hard character split.

    Args:
        text: The full paper text.
        max_chunk_size: Maximum characters per chunk.
        overlap: Number of characters of overlap between chunks.

    Returns:
        List of text chunks.
    """
    if not text or not text.strip():
        return []

    # If the whole text fits, return as a single chunk
    if len(text) <= max_chunk_size:
        return [text]

    chunks: List[str] = []
    remaining = text

    while remaining:
        if len(remaining) <= max_chunk_size:
            chunks.append(remaining.strip())
            break

        # Try paragraph boundary first
        split_at = _find_split_point(remaining, max_chunk_size)

        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)

        # Advance with overlap
        overlap_start = max(0, split_at - overlap)
        remaining = remaining[overlap_start:]

    logger.info(f"Split {len(text)} characters into {len(chunks)} chunks "
                f"(max_size={max_chunk_size}, overlap={overlap})")
    return chunks


def _find_split_point(text: str, max_size: int) -> int:
    """
    Find the best place to split text within max_size characters.

    Priority:
      1. Double newline (paragraph break)
      2. Single newline
      3. Sentence-ending punctuation (.!?)
      4. Semicolon or comma
      5. Space
      6. Hard split at max_size
    """
    target = min(max_size, len(text))
    region = text[:target]

    # 1. Paragraph break (double newline)
    for pattern in ["\n\n", "\r\n\r\n"]:
        pos = _rfind_in_region(region, pattern)
        if pos is not None and pos > max_size * 0.3:
            return pos + len(pattern)

    # 2. Single newline
    pos = _rfind_in_region(region, "\n")
    if pos is not None and pos > max_size * 0.3:
        return pos + 1

    # 3. Sentence boundary
    for punct in [". ", "! ", "? "]:
        pos = _rfind_in_region(region, punct)
        if pos is not None and pos > max_size * 0.3:
            return pos + 2

    # 4. Semicolon or comma followed by space
    for punct in ["; ", ", "]:
        pos = _rfind_in_region(region, punct)
        if pos is not None and pos > max_size * 0.3:
            return pos + 2

    # 5. Last space
    pos = region.rfind(" ")
    if pos is not None and pos > 0:
        return pos + 1

    # 6. Hard split
    return max_size


def _rfind_in_region(region: str, pattern: str) -> Optional[int]:
    """Reverse-find pattern in region; return position or None."""
    pos = region.rfind(pattern)
    return pos if pos >= 0 else None


def estimate_token_count(text: str) -> int:
    """
    Rough estimate of token count for a given text.
    ~1 token per Chinese character; ~1 token per 4 English characters.
    """
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - chinese_chars
    return chinese_chars + other_chars // 4 + 1  # +1 for safety