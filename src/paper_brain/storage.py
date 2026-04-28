"""
Storage module: file I/O for paper cards, taxonomy, graph entries, and logs.
"""

import json
import os
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def slugify(title: str) -> str:
    """Create a filesystem-safe slug from a paper title."""
    safe = "".join(c if c.isalnum() or c in " _-." else "_" for c in title)
    safe = safe.strip().replace(" ", "_").lower()[:120]
    return safe if safe else "untitled"


def sanitize_filename(name: str) -> str:
    """Remove or replace characters unsafe for Windows filenames."""
    forbidden = r'<>:"/\|?*'
    for ch in forbidden:
        name = name.replace(ch, "_")
    return name.strip()


def ensure_dir(path: str) -> None:
    """Ensure a directory exists."""
    Path(path).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

INITIAL_TAXONOMY: Dict[str, Any] = {
    "version": 1,
    "categories": [
        "Quantum Algorithms",
        "Quantum Error Correction",
        "Quantum Information Theory",
        "Quantum Simulation",
        "Quantum Machine Learning",
        "Quantum Cryptography",
        "Quantum Metrology",
        "Quantum Control",
        "Quantum Many-Body Physics",
        "Tensor Networks",
        "Topological Quantum Computing",
        "Quantum Hardware",
        "Quantum Communication",
        "Adiabatic Quantum Computing",
        "Variational Quantum Algorithms",
        "Quantum Thermodynamics",
        "Quantum Optics",
        "Superconducting Qubits",
        "Trapped Ions",
        "Photonic Quantum Computing",
        "Density Functional Theory",
        "Lattice Gauge Theory",
        "High-Energy Physics Phenomenology",
        "Statistical Mechanics",
        "Condensed Matter Theory",
        "Natural Language Processing",
        "Computer Vision",
        "Reinforcement Learning",
        "Graph Neural Networks",
        "Differential Privacy",
        "Causal Inference",
        "Numerical Analysis",
        "Optimization Theory",
        "Dynamical Systems",
    ],
    "method_types": [
        "Variational Method",
        "Perturbation Theory",
        "Monte Carlo Simulation",
        "Tensor Network Method",
        "Neural Network Approach",
        "Kernel Method",
        "Spectral Method",
        "Finite Element Method",
        "Molecular Dynamics",
        "Density Matrix Renormalization Group",
        "Quantum Circuit Compilation",
        "Error Mitigation",
        "Quantum State Tomography",
        "Adiabatic Evolution",
        "Quantum Approximate Optimization",
        "Phase Estimation",
        "Grover Search Variant",
        "Quantum Walks",
        "Quantum Signal Processing",
        "Linear Combination of Unitaries",
    ],
    "research_objects": [
        "Qubit",
        "Quantum Gate",
        "Quantum Circuit",
        "Hamiltonian",
        "Wave Function",
        "Density Matrix",
        "Entanglement Entropy",
        "Correlation Function",
        "Order Parameter",
        "Topological Invariant",
        "Energy Spectrum",
        "Scattering Amplitude",
        "Partition Function",
        "Loss Landscape",
        "Gradient",
        "Attention Mechanism",
        "Latent Representation",
        "Probabilistic Graphical Model",
    ],
    "math_tools": [
        "Linear Algebra",
        "Group Theory",
        "Category Theory",
        "Graph Theory",
        "Information Geometry",
        "Probability Theory",
        "Stochastic Calculus",
        "Complex Analysis",
        "Functional Analysis",
        "Differential Geometry",
        "Algebraic Topology",
        "Number Theory",
        "Optimization",
        "Statistics",
        "Numerical Methods",
    ],
}


def load_taxonomy(path: str) -> Dict[str, Any]:
    """Load taxonomy from JSON, or create default if missing."""
    p = Path(path)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
                # ensure all keys exist
                for key in INITIAL_TAXONOMY:
                    if key not in data:
                        data[key] = INITIAL_TAXONOMY[key]
                return data
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Corrupt taxonomy at {path}, reinitialising: {e}")
    return dict(INITIAL_TAXONOMY)


def save_taxonomy(path: str, taxonomy: Dict[str, Any]) -> None:
    """Save taxonomy to JSON."""
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(taxonomy, f, ensure_ascii=False, indent=2)
    logger.info(f"Taxonomy saved to {path}")


# ---------------------------------------------------------------------------
# Paper Cards
# ---------------------------------------------------------------------------

def save_paper_card(cards_dir: str, title: str, markdown: str) -> str:
    """Save a paper card as Markdown. Returns the file path."""
    ensure_dir(cards_dir)
    fname = slugify(title) + ".md"
    path = os.path.join(cards_dir, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(markdown)
    logger.info(f"Paper card saved: {path}")
    return path


def paper_card_exists(cards_dir: str, title: str) -> bool:
    """Check if a card already exists for this title."""
    fname = slugify(title) + ".md"
    return os.path.isfile(os.path.join(cards_dir, fname))


# ---------------------------------------------------------------------------
# Graph Entries
# ---------------------------------------------------------------------------

def save_graph_entry(graph_dir: str, title: str, graph_data: Dict[str, Any]) -> str:
    """Save a graph entry as JSONL (one JSON object per paper). Returns path."""
    ensure_dir(graph_dir)
    fname = slugify(title) + ".jsonl"
    path = os.path.join(graph_dir, fname)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, ensure_ascii=False, indent=2)
    logger.info(f"Graph entry saved: {path}")
    return path


# ---------------------------------------------------------------------------
# API Call Logging
# ---------------------------------------------------------------------------

def log_api_call(logs_dir: str, prompt_preview: str, response_preview: str,
                 model: str, duration_ms: float, success: bool,
                 chunk_index: Optional[int] = None,
                 error: Optional[str] = None) -> str:
    """Log a single API call to a JSONL file. Returns the log path."""
    ensure_dir(logs_dir)

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model": model,
        "duration_ms": round(duration_ms, 1),
        "success": success,
        "prompt_preview": prompt_preview[:500],
        "response_preview": response_preview[:1000] if response_preview else "",
        "chunk_index": chunk_index,
        "error": error,
    }

    log_path = os.path.join(logs_dir, "api_calls.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    return log_path