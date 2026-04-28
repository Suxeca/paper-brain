"""
Generate architecture diagram for local-paper-brain.
Output: PNG image suitable for application materials.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ---------------------------------------------------------------------------
# Create figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_facecolor("#FAFAFA")
fig.patch.set_facecolor("#FAFAFA")

# ---------------------------------------------------------------------------
# Helper: draw a rounded box with text
# ---------------------------------------------------------------------------
def draw_box(ax, x, y, w, h, text, color="#4A90D9", text_color="white",
             fontsize=9, subtext=None, subfontsize=7):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15,rounding_size=0.3",
        facecolor=color, edgecolor="#333333", linewidth=1.2,
        zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2 + (0.08 if subtext else 0),
        text, ha="center", va="center", fontsize=fontsize,
        fontweight="bold", color=text_color, zorder=4
    )
    if subtext:
        ax.text(
            x + w / 2, y + h / 2 - 0.28,
            subtext, ha="center", va="center", fontsize=subfontsize,
            color=text_color, alpha=0.85, zorder=4,
            style="italic"
        )


def draw_small_box(ax, x, y, w, h, text, color="#6BBF59", text_color="white",
                   fontsize=8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.2",
        facecolor=color, edgecolor="#333333", linewidth=1.0,
        zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color=text_color, zorder=4
    )


def draw_note(ax, x, y, text, fontsize=8, color="#666666"):
    ax.text(x, y, text, ha="left", va="center", fontsize=fontsize,
            color=color, style="italic", zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#555555", lw=1.5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->,head_width=0.3,head_length=0.4",
            color=color, lw=lw, shrinkA=2, shrinkB=2
        ),
        zorder=2
    )


# ===========================================================================
# TITLE
# ===========================================================================
ax.text(8, 9.6, "local-paper-brain  Architecture",
        ha="center", va="center", fontsize=16, fontweight="bold",
        color="#222222", zorder=5)
ax.text(8, 9.2, "Local-only research paper processing pipeline",
        ha="center", va="center", fontsize=10, color="#666666",
        style="italic", zorder=5)

# ===========================================================================
# INPUT LAYER
# ===========================================================================
draw_box(ax, 0.5, 7.8, 2.0, 0.9, "PDF Input",
         color="#7B68EE", subtext="arXiv / Journal PDFs")
draw_box(ax, 3.0, 7.8, 2.0, 0.9, "Text Extraction",
         color="#4A90D9", subtext="PyMuPDF (fitz)")
arrow(ax, 2.5, 8.25, 3.0, 8.25)

# ===========================================================================
# CHUNKING
# ===========================================================================
draw_box(ax, 5.5, 7.8, 2.0, 0.9, "Adaptive Chunking",
         color="#4A90D9", subtext="max_chunk_size=8000")
arrow(ax, 5.0, 8.25, 5.5, 8.25)

# Decision diamond
ax.plot([8.3, 8.8, 8.3, 7.8, 8.3],
        [8.25, 7.8, 7.35, 7.8, 8.25],
        color="#E67E22", lw=1.5, zorder=3)
ax.text(8.3, 7.8, "Size?", ha="center", va="center",
        fontsize=7, fontweight="bold", color="#E67E22", zorder=4)

# Short paper path (right)
arrow(ax, 8.8, 7.8, 10.0, 8.5)
draw_note(ax, 8.9, 8.85, "Short: single call", fontsize=7)

# Long paper path (down then right)
arrow(ax, 8.3, 7.35, 8.3, 6.5)
draw_note(ax, 8.4, 6.7, "Long: chunk → aggregate", fontsize=7)

# ===========================================================================
# LLM LAYER (central)
# ===========================================================================
draw_box(ax, 10.0, 7.5, 3.5, 1.0, "Local LLM Inference",
         color="#E74C3C",
         subtext="Qwen3.6-35B-A3B | 127.0.0.1:8080/v1")

# Metadata extraction arrow
arrow(ax, 7.5, 8.25, 10.0, 8.25)

# ===========================================================================
# PIPELINE STAGES (middle row, flowing right)
# ===========================================================================

# Stage boxes y=5.8 to 6.8
stage_y = 5.8
stage_h = 1.0
stage_w = 2.2

stages = [
    ("Metadata\nExtraction", "#3498DB", "title/authors/year/DOI"),
    ("Paper Card\nGeneration", "#2ECC71", "core problem / method /\nequations / results"),
    ("Taxonomy\nClassification", "#F39C12", "34 existing categories\nor propose new"),
    ("Knowledge\nGraph Entry", "#9B59B6", "5-12 nodes + typed edges\nJSONL format"),
    ("Output\nPersist", "#1ABC9C", "Markdown / JSONL / Log\npaper_cards/ graph/ taxonomy/ logs/"),
]

colors_stage = ["#3498DB", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
x_start = 0.5
gap = 0.3

for i, (title, color, desc) in enumerate(stages):
    x = x_start + i * (stage_w + gap)
    draw_box(ax, x, stage_y, stage_w, stage_h, title,
             color=color, fontsize=8, subtext=desc, subfontsize=6)
    if i < len(stages) - 1:
        arrow(ax, x + stage_w, stage_y + stage_h / 2,
              x + stage_w + gap, stage_y + stage_h / 2)

# Arrow from LLM down to pipeline
arrow(ax, 11.75, 7.5, 6.0, 6.8)

# ===========================================================================
# REASONING FLOW (bottom technical detail)
# ===========================================================================
tech_y = 3.8
draw_box(ax, 0.5, tech_y, 15.0, 1.5, "", color="#F0F0F0",
         text_color="#333333", fontsize=9)
ax.text(8.0, tech_y + 1.2, "Technical Implementation Details",
        ha="center", va="center", fontsize=10, fontweight="bold",
        color="#333333", zorder=4)

details = [
    "Python 3.9+ | PyMuPDF | urllib (raw HTTP, no httpx timeout issues)",
    "Retry: 3 attempts, exponential backoff (2^N s, max 30s)",
    "Reasoning model fallback: reasoning_content → content auto-extraction",
    "GBK-safe logging | Proxy bypass (no_proxy=127.0.0.1,localhost)",
    "Config-driven: config.yaml controls all paths, chunking, model params",
    "CLI: python run.py --input paper.pdf  |  --batch data/papers_in/"
]
for j, d in enumerate(details):
    ax.text(0.8, tech_y + 0.9 - j * 0.22, f"▸ {d}",
            ha="left", va="center", fontsize=6.5, color="#444444", zorder=4)

# ===========================================================================
# OUTPUT GALLERY (bottom)
# ===========================================================================
out_y = 1.5
outputs = [
    ("📄 Paper Cards", "data/paper_cards/\ngrover_*.md", "#2ECC71"),
    ("📂 Taxonomy", "data/taxonomy/\ntaxonomy.json\n(34 categories)", "#F39C12"),
    ("🔗 Graph", "data/graph/\ngrover_*.jsonl\n(5 nodes, 6 edges)", "#9B59B6"),
    ("📊 Logs", "data/logs/\napi_calls.jsonl\npipeline_*.log", "#1ABC9C"),
]

for i, (label, path, color) in enumerate(outputs):
    x = 0.5 + i * 3.9
    draw_box(ax, x, out_y, 3.5, 0.9, label,
             color=color, fontsize=8, subtext=path, subfontsize=6)

# Arrow from pipeline output to outputs
for i in range(4):
    x = x_start + i * (stage_w + gap) + stage_w / 2
    ax.plot([x, x], [stage_y, out_y + 0.9],
            color="#AAAAAA", lw=1.0, ls="--", zorder=1)
    ax.plot([x, 0.5 + i * 3.9 + 1.75], [out_y + 0.9, out_y + 0.9],
            color="#AAAAAA", lw=1.0, ls="--", zorder=1)

# ===========================================================================
# KEY STATS
# ===========================================================================
stats_y = 0.3
stats = [
    ("34", "Taxonomy\nCategories", "#3498DB"),
    ("60+", "PDF Papers\nin Library", "#2ECC71"),
    ("8-15", "Minutes\nper Paper", "#F39C12"),
    ("35B", "Model\nParameters", "#E74C3C"),
    ("100%", "Local\nOffline", "#9B59B6"),
]

for i, (num, label, color) in enumerate(stats):
    x = 0.5 + i * 3.2
    draw_small_box(ax, x, stats_y, 2.8, 0.55, "", color=color, fontsize=8)
    ax.text(x + 0.5, stats_y + 0.275, num,
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="white", zorder=4)
    ax.text(x + 1.8, stats_y + 0.275, label,
            ha="center", va="center", fontsize=6.5,
            color="white", zorder=4)

# ===========================================================================
# LEGEND
# ===========================================================================
ax.text(15.5, 0.3,
        "paper-brain v0.1.0\nhttps://github.com/your-username/paper-brain",
        ha="right", va="bottom", fontsize=6, color="#999999",
        style="italic", zorder=4)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
output_path = "architecture_diagram.png"
fig.tight_layout()
plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Diagram saved to {output_path}")
print(f"Size: {__import__('os').path.getsize(output_path) / 1024:.1f} KB")