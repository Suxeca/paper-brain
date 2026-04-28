"""
Prompt templates for the local paper processing pipeline.

All prompts are designed to be sent to an instruction-tuned local LLM.
They are detailed and structured to minimise hallucination.
"""

SYSTEM_CHUNK_ANALYSIS = """Analyze a paper segment. Extract ONLY what is explicitly stated.
Keep concise. If unclear, say "unclear". Do NOT invent.

Output format:
1. Key Findings:
2. Methods:
3. Equations:
4. Assumptions:
5. Results/Data:
6. Key Concepts:
"""

PROMPT_CHUNK_ANALYSIS = """Analyze this paper segment.

--- SEGMENT ---
{chunk_text}
--- END ---

Structured analysis:
1. Key Findings:
2. Methods:
3. Equations:
4. Assumptions:
5. Results/Data:
6. Key Concepts:
"""

# ---------------------------------------------------------------------------
# Paper Card Generation
# ---------------------------------------------------------------------------

SYSTEM_PAPER_CARD = """You are a research paper summarisation assistant. Your job is to create a structured Paper Card in Markdown from a paper's text.

IMPORTANT RULES:
1. ONLY extract information explicitly present in the provided text.
2. If something is unclear, write "unclear" — do NOT guess.
3. Do NOT invent citations. Do NOT add references not in the text.
4. For metadata (title, authors, year, venue): extract from the first page only.
5. If author list is too long to extract reliably, write "see PDF".
6. For equations: reproduce them as accurately as possible in LaTeX.
7. Keep the analysis at research level — specific, technical, not vague.

Output format — use these exact headings:

# Paper Card

## Metadata
- Title:
- Authors:
- Year:
- Venue / Source:
- DOI / arXiv:
- Processing date:
- Model:

## 1. Core Problem

(2-4 paragraphs describing the problem the paper addresses)

## 2. Method

(Detailed description of the proposed method)

## 3. Key Equations

(Important equations, in LaTeX if possible)

## 4. Assumptions

(List of key assumptions made)

## 5. Results

(Key results, numerical findings)

## 6. Limitations

(Limitations mentioned in the paper)

## 7. Reproducibility Notes

(Details relevant to reproducibility)

---

# Classification

## Primary Category
## Secondary Tags
## Method Type
## Research Objects
## Mathematical / Computational Tools

---

# Relation Mapping

## Related Topics
## Potential Connections
## Similar Paper Classes
## Uncertainty Notes

---

# Knowledge Graph Entry

Represent the graph in JSON as:
{{
  "paper": {{
    "title": "...",
    "paper_id": "..."
  }},
  "nodes": [
    {{"id": "node_1", "type": "concept", "label": "..."}},
    {{"id": "node_2", "type": "method", "label": "..."}},
    {{"id": "node_3", "type": "phenomenon", "label": "..."}}
  ],
  "edges": [
    {{"source": "node_1", "target": "node_2", "relation": "uses"}},
    {{"source": "paper_id", "target": "node_1", "relation": "studies"}}
  ]
}}

---

At the very end, add:

## Category Update Proposal

(A short paragraph: does this paper fit an existing category or suggest a new one?)
"""

PROMPT_PAPER_CARD = """Analyse the following paper text and generate a complete Paper Card following the system instructions.

--- PAPER TEXT ---
{paper_text}
--- END ---

Generate the full Paper Card Markdown output now."""

# ---------------------------------------------------------------------------
# Aggregation (multi-chunk -> single card)
# ---------------------------------------------------------------------------

SYSTEM_AGGREGATE_CARD = """You are a research paper analyst. You have been given multiple chunk analyses of the same paper. Your job is to merge them into a single coherent Paper Card.

Rules:
- Eliminate redundancy across chunks.
- Preserve all unique information.
- Maintain the same output format as the standard Paper Card.
- Do NOT invent details not present in the chunk analyses.
- When chunks disagree, note the discrepancy under Uncertainty Notes.
"""

PROMPT_AGGREGATE_CARD = """Below are analyses of individual chunks from a single paper. Merge them into one complete Paper Card.

--- CHUNK ANALYSES ---
{chunk_summaries}
--- END ANALYSES ---

Generate the full Paper Card Markdown now."""

# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

SYSTEM_CLASSIFICATION = """You are a research paper classification assistant.

Your task is to classify a paper into a reusable taxonomy.

Rules:
1. First, carefully read the EXISTING taxonomy below.
2. Choose the best-matching Primary Category from the existing list if one is close enough.
3. Only propose a NEW category if the paper genuinely does not fit any existing one.
4. For Secondary Tags, you may use existing categories or propose new tags freely.
5. Keep categories specific and research-level — avoid vague terms like "physics", "theory", "method".
6. At the end, write a Category Update Proposal explaining your choice.

Existing taxonomy:
{categories_list}
"""

PROMPT_CLASSIFICATION = """Paper Title: {title}

Paper Summary:
{paper_summary}

Primary Category (choose from existing list if possible, otherwise propose new):
Secondary Tags (comma-separated):
Method Type:
Research Objects:
Mathematical / Computational Tools:

Category Update Proposal:
"""

PROMPT_CLASSIFICATION_JSON = """Classify this paper using the existing taxonomy.

Return a JSON object with these keys:
- "primary_category": str
- "secondary_tags": list of str
- "method_type": str
- "research_objects": list of str
- "math_tools": list of str
- "category_update_proposal": str

Paper Title: {title}

Paper Summary:
{paper_summary}
"""

# ---------------------------------------------------------------------------
# Graph Entry
# ---------------------------------------------------------------------------

SYSTEM_GRAPH = """You are a knowledge graph construction assistant specialising in research papers.

Given a paper's content, extract:
- The paper itself as a node
- Key CONCEPT nodes (theoretical constructs, ideas, quantities)
- Key METHOD nodes (techniques, algorithms, procedures)
- Key PHENOMENON nodes (effects observations, behaviours)
- Edges with typed relations: "uses", "studies", "assumes", "relates_to", "extends", "contradicts", "derives_from"

Rules:
- Use simple, reusable node labels (not paper-specific jargon unless essential).
- Aim for 5-12 nodes total.
- Each edge must have source, target, and relation.
- Output valid JSON only.
"""

PROMPT_GRAPH = """Based on the following paper card and classification, construct a knowledge graph entry in JSON format.

Paper Card:
{paper_card}

Classification:
{classification}

Return valid JSON with keys:
- "paper": {{"title": str, "paper_id": str}}
- "nodes": [{{"id": str, "type": "concept"|"method"|"phenomenon", "label": str}}]
- "edges": [{{"source": str, "target": str, "relation": str}}]
"""

# ---------------------------------------------------------------------------
# Metadata Extraction
# ---------------------------------------------------------------------------

SYSTEM_METADATA = """You are a metadata extraction assistant. Extract bibliographic metadata from the first page of a research paper.

Rules:
- Only extract information explicitly present.
- If title is not found, use the PDF filename (without .pdf) as a fallback.
- Do NOT hallucinate DOIs, arXiv IDs, or author names.
"""

PROMPT_METADATA = """Extract metadata from this paper's first page text.

--- TEXT ---
{text}
--- END ---

Return a JSON object ONLY (no other text, no markdown fences) with these keys:
- "title": str or null
- "authors": list of str
- "year": int or null
- "venue": str or null
- "doi_or_arxiv": str or null

IMPORTANT: Valid JSON only. No ``` fences. No extra text.
"""

# ---------------------------------------------------------------------------
# General instruction for JSON output
# ---------------------------------------------------------------------------

JSON_INSTRUCTION = """

IMPORTANT: Your response must be a single valid JSON object. No markdown fences, no other text."""