#!/usr/bin/env python3
"""
lint_manuscript_style.py
------------------------
Deterministic text linter enforcing anti-LLM stylistic directives,
ISO 24495-3:2026 (Plain language — Part 3: Science writing), and
Dr. Sergei L. Kosakovsky Pond's scientific manuscript style:
1. Scans for banned LLM vocabulary, DevOps/SaaS jargon, and rhetorical clichés.
2. Flags tool anthropomorphism (tools/models acting as cognitive or policing agents).
3. Flags preachy moralizing paragraph closers ("must not be conflated/mistaken").
4. Enforces strict frequency caps on "Rather than" sentence structures and mantra repetition.
5. Detects trailing participial clauses terminating sentences.
6. Flags formulaic textbook openings and aspirational synthetic closings.
7. Computes sentence-length distributions and burstiness (standard deviation).
8. Enforces sentence length bounds, punch-and-unpack cadence, and ISO 24495-3 acronym hygiene.
9. Flags psycholinguistic working-memory locality hazards (4+ stacked noun/nominalization modifiers and >18-word delayed-verb subject spans).

Usage:
    python lint_manuscript_style.py manuscript.tex
    python lint_manuscript_style.py --abstract-only chronaeon_pitch.tex
    cat draft.txt | python lint_manuscript_style.py -
"""

import sys
import os
import re
import argparse
import numpy as np
from typing import List, Tuple, Dict, Any

# Unconditionally banned LLM filler / cliché tokens
BANNED_WORDS = [
    r"\bcrucially\b",
    r"\bpivotal(?:ly)?\b",
    r"\bparamount\b",
    r"\btension\b",
    r"\bdelicate\b",
    r"\bmultifaceted\b",
    r"\bintricate(?:ly)?\b",
    r"\bindispensable\b",
    r"\bseamless(?:ly)?\b",
    r"\brevolutioniz(?:e|ing|ed)\b",
    r"\bgame-changing\b",
    r"\bground-breaking\b",
    r"\bunprecedented\b",
    r"\btapestry\b",
    r"\btestament\b",
    r"\bbeacon\b",
    r"\bfoster(?:ing|ed|s)?\b",
    r"\bto\s+harness\b",
    r"\bharness(?:ing|ed|es)\b",
    r"\bdelv(?:e|ing|ed|es)\b",
    r"\bwatershed\b",
    r"\blinchpin\b",
    r"\bdouble-edged sword\b",
    r"\bshed(?:ding)? light on\b",
    r"\bpav(?:e|ing|ed|es) the way for\b",
    r"\billuminat(?:e|ing|ed|es)\b",
    r"\bshowcas(?:e|ing|ed|es)\b",
    r"\bblack box\b",
    r"\bgold-standard\b",
    r"\bcopious\b",
    r"\bdemystify(?:ing|ed|es)?\b",
    r"\bit is important to (?:note|remember|recognize)\b",
    r"\bit is worth (?:noting|mentioning)\b",
    r"\bplanetary\b",
    r"\bdeliver(?:ed|ing|s)?\b",
    r"\bexpose(?:d|ing|s)?\b",
    r"\bdeploy(?:ed|ing|s)?\b",
    r"\bdecipher(?:ed|ing|s)?\b",
    r"\bdecode(?:d|ing|s)?\b",
    r"\bunlock(?:ed|ing|s)?\b",
    r"\bunravel(?:ed|ing|s)?\b",
    r"\bcrucible\b",
    r"\bproving ground\b",
    r"\binterrogat(?:e|ed|ing|es)\b",
    r"\bcollud(?:e|ed|ing|es)\b",
    # DevOps, SaaS, and Cybersecurity Jargon
    r"\bfirewall\b",
    r"\bcomputational perimeter\b",
    r"\boperational perimeter\b",
    r"\bwaterfall\b",
    r"\bhipaa\b",
    r"\bgdpr\b",
    r"\bmodel context protocol\b",
    r"\bpre-flight\b",
    r"\bturnkey\b",
    r"\bplug-and-play\b",
    r"\bproduction-ready\b",
    r"\bproduction grade\b",
    # Preachy / Moralizing Didactic Closers
    r"\bmust not be (?:conflated|mistaken)\b",
    r"\bprovides an operational principle\b",
    r"\bserves as a cautionary tale\b",
    r"\bit is essential that (?:researchers|investigators)\b",
    # bioRxiv DURC / Biosecurity automated screening triggers
    r"\breverse-genetics chimeras?\b",
    r"\bengineered chimeras?\b",
    r"\bfrozen laboratory controls?\b",
    r"\bpassaged culture strains?\b",
    r"\bforensic anomaly audit\b",
    # Academic appeasement & benchmark boosterism
    r"\bdoes not replace\s+.+?,\s*but expands\b",
    r"\bunbeatable win rate\b",
    r"\bwin rate\b",
    r"\bcrushes\b",
    r"\boutclasses\b",
]

# Anthropomorphic tool verbs: tools/models cannot be subjects of cognitive, judicial, or enforcement verbs
TOOL_ANTHROPOMORPHIC_VERBS = [
    r"\b(?:\\?ChronAeon|HyphAeon|AutoClock|BEAST|TreeTime|TargetedBeast|LSD2?|MCMCTree|IQ-TREE|SQUINT|Bushwhacker|MAFFT|MUSCLE5?|CLUSTAL(?:\s*W|\s*Omega)?|ClustalO|PRANK|MACSE|FAMSA|trimAl|Gblocks|GUIDANCE|BLAST|HMMER)\s+(?:inspects?|intercepts?|arbitrates?|quarantines?|segregates?|diagnoses?|decides?|safeguards?|polices?|triages?|dates?|resolves?|navigates?|sidesteps?|struggles?|discovers?|recognizes?|detects?)\b"
]

# Statistical / Domain Context Rules:
# "robust" and "robustness" are permitted ONLY in genuine statistical or mathematical contexts
STATISTICAL_ROBUST_ALLOWED = [
    r"\brobust(?:ness)?\s+(?:to|against)\b",
    r"\b(?:statistically|mathematically|computationally|empirically)\s+robust\b",
    r"\brobust\s+(?:estimator|estimation|inference|statistic|test|scoring|score|regression|covariance|variance|standard error|standard errors|procedure|statistical test)s?\b",
    r"\brobustness\s+of\s+(?:the\s+|our\s+)?(?:estimator|estimate|estimation|inference|parameter|conclusion|statistic|result)s?\b",
    r"\b(?:assess|evaluat|test|demonstrat|verif|check)\w*\s+(?:the\s+)?robustness\b",
    r"\bappear(?:s|ed)?\s+robust\s+to\b",
]

# Literal annotation contexts where "highlight" is permitted:
LITERAL_HIGHLIGHT_ALLOWED = [
    r"\bhighlight(?:s|ed|ing)?\s+(?:in|by|using)\s+(?:red|color|bold|figure|fig\.|table|datamonkey|ui|gui)\b",
    r"\b(?:to|can|will)\s+highlight\s+(?:mutations?|sites?|codons?|residues?|branches?|lineages?|substitutions?)\b",
    r"\bhighlight(?:s|ed)?\s+(?:mutations?|sites?|codons?|residues?|branches?|lineages?|substitutions?)\b",
    r"\bhighlight(?:s|ed)?\s+(?:flaws?|errors?|discrepancies|mismatches|biases)\b",
]

TRAILING_PARTICIPLES = [
    r",\s+(?:which\s+|that\s+)?highlighting\b",
    r",\s+(?:which\s+|that\s+)?demonstrating\b",
    r",\s+(?:which\s+|that\s+)?underscoring\b",
    r",\s+(?:which\s+|that\s+)?paving the way\b",
    r",\s+(?:which\s+|that\s+)?leaving\b",
    r",\s+(?:which\s+|that\s+)?reflecting\b",
    r",\s+(?:which\s+|that\s+)?enabling\b",
    r",\s+(?:which\s+|that\s+)?establishing\b",
    r",\s+(?:which\s+|that\s+)?illustrating\b",
    r",\s+(?:which\s+|that\s+)?confirming\b",
    r",\s+(?:which\s+|that\s+)?implying\b",
    r",\s+(?:which\s+|that\s+)?producing\b",
    r",\s+(?:which\s+|that\s+)?generating\b",
    r",\s+(?:which\s+|that\s+)?making\b",
    r",\s+(?:which\s+|that\s+)?turning\b",
    r",\s+(?:which\s+|that\s+)?forcing\b",
    r",\s+(?:which\s+|that\s+)?creating\b",
    r",\s+(?:which\s+|that\s+)?reducing\b",
    r",\s+(?:which\s+|that\s+)?shrinking\b",
    r",\s+(?:which\s+|that\s+)?propagating\b",
    r",\s+(?:which\s+|that\s+)?replacing\b",
    r",\s+(?:typically|often|frequently|routinely)\s+[a-z]+ing\b",
]

OPENING_CLICHES = [
    r"^\s*[A-Z][a-zA-Z\s\-]+?\s+is\s+(?:fundamental|central|crucial|vital|essential|key)\s+to\b",
    r"^\s*[A-Z][a-zA-Z\s\-]+?\s+plays?\s+a\s+(?:vital|central|key|crucial|fundamental)\s+role\s+in\b",
]

CLOSING_CLICHES = [
    r"\b[Bb]y bridging\s+.+?\bestablishes\b",
    r"\b[Uu]ltimately,\s+",
    r"\b[Ii]n conclusion,\s+",
    r"\bpaving the way for\b",
]

NON_ABSTRACT_NOMS = {
    "mention", "mentions", "question", "questions", "partition", "partitions",
    "position", "positions", "condition", "conditions", "transition", "transitions",
    "function", "functions", "document", "documents", "implement", "implements",
    "supplement", "supplements", "experiment", "experiments", "comment", "comments",
    "segment", "segments", "fragment", "fragments", "reference", "references",
    "sequence", "sequences", "influence", "influences", "experience", "experiences",
    "balance", "balances", "distance", "distances", "advance", "advances",
    "witness", "witnesses", "proportion", "proportions", "version", "versions",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "empty", "pretty", "dirty",
}

STACK_FILLER_NOUNS = {
    "parameter", "parameters", "threshold", "thresholds", "model", "models",
    "matrix", "matrices", "rate", "rates", "score", "scores", "state", "states",
    "error", "errors", "level", "levels", "branch", "branches", "codon", "codons",
    "site", "sites", "column", "columns", "frame", "frames", "tree", "trees",
    "graph", "graphs", "path", "paths", "window", "windows", "profile", "profiles",
    "pipeline", "pipelines", "framework", "frameworks", "system", "systems",
    "method", "methods", "algorithm", "algorithms", "metric", "metrics",
    "feature", "features", "data", "value", "values", "distribution", "distributions",
    "regime", "regimes", "cohort", "cohorts", "locus", "loci", "domain", "domains",
    "phase", "phases", "clade", "clades", "occupancy", "lineage", "lineages",
}

LEADING_ADVERBIAL_OPENER = re.compile(
    r"^(?:When|Whenever|While|Whereas|Although|Though|Even\s+though|Because|Since|If|Unless|Once|After|Before|Until|As|Whether|"
    r"Across|In|Inside|Within|On|Upon|At|By|For|From|Under|Over|Beyond|Between|Among|Through|Throughout|During|Despite|Unlike|Without|With|Against|Along|Alongside|Around|Behind|Below|Beneath|Beside|Besides|Near|Toward|Towards|Via|"
    r"Given|Provided|Assuming|Using|Applying|Combining|Comparing|Following|Including|Excluding|Notwithstanding|To\s+[a-z]+|Here|There|More\s+[a-z]+ly|"
    r"In\s+other\s+words|For\s+example|For\s+instance|In\s+particular|In\s+practice|In\s+contrast|By\s+contrast|At\s+the\s+same\s+time|Of\s+course|[A-Z][a-z]+ly)\b"
)

CENTER_EMBED_SUBJECT_PAT = re.compile(
    r"^((?:The|A|An|This|These|Those|Such|Its|Our|Their|Every|Each|All|Most|Many|Several|Both|[A-Z][a-z0-9\-]+)\s+"
    r"[^,;:]{2,90}?,\s+(?:which|who|whom|whose|where)\s+[^,;]{50,280}?,\s+)([a-z]{3,})\b"
)

BARE_AUX_DELAY_PAT = re.compile(
    r"^((?:The|A|An|This|These|Those|Such|Its|Our|Their|Every|Each)\s+(?:[a-zA-Z0-9\-]+\s+){18,35}?)"
    r"(?:is|are|was|were|has|have|had|can|could|will|would|may|might|must|should|do|does|did)\b"
)

FINITE_CLAUSE_HINT = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|can|could|will|would|may|might|must|should|do|does|did|"
    r"that|which|who|where|when|while|whereas|although|because|since|if)\b",
    re.IGNORECASE,
)


def _is_pure_nominalization(tok: str) -> bool:
    base = tok.lower().split("-")[-1]
    if len(base) < 6 or base in NON_ABSTRACT_NOMS:
        return False
    return bool(re.search(r"(?:tion|sion|ment|ance|ence|ancy|ency|ity|ness|ertainty)s?$", base))


def detect_nominalization_stacks(sentence: str) -> List[str]:
    s_clean = re.sub(r"\([^)]*\)", " , ", sentence)
    hits: List[str] = []
    for clause in re.split(r"[,;:—()\[\]]+", s_clean):
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", clause)
        i = 0
        while i < len(words):
            if _is_pure_nominalization(words[i]) or words[i].lower().split("-")[-1] in STACK_FILLER_NOUNS:
                j = i
                while j < len(words) and (
                    _is_pure_nominalization(words[j])
                    or words[j].lower().split("-")[-1] in STACK_FILLER_NOUNS
                ):
                    j += 1
                span = words[i:j]
                n_nom = sum(1 for w in span if _is_pure_nominalization(w))
                if (len(span) >= 4 and n_nom >= 3) or (len(span) >= 5 and n_nom >= 2):
                    hits.append(" ".join(span))
                i = j
            else:
                i += 1
    return hits


def detect_delayed_subject_verb(sentence: str):
    s_np = re.sub(r"\([^)]*\)", "", sentence).strip()
    if LEADING_ADVERBIAL_OPENER.match(s_np):
        return None
    m_ce = CENTER_EMBED_SUBJECT_PAT.match(s_np)
    if m_ce and len(m_ce.group(1).split()) >= 20:
        return ("center-embedded subject", len(m_ce.group(1).split()), m_ce.group(0).strip())
    m_bare = BARE_AUX_DELAY_PAT.match(s_np)
    if m_bare and not FINITE_CLAUSE_HINT.search(m_bare.group(1)):
        return ("pre-verbal subject", len(m_bare.group(1).split()), m_bare.group(0).strip())
    return None


def strip_latex_comments_and_markup(raw: str) -> str:
    is_latex = (r"\documentclass" in raw or r"\begin{document}" in raw or r"\section" in raw)

    if is_latex:
        lines = []
        for line in raw.splitlines():
            # Remove comments not escaped by backslash
            idx = 0
            clean_line = ""
            while idx < len(line):
                if line[idx] == "%" and (idx == 0 or line[idx - 1] != "\\"):
                    break
                clean_line += line[idx]
                idx += 1
            lines.append(clean_line)
        text = "\n".join(lines)

        # If full LaTeX document, strip preamble before \begin{document}
        if r"\begin{document}" in text:
            text = text.split(r"\begin{document}", 1)[1]
        # If title/author metadata precedes abstract, start from abstract
        if r"\begin{abstract}" in text:
            text = r"\begin{abstract}" + text.split(r"\begin{abstract}", 1)[1]
        if r"\bibliography" in text:
            text = text.split(r"\bibliography", 1)[0]
        if r"\end{document}" in text:
            text = text.split(r"\end{document}", 1)[0]

        # Strip non-prose tabular, tikzpicture, and graphic environments
        text = re.sub(r"\\begin\{(?:tabular\*?|tabularx|tikzpicture)\}.*?\\end\{(?:tabular\*?|tabularx|tikzpicture)\}", " ", text, flags=re.DOTALL)

        # Strip citation, cross-referencing, and label commands
        text = re.sub(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{[^}]*\}", "", text)
        text = re.sub(r"\\(?:label|ref|eqref|pageref)\{[^}]*\}", "", text)
        text = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", " ", text)
        # Strip author editorial review comments [AUTHOR: ...]
        text = re.sub(r"\[[A-Z0-9_\-]+:.*?\]", " ", text, flags=re.DOTALL)

        # Strip structural environment delimiters (including optional brackets like [t!])
        text = re.sub(r"\\begin\{[a-zA-Z*]+\}(?:\[[^\]]*\])?", " ", text)
        text = re.sub(r"\\end\{[a-zA-Z*]+\}", " ", text)

        # Ensure section headers, captions, and marginnote \entry{term}{defn} end with a period for clean sentence boundary
        text = re.sub(r"\\(?:sub)*section\*?\{([^}]*?)\.?\}", r"\1. ", text)
        text = re.sub(r"\\caption\*?\{", ". ", text)
        text = re.sub(r"\\entry\{([^}]*)\}\{([^}]*?)\.?\}", r"\1: \2. ", text)

        # Strip basic math delimiters before stripping LaTeX commands
        text = re.sub(r"\$\$.*?\$\$", " MATH ", text, flags=re.DOTALL)
        text = re.sub(r"\$.*?\$", " MATH ", text)

        # Preserve tool macros as plain text before general command stripping
        text = re.sub(r"\\(ChronAeon|HyphAeon|AutoClock)\b", r"\1", text)
        # Unwrap inline text formatting (\texttt, \emph, \textbf, \textit) before \entry
        text = re.sub(r"\\(?:texttt|emph|textbf|textit)\{([^}]*)\}", r"\1", text)
        text = re.sub(r"\\entry\{([^}]*)\}\{([^}]*?)\.?\}", r"\1: \2. ", text)

        # Strip remaining LaTeX formatting and sizing commands
        text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{([^}]*)\})?", r"\1", text)
    else:
        text = raw
        # Strip YAML frontmatter (--- ... ---) at top of file
        text = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
        # If title/author affiliation metadata precedes ## Abstract, start at ## Abstract
        if re.search(r"(?m)^##\s+Abstract\b", text):
            text = re.split(r"(?m)(?=^##\s+Abstract\b)", text, maxsplit=1)[1]
        # Strip ## Keywords block if present
        text = re.sub(r"(?ms)^##\s+Keywords\s*\n+.*?(?=\n+##\s+|\Z)", "", text)
        # Strip markdown fenced code blocks (```...```)
        text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        # Strip pandoc citation brackets [@CiteKey; @CiteKey2]
        text = re.sub(r"\[@[a-zA-Z0-9_:\-;,\s@]+\]", "", text)
        # Unwrap markdown inline code (`...`) to keep the token without backticks
        text = re.sub(r"`([^`\n]+)`", r"\1", text)
        # Strip markdown table rows (| ... |)
        text = re.sub(r"(?m)^\s*\|.*\|.*$", " ", text)
        # Strip list markers (- , * , 1. , etc.) so sentences start with capital letters
        text = re.sub(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", "", text)
        # Strip pandoc fenced div markers (::: {.sidebar} or :::)
        text = re.sub(r"(?m)^\s*:::.*$", "", text)
        # Strip markdown headers (# ...) so headings are not counted as body sentences
        text = re.sub(r"(?m)^#+\s*.*?$", "", text)

    # Strip any remaining basic math delimiters
    text = re.sub(r"\$\$.*?\$\$", " MATH ", text, flags=re.DOTALL)
    text = re.sub(r"\$.*?\$", " MATH ", text)
    return text


def extract_abstract(raw: str) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, flags=re.DOTALL)
    if m:
        return m.group(1)
    m_md = re.search(r"(?m)^##+\s*Abstract\s*\n(.*?)(?=\n##+\s+|\Z)", raw, flags=re.DOTALL)
    if m_md:
        return m_md.group(1)
    return raw


def split_sentences(text: str) -> List[str]:
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # Split on terminal punctuation followed by space and capital letter or opening quote/italic/paren
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[*\"'(\[A-Z0-9])", text)
    cleaned = []
    for s in raw_sents:
        s = s.strip()
        if len(s) > 1:
            cleaned.append(s)
    return cleaned


def lint_text(text: str, is_abstract: bool = False) -> Dict[str, Any]:
    clean_text = strip_latex_comments_and_markup(text)
    sentences = split_sentences(clean_text)

    violations: List[Dict[str, Any]] = []

    # 1. Lexical checks
    for pat in BANNED_WORDS:
        for m in re.finditer(pat, clean_text, flags=re.IGNORECASE):
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "LEXICAL_BANNED_WORD",
                "match": m.group(0),
                "snippet": f"...{snippet.strip()}...",
                "severity": "ERROR",
                "message": "Banned LLM filler, DevOps/SaaS jargon, or moralizing didactic phrasing.",
            })

    # 1b. Context-aware check: "robust" / "robustness"
    for m in re.finditer(r"\brobust(?:ness)?\b", clean_text, flags=re.IGNORECASE):
        start = max(0, clean_text.rfind(".", 0, m.start()) + 1)
        end = clean_text.find(".", m.end())
        if end == -1:
            end = len(clean_text)
        sent_context = clean_text[start:end].strip()

        is_stat_allowed = any(re.search(pat, sent_context, flags=re.IGNORECASE) for pat in STATISTICAL_ROBUST_ALLOWED)
        if not is_stat_allowed:
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "PUFFERY_ROBUST",
                "match": m.group(0),
                "snippet": f"...{snippet.strip()}...",
                "severity": "ERROR",
                "message": "Generic puffery usage of 'robust'. Permitted only in statistical contexts (e.g., 'robust to model misspecification', 'robust estimator').",
            })

    # 1c. Context-aware check: "highlight"
    for m in re.finditer(r"\bhighlight(?:ing|ed|s)?\b", clean_text, flags=re.IGNORECASE):
        start = max(0, clean_text.rfind(".", 0, m.start()) + 1)
        end = clean_text.find(".", m.end())
        if end == -1:
            end = len(clean_text)
        sent_context = clean_text[start:end].strip()

        if re.search(r",\s+(?:which\s+|that\s+)?highlighting\b", sent_context, flags=re.IGNORECASE):
            continue

        is_literal_allowed = any(re.search(pat, sent_context, flags=re.IGNORECASE) for pat in LITERAL_HIGHLIGHT_ALLOWED)
        if not is_literal_allowed:
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "RHETORICAL_VERB_WEAK",
                "match": m.group(0),
                "snippet": f"...{snippet.strip()}...",
                "severity": "WARNING",
                "message": "Weak rhetorical verb 'highlight'. Prefer decisive verbs ('demonstrate', 'reveal', 'resolve', 'identify') unless literally annotating structural/graphical features.",
            })

    # 1d. Context-aware check: "underscore"
    for m in re.finditer(r"\bunderscor(?:e|ing|ed|es)\b", clean_text, flags=re.IGNORECASE):
        start = max(0, clean_text.rfind(".", 0, m.start()) + 1)
        end = clean_text.find(".", m.end())
        if end == -1:
            end = len(clean_text)
        sent_context = clean_text[start:end].strip()

        if re.search(r",\s+(?:which\s+|that\s+)?underscoring\b", sent_context, flags=re.IGNORECASE):
            continue

        snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
        violations.append({
            "type": "RHETORICAL_VERB_WEAK",
            "match": m.group(0),
            "snippet": f"...{snippet.strip()}...",
            "severity": "WARNING",
            "message": "Weak rhetorical verb 'underscore'. Prefer decisive verbs ('demonstrate', 'expose', 'confirm').",
        })

    # 1e. Tool Anthropomorphism: Tool acting as cognitive/policing agent
    for pat in TOOL_ANTHROPOMORPHIC_VERBS:
        for m in re.finditer(pat, clean_text, flags=re.IGNORECASE):
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "TOOL_ANTHROPOMORPHISM",
                "match": m.group(0),
                "snippet": f"...{snippet.strip()}...",
                "severity": "ERROR",
                "message": "Tool or method cast as active cognitive, judicial, or enforcement agent. Rephrase objectively (e.g. 'Using ChronAeon, we estimated...' or 'The algorithm evaluates...').",
            })

    # 1f. Frequency of 'Rather than' template
    rather_than_matches = list(re.finditer(r"\brather than\b", clean_text, flags=re.IGNORECASE))
    max_rather_than = 1 if is_abstract else 3
    if len(rather_than_matches) > max_rather_than:
        for m in rather_than_matches[max_rather_than:]:
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "OVERUSED_RATHER_THAN_TEMPLATE",
                "match": f"'rather than' count ({len(rather_than_matches)} > max {max_rather_than})",
                "snippet": f"...{snippet.strip()}...",
                "severity": "ERROR",
                "message": "Overused contrastive 'Rather than X, Y' formula. State findings and methods directly without reflexive negative framing.",
            })

    # 1g. Slogan / Mantra Repetition Checks
    closed_form_matches = list(re.finditer(r"\bclosed-form\b", clean_text, flags=re.IGNORECASE))
    max_closed_form = 1 if is_abstract else 6
    if len(closed_form_matches) > max_closed_form:
        violations.append({
            "type": "REPETITIVE_MANTRA_CHOP",
            "match": f"'closed-form' repeated {len(closed_form_matches)} times (max {max_closed_form})",
            "snippet": f"Found {len(closed_form_matches)} occurrences across document.",
            "severity": "WARNING",
            "message": "Repeated slogan/mantra chanting of 'closed-form'. State analytical tractability in methods/derivations; do not use as a decorative branding adjective.",
        })

    tree_free_matches = list(re.finditer(r"\b(?:without trees|tree-free)\b", clean_text, flags=re.IGNORECASE))
    max_tree_free = 1 if is_abstract else 6
    if len(tree_free_matches) > max_tree_free:
        violations.append({
            "type": "REPETITIVE_MANTRA_CHOP",
            "match": f"'tree-free / without trees' repeated {len(tree_free_matches)} times (max {max_tree_free})",
            "snippet": f"Found {len(tree_free_matches)} occurrences across document.",
            "severity": "WARNING",
            "message": "Repeated slogan chanting of 'tree-free'. Frame methodological advances factually without branding slogans.",
        })

    manifold_matches = list(re.finditer(r"\bmanifolds?\b", clean_text, flags=re.IGNORECASE))
    max_manifold = 2 if is_abstract else 10
    if len(manifold_matches) > max_manifold:
        violations.append({
            "type": "REPETITIVE_MANIFOLD_JARGON",
            "match": f"'manifold' repeated {len(manifold_matches)} times (max {max_manifold})",
            "snippet": f"Found {len(manifold_matches)} occurrences across document.",
            "severity": "WARNING",
            "message": "Repeated geometric jargon 'manifold'. Prefer precise mathematical terms: 'distance matrix', 'pairwise divergence', 'metric space', or 'continuous embedding'.",
        })

    # 1h. This/These + noun opener check
    # In the @papers corpus, cohesive openers ("This assumption...", "This approach...", "These results...")
    # are natural narrative glue; only flag consecutive usage or excessive monoculture (>12% of sentences).
    this_these_openers = []
    prev_was_this_these = False
    for idx, s in enumerate(sentences, 1):
        m = re.match(r"^(?:This|These)\s+([a-zA-Z]+)", s.strip())
        if m:
            this_these_openers.append((idx, m.group(0), s))
            if prev_was_this_these:
                snippet = s[:80] + ("..." if len(s) > 80 else "")
                violations.append({
                    "type": "CONSECUTIVE_THIS_THESE_OPENERS",
                    "match": f"Sentence {idx} starts with '{m.group(0)}' immediately after another 'This/These' opener",
                    "snippet": snippet,
                    "severity": "WARNING",
                    "message": "Avoid starting consecutive sentences with 'This/These + [noun]'. Vary sentence transitions.",
                })
            prev_was_this_these = True
        else:
            prev_was_this_these = False

    max_this_these = 2 if is_abstract else max(6, int(len(sentences) * 0.12))
    if len(this_these_openers) > max_this_these:
        for idx, match_text, s in this_these_openers[max_this_these:]:
            snippet = s[:80] + ("..." if len(s) > 80 else "")
            violations.append({
                "type": "THIS_THESE_NOUN_OPENER",
                "match": f"Sentence {idx} starts with '{match_text}' ({len(this_these_openers)} > max {max_this_these})",
                "snippet": snippet,
                "severity": "WARNING",
                "message": "Excessive 'This/These + [noun]' sentence openers (>12% of sentences). Balance demonstrative cohesion with explicit subjects.",
            })

    # 1i. Directly adverb check
    directly_matches = list(re.finditer(r"\bdirectly\b", clean_text, flags=re.IGNORECASE))
    max_directly = 1 if is_abstract else max(8, len(sentences) // 25)
    if len(directly_matches) > max_directly:
        for m in directly_matches[max_directly:]:
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "DIRECTLY_ADVERB_OVERUSE",
                "match": f"'directly' count ({len(directly_matches)} > max {max_directly})",
                "snippet": f"...{snippet.strip()}...",
                "severity": "WARNING",
                "message": "Overuse of 'directly' adverb. Keep only where mathematically or physically meaningful (e.g., 'estimated directly from'); delete when redundant.",
            })

    # 1j. Prose semicolon check
    if is_abstract:
        sc_matches = list(re.finditer(r";", clean_text))
        if len(sc_matches) > 1:
            for m in sc_matches[1:]:
                snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
                violations.append({
                    "type": "ABSTRACT_SEMICOLON",
                    "match": ";",
                    "snippet": f"...{snippet.strip()}...",
                    "severity": "WARNING",
                    "message": "At most 1 semicolon permitted in scientific abstracts. Prefer subordinate clauses or separate sentences.",
                })
    else:
        # In narrative prose, only flag excessive semicolons (>1 per 12 sentences)
        t_noparen = re.sub(r"\([^)]*\)", "", clean_text)
        t_noparen = re.sub(r"\\[;,]", "", t_noparen)
        clause_sc_matches = list(re.finditer(r";\s+(?:this|these|which|that|[a-z])", t_noparen))
        max_sc = max(20, len(sentences) // 12)
        if len(clause_sc_matches) > max_sc:
            for m in clause_sc_matches[max_sc:]:
                snippet = t_noparen[max(0, m.start() - 30) : min(len(t_noparen), m.end() + 30)]
                violations.append({
                    "type": "PROSE_SEMICOLON_HYPERINFLATION",
                    "match": m.group(0).strip(),
                    "snippet": f"...{snippet.strip()}...",
                    "severity": "WARNING",
                    "message": "Excessive semicolons joining independent clauses in body prose. Prefer subordinate clauses (', whereas...', ', although...') or periods.",
                })

    # 1k. ISO 24495-3:2026 Acronym Discipline: flag single-use defined acronyms in full documents
    if not is_abstract and len(sentences) >= 25:
        exempt_acronyms = {
            "MATH", "DNA", "RNA", "ATP", "GTP", "CPU", "GPU", "RAM", "MPI", "SIMD",
            "USA", "NIH", "NSF", "WHO", "FDA", "CDC", "ENA", "SRA", "DDBJ", "NCBI",
            "FDR", "FWER", "AIC", "BIC", "LRT", "MLE", "MCMC", "LOOCV", "ROC", "AUC",
            "PCA", "UMAP", "TSNE", "WGS", "WES", "UTR", "ORF", "CDS", "CSV", "TSV",
            "JSON", "HTML", "PDF", "SVG", "PNG", "CLI", "GUI", "API", "URL", "DOI",
            "DURC", "IQR", "SEM", "STD", "III", "VII", "VIII",
        }
        seen_defs = set()
        for m in re.finditer(r"\(([A-Z]{3,6})\)", clean_text):
            acr = m.group(1)
            if acr in exempt_acronyms or acr in seen_defs:
                continue
            seen_defs.add(acr)
            occurrences = len(re.findall(rf"\b{acr}s?\b", clean_text))
            if occurrences == 1:
                snippet = clean_text[max(0, m.start() - 35) : min(len(clean_text), m.end() + 25)]
                violations.append({
                    "type": "ISO24495_SINGLE_USE_ACRONYM",
                    "match": f"({acr}) defined once and never reused",
                    "snippet": f"...{snippet.strip()}...",
                    "severity": "WARNING",
                    "message": "ISO 24495-3:2026 (Clause 5.3.3): Do not coin single-use acronyms. Write the full term out in plain text unless the abbreviation is reused.",
                })

    # 2. Trailing participles and LLM em-dash summary tails ("—a [noun] that...")
    for pat in TRAILING_PARTICIPLES:
        for m in re.finditer(pat, clean_text, flags=re.IGNORECASE):
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "TRAILING_PARTICIPLE",
                "match": m.group(0).strip(),
                "snippet": f"...{snippet.strip()}...",
                "severity": "ERROR",
                "message": "Trailing participial clause. Replace with a finite clause (', which shows...', 'because...') or an independent sentence.",
            })

    for m in re.finditer(r"—\s*(?:a|an)\s+[a-zA-Z\-]+\s+(?:that|which)\b", clean_text, flags=re.IGNORECASE):
        snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
        violations.append({
            "type": "EM_DASH_SUMMARY_TAIL",
            "match": m.group(0).strip(),
            "snippet": f"...{snippet.strip()}...",
            "severity": "ERROR",
            "message": "LLM em-dash summary tail ('—a [noun] that...'). Replace with a comma, semicolon, or finite clause.",
        })

    # 2b. Em-dash parenthetical / splice overuse
    em_dash_matches = list(re.finditer(r"(?:—|---)", clean_text))
    max_em_dashes = 0 if is_abstract else max(1, len(sentences) // 30)
    if len(em_dash_matches) > max_em_dashes:
        for m in em_dash_matches[max_em_dashes:]:
            snippet = clean_text[max(0, m.start() - 30) : min(len(clean_text), m.end() + 30)]
            violations.append({
                "type": "EM_DASH_OVERUSE",
                "match": f"em-dash count ({len(em_dash_matches)} > max {max_em_dashes})",
                "snippet": f"...{snippet.strip()}...",
                "severity": "WARNING",
                "message": "Overuse of prose em-dashes ('—'). Prefer workaday academic connectors from @papers (', namely', ', that is,', ', for example,', '(e.g., ...)', parentheses, or finite clauses).",
            })

    # 2c. Pseudo-cleft 'What [verb]s is/was...' sentence openers
    for idx, s in enumerate(sentences, 1):
        m_cleft = re.match(r"^What\s+(?:[a-zA-Z\-]+\s+){1,7}(?:is|was|are|were|remained|remains)\b", s.strip())
        if m_cleft:
            snippet = s[:80] + ("..." if len(s) > 80 else "")
            violations.append({
                "type": "PSEUDO_CLEFT_OPENER",
                "match": f"Sentence {idx} starts with '{m_cleft.group(0)}'",
                "snippet": snippet,
                "severity": "WARNING",
                "message": "Rhetorical 'What [clause] is/was...' pseudo-cleft opener. State the grammatical subject directly.",
            })

    # 2d. Psycholinguistic Locality Hazards (Gibson DLT: stacked nominalizations & delayed-verb subjects)
    for idx, s in enumerate(sentences, 1):
        for stack in detect_nominalization_stacks(s):
            snippet = s[:95] + ("..." if len(s) > 95 else "")
            violations.append({
                "type": "STACKED_NOUN_MODIFIERS",
                "match": f"Sentence {idx} stacks {len(stack.split())} noun/nominalization modifiers ('{stack}')",
                "snippet": snippet,
                "severity": "WARNING",
                "message": "Heavy stacked nominalization/noun-modifier chain increases working-memory load. Unpack nominalizations into active finite clauses or prepositional links.",
            })
        delayed = detect_delayed_subject_verb(s)
        if delayed is not None:
            kind, n_words, matched_span = delayed
            snippet = matched_span[:95] + ("..." if len(matched_span) > 95 else "")
            violations.append({
                "type": "DELAYED_VERB_SUBJECT_SPAN",
                "match": f"Sentence {idx} {kind} spans {n_words} words before finite verb",
                "snippet": snippet,
                "severity": "WARNING",
                "message": "Long pre-verbal subject or center-embedded relative clause delays the main finite verb (>18-20 words). Move the embedded qualifier after the verb or into a leading clause.",
            })

    # 3. Formulaic Openers
    if sentences:
        first_sent = sentences[0]
        for pat in OPENING_CLICHES:
            if re.search(pat, first_sent, flags=re.IGNORECASE):
                violations.append({
                    "type": "FORMULAIC_OPENER",
                    "match": first_sent[:60],
                    "snippet": first_sent,
                    "severity": "WARNING",
                    "message": "Formulaic textbook opening. Open immediately with the operational bottleneck or empirical finding.",
                })

    # 4. Formulaic Closers
    if sentences:
        last_sent = sentences[-1]
        for pat in CLOSING_CLICHES:
            m = re.search(pat, last_sent, flags=re.IGNORECASE)
            if m:
                violations.append({
                    "type": "FORMULAIC_CLOSER",
                    "match": m.group(0),
                    "snippet": last_sent,
                    "severity": "ERROR",
                    "message": "Synthetic aspirational closing. Conclude with concrete benchmarks, guidelines, or software coordinates.",
                })

    # 5. Sentence Length, Burstiness, and Paragraph Pacing Metrics
    word_counts = [len(s.split()) for s in sentences] if sentences else [0]
    mean_len = float(np.mean(word_counts)) if word_counts else 0.0
    std_len = float(np.std(word_counts)) if len(word_counts) > 1 else 0.0
    n_short = sum(1 for w in word_counts if w <= 18)
    prop_short = (n_short / len(word_counts)) if word_counts else 0.0

    # Compute substantive body paragraph word counts (paragraphs with >= 3 sentences)
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", clean_text) if p.strip()]
    body_para_words = []
    for p in raw_paras:
        p_sents = split_sentences(p)
        p_wc = len(p.split())
        if len(p_sents) >= 3 and p_wc >= 50:
            body_para_words.append(p_wc)
    mean_para_words = float(np.mean(body_para_words)) if body_para_words else 0.0

    max_allowed = 42 if is_abstract else 55
    for idx, (s, w) in enumerate(zip(sentences, word_counts), 1):
        if w > max_allowed:
            violations.append({
                "type": "SENTENCE_TOO_LONG",
                "match": f"Sentence {idx} ({w} words > max {max_allowed})",
                "snippet": s[:100] + "...",
                "severity": "WARNING" if w <= max_allowed + 5 else "ERROR",
                "message": f"Sentence exceeds maximum length ceiling ({max_allowed} words). Split into independent clauses.",
            })

    # Staccato / choppy micro-sentence check
    consec_short = 0
    for idx, (s, w) in enumerate(zip(sentences, word_counts), 1):
        if w <= 15:
            consec_short += 1
            if consec_short >= 3:
                violations.append({
                    "type": "CHOPPY_STACCATO_CADENCE",
                    "match": f"3+ consecutive short sentences ending at Sentence {idx} ({w} words)",
                    "snippet": s[:80] + ("..." if len(s) > 80 else ""),
                    "severity": "WARNING",
                    "message": "Avoid strings of 3+ short clipped sentences in a row. Connect related thoughts with subordinate clauses (', whereas...', ', although...', ', because...').",
                })
        else:
            consec_short = 0

    # Burstiness and paragraph fullness checks
    if len(sentences) >= 4:
        if std_len < 6.5:
            violations.append({
                "type": "LOW_BURSTINESS_FLAT_CADENCE",
                "match": f"Standard deviation of sentence lengths is {std_len:.1f} words (< 6.5 threshold)",
                "snippet": f"Sentence word counts: {word_counts}",
                "severity": "WARNING",
                "message": "Sentence-length variance too flat. Combine concise declarative statements (12-18 words) with flowing compound-complex sentences (25-45 words).",
            })
        if prop_short < 0.10:
            violations.append({
                "type": "INSUFFICIENT_CONCISE_SENTENCES",
                "match": f"Only {prop_short * 100:.1f}% sentences are <= 18 words (< 10% threshold)",
                "snippet": f"Short sentence count: {n_short} of {len(sentences)}",
                "severity": "WARNING",
                "message": "Include occasional concise declarative sentences (10-18 words; target 10-22% of sentences) to pace longer compound-complex sentences.",
            })
        if not is_abstract and len(body_para_words) >= 3 and mean_para_words < 145.0:
            violations.append({
                "type": "CHOPPY_SHORT_PARAGRAPHS",
                "match": f"Mean body paragraph length is {mean_para_words:.0f} words (< 145-word threshold across {len(body_para_words)} paragraphs)",
                "snippet": f"Paragraph word counts: {body_para_words}",
                "severity": "WARNING",
                "message": "Paragraphs are too short and fragmented. Build fuller, cohesive 180-280-word paragraphs (6-10 flowing sentences) as in the @papers corpus.",
            })

    return {
        "n_sentences": len(sentences),
        "word_counts": word_counts,
        "mean_length": mean_len,
        "std_length": std_len,
        "prop_short": prop_short,
        "body_para_words": body_para_words,
        "mean_para_words": mean_para_words,
        "violations": violations,
    }


def main():
    parser = argparse.ArgumentParser(description="Style Linter for Scientific Manuscripts (Anti-LLM Directive)")
    parser.add_argument("input_file", help="Path to LaTeX or text file (or '-' for stdin)")
    parser.add_argument("--abstract-only", action="store_true", help="Lint only the abstract section")
    args = parser.parse_args()

    if args.input_file == "-":
        raw_text = sys.stdin.read()
        file_label = "<stdin>"
    else:
        if not os.path.exists(args.input_file):
            print(f"Error: File not found: {args.input_file}", file=sys.stderr)
            sys.exit(2)
        with open(args.input_file, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
        file_label = os.path.basename(args.input_file)

    is_abstract = args.abstract_only
    if args.abstract_only:
        target_text = extract_abstract(raw_text)
    else:
        target_text = raw_text

    result = lint_text(target_text, is_abstract=is_abstract)

    print("=" * 80)
    print(f"STYLE AUDIT REPORT: {file_label}")
    if is_abstract:
        print("Mode: Abstract Evaluation (Max sentence: 42 words)")
    else:
        print("Mode: Full Document Evaluation (Max sentence: 55 words)")
    print("=" * 80)
    print(f"Total Sentences: {result['n_sentences']}")
    print(f"Mean Sentence Length: {result['mean_length']:.1f} words")
    print(f"Sentence Length Std Dev (Burstiness): {result['std_length']:.1f} words")
    print(f"Concise Declarative Sentences (<= 18 words): {result['prop_short'] * 100:.1f}% (target 10-22%)")
    if result["body_para_words"]:
        print(f"Body Paragraphs: {len(result['body_para_words'])} (mean {result['mean_para_words']:.0f} words; counts: {result['body_para_words']})")
    print(f"Sentence Distribution: {result['word_counts']}")
    print("-" * 80)

    violations = result["violations"]
    errors = [v for v in violations if v["severity"] == "ERROR"]
    warnings = [v for v in violations if v["severity"] == "WARNING"]

    print(f"Total Violations: {len(violations)} ({len(errors)} errors, {len(warnings)} warnings)")
    print("-" * 80)

    for i, v in enumerate(violations, 1):
        tag = f"[{v['severity']}]"
        print(f"{i}. {tag} {v['type']}: {v['match']}")
        print(f"   Context: {v['snippet']}")
        if "message" in v:
            print(f"   Guidance: {v['message']}")

    print("=" * 80)
    if errors:
        print("[FAIL] Audit rejected due to critical style / LLM artifact violations.")
        sys.exit(1)
    elif warnings:
        print("[PASS WITH WARNINGS] No critical errors, but cadence or length warnings were identified.")
        sys.exit(0)
    else:
        print("[CLEAN] All style rules and burstiness metrics satisfied.")
        sys.exit(0)


if __name__ == "__main__":
    main()
