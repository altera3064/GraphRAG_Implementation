from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import pandas as pd
from litellm import completion as llm_completion


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT / "workspace"
DEFAULT_INDEX_ROOT = WORKSPACE_ROOT
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "evaluation" / "experiment_1_2"
DEFAULT_TEXT_UNITS_PATH = WORKSPACE_ROOT / "output" / "text_units.parquet"
DEFAULT_COMMUNITY_REPORTS_PATH = WORKSPACE_ROOT / "output" / "community_reports.parquet"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "preprocessed_qfs" / "labels" / "train.jsonl"
DEFAULT_DOCS_PATH = PROJECT_ROOT / "preprocessed_qfs" / "docs" / "train.jsonl"
GRAPHRAG_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "graphrag.exe"

DEFAULT_API_BASE = os.environ.get("GRAPH_RAG_API_BASE", "http://127.0.0.1:8080/v1")
DEFAULT_API_KEY = os.environ.get("GRAPH_RAG_API_KEY", os.environ.get("OPENROUTER_API_KEY", "proxy-placeholder"))
DEFAULT_MODEL = os.environ.get("GRAPH_RAG_MODEL", "google/gemma-4-26b-a4b-it")
DEFAULT_JUDGE_MODEL = os.environ.get("GRAPH_RAG_JUDGE_MODEL", DEFAULT_MODEL)


DEFAULT_USERS: list[dict[str, str]] = [
    {
        "name": "Sports Journalist",
        "description": "Wants the big-picture storylines that help explain the games to a general audience.",
    },
    {
        "name": "Coach Scout",
        "description": "Wants tactical patterns, lineup usage, and rotation tendencies that help prepare game plans.",
    },
    {
        "name": "Data Analyst",
        "description": "Wants recurring performance patterns, player impact, and statistical trends across the corpus.",
    },
    {
        "name": "Broadcast Producer",
        "description": "Wants memorable moments, turning points, and narrative hooks for a concise recap.",
    },
    {
        "name": "Team Editor",
        "description": "Wants a balanced, high-level digest of the most important themes and takeaways.",
    },
]


DEFAULT_TASKS_BY_USER: dict[str, list[str]] = {
    "Sports Journalist": [
        "Identify the main storylines that connect the games in this corpus.",
        "Explain which teams and players most often shape the key narratives.",
        "Summarize the most repeated turning points or decisive stretches.",
        "Describe how scoring runs and momentum swings are reflected across the corpus.",
        "Explain what a reader should remember if they only want the broadest takeaways.",
    ],
    "Coach Scout": [
        "Analyze the most common substitution and rotation patterns.",
        "Describe how lineup changes affect scoring or momentum.",
        "Identify recurring tactical interactions between players and teams.",
        "Summarize how benches, starters, and closing units appear to be used.",
        "Explain which game situations seem to trigger the most strategic adjustments.",
    ],
    "Data Analyst": [
        "Compare which players and teams appear most central to game outcomes.",
        "Describe recurring performance patterns such as assists, rebounds, and scoring bursts.",
        "Identify repeated linkages between players in the play-by-play structure.",
        "Explain which entities most often sit at the center of the graph.",
        "Summarize the strongest cross-game regularities visible in the corpus.",
    ],
    "Broadcast Producer": [
        "Find the moments that would work best as highlight-package anchors.",
        "Summarize the dramatic swings and clutch sequences in a story-friendly way.",
        "Identify the most memorable player-to-player or team-to-team connections.",
        "Describe which parts of the games seem most emotionally or narratively important.",
        "Explain the key beats a commentator would likely emphasize in a recap.",
    ],
    "Team Editor": [
        "Give a concise but complete summary of the dataset's highest-level themes.",
        "Explain the main entities, relations, and communities in plain language.",
        "Describe what patterns appear across the graph hierarchy from broad to specific.",
        "Summarize the corpus in a way that preserves the most important context.",
        "Explain the dataset so that a reader can understand it without reading all of it.",
    ],
}


CRITERIA: dict[str, str] = {
    "comprehensiveness": (
        "How much detail does the answer provide to cover all the aspects and details of the question? "
        "A comprehensive answer should be thorough and complete, without being redundant or irrelevant."
    ),
    "diversity": (
        "How varied and rich is the answer in providing different perspectives and insights on the question? "
        "A diverse answer should be multi-faceted and multi-dimensional."
    ),
    "directness": (
        "How specifically and clearly does the answer address the question? "
        "A direct answer should provide a clear and concise answer to the question."
    ),
    "empowerment": (
        "How well does the answer help the reader understand and make informed judgements about the topic "
        "without being misled or making fallacious assumptions."
    ),
}


@dataclass(slots=True)
class QuestionExample:
    question_id: str
    user: str
    task: str
    question: str


@dataclass(slots=True)
class AnswerExample:
    question_id: str
    question: str
    condition: str
    answer: str
    source_meta: dict[str, Any]


@dataclass(slots=True)
class JudgeExample:
    question_id: str
    condition_a: str
    condition_b: str
    criterion: str
    winner: int
    reasoning: str


@dataclass(slots=True)
class ClaimExample:
    question_id: str
    condition: str
    claims: list[str]
    cluster_counts: dict[str, int]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing parquet file: {path}")
    return pd.read_parquet(path)


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l_f1(a: str, b: str) -> float:
    tokens_a = tokenize(a)
    tokens_b = tokenize(b)
    if not tokens_a or not tokens_b:
        return 0.0
    lcs = lcs_length(tokens_a, tokens_b)
    precision = lcs / len(tokens_a)
    recall = lcs / len(tokens_b)
    if precision == 0.0 or recall == 0.0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def complete_linkage_cluster_count(claims: list[str], threshold: float) -> tuple[int, list[list[str]]]:
    if not claims:
        return 0, []
    clusters: list[list[str]] = [[claim] for claim in claims]

    def cluster_distance(left: list[str], right: list[str]) -> float:
        return max(1.0 - rouge_l_f1(a, b) for a in left for b in right)

    while True:
        best: tuple[int, int, float] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = cluster_distance(clusters[i], clusters[j])
                if dist <= threshold and (best is None or dist < best[2]):
                    best = (i, j, dist)
        if best is None:
            break
        i, j, _ = best
        merged = clusters[i] + clusters[j]
        clusters = [cluster for idx, cluster in enumerate(clusters) if idx not in {i, j}]
        clusters.append(merged)
    return len(clusters), clusters


def safe_parse_json(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("Empty LLM response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj != -1 and last_obj > first_obj:
        candidate = text[first_obj : last_obj + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    first_arr = text.find("[")
    last_arr = text.rfind("]")
    if first_arr != -1 and last_arr != -1 and last_arr > first_arr:
        candidate = text[first_arr : last_arr + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from response: {text[:500]}")


def llm_call(
    *,
    model: str,
    messages: list[dict[str, str]],
    api_base: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: int = 300,
) -> str:
    response = llm_completion(
        model=model,
        messages=messages,
        api_base=api_base,
        api_key=api_key,
        custom_llm_provider="openai",
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return (response.choices[0].message.content or "").strip()


def llm_json_call(
    *,
    model: str,
    messages: list[dict[str, str]],
    api_base: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: int = 300,
    retries: int = 2,
) -> Any:
    last_error: Exception | None = None
    for _ in range(retries + 1):
        try:
            raw = llm_call(
                model=model,
                messages=messages,
                api_base=api_base,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            return safe_parse_json(raw)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(1.5)
    assert last_error is not None
    raise last_error


def build_corpus_profile(text_units: pd.DataFrame, community_reports: pd.DataFrame) -> str:
    top_entities = text_units["entity_ids"].explode().dropna().shape[0]
    top_reports = ", ".join(
        community_reports.sort_values(["level", "rank"], ascending=[True, False])
        .head(6)["title"]
        .astype(str)
        .tolist()
    )
    level_counts = community_reports["level"].value_counts().sort_index().to_dict()
    return (
        "Dataset profile:\n"
        f"- Text units: {len(text_units)}\n"
        f"- Community reports: {len(community_reports)}\n"
        f"- Community levels: {level_counts}\n"
        f"- Entity mentions across text units: {top_entities}\n"
        f"- Representative community titles: {top_reports}\n"
        "- Corpus type: NBA play-by-play game documents with metadata headers and chronological event streams.\n"
        "- The questions should target broad, corpus-level patterns rather than single-event lookup."
    )


def generate_questions(
    *,
    model: str,
    api_base: str,
    api_key: str,
    corpus_profile: str,
    questions_per_pair: int,
    max_pairs: int | None,
) -> list[QuestionExample]:
    generated: list[QuestionExample] = []
    seen_questions: set[str] = set()
    pair_counter = 0

    for user in DEFAULT_USERS:
        tasks = DEFAULT_TASKS_BY_USER[user["name"]]
        for task in tasks:
            if max_pairs is not None and pair_counter >= max_pairs:
                break
            pair_counter += 1
            prompt = f"""
You are generating benchmark questions for a GraphRAG evaluation that follows the same style as the paper's global sensemaking setup.

Role:
{user["name"]}

Role description:
{user["description"]}

Task:
{task}

Corpus profile:
{corpus_profile}

Instructions:
- Generate exactly {questions_per_pair} high-level questions.
- The questions must require understanding the corpus as a whole.
- The questions must not ask for one-off facts that can be answered by a single line or a single play.
- The questions should be answerable from the corpus without inventing external facts.
- Prefer themes such as momentum, rotation patterns, repeated player relationships, team-level narratives, and important game shifts.
- Return JSON with the shape: {{"questions": ["q1", "q2", ...]}}.
"""
            payload = llm_json_call(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                api_base=api_base,
                api_key=api_key,
                temperature=0.2,
                max_tokens=1200,
                timeout=300,
            )
            questions = payload.get("questions") if isinstance(payload, dict) else payload
            if not isinstance(questions, list):
                raise ValueError(f"Question generation returned invalid payload: {payload}")
            for q in questions[:questions_per_pair]:
                q = str(q).strip()
                if not q:
                    continue
                q_norm = normalize_text(q)
                if q_norm in seen_questions:
                    continue
                seen_questions.add(q_norm)
                generated.append(
                    QuestionExample(
                        question_id=f"q{len(generated):03d}",
                        user=user["name"],
                        task=task,
                        question=q,
                    )
                )
        if max_pairs is not None and pair_counter >= max_pairs:
            break
    return generated


def run_graphrag_query(
    *,
    question: str,
    method: str,
    root: Path,
    community_level: int | None = None,
    response_type: str = "Multiple Paragraphs",
) -> str:
    if not GRAPHRAG_EXE.exists():
        raise FileNotFoundError(f"Cannot find GraphRAG executable at {GRAPHRAG_EXE}")
    cmd = [str(GRAPHRAG_EXE), "query", question, "--root", str(root), "--method", method, "--response-type", response_type]
    if community_level is not None:
        cmd.extend(["--community-level", str(community_level)])
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            "GraphRAG query failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}"
        )
    answer = proc.stdout.strip()
    if not answer:
        raise RuntimeError(f"GraphRAG returned an empty answer for query: {question}")
    return answer


def pack_text_units(text_units: pd.DataFrame, max_tokens: int = 6000) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current: list[str] = []
    current_ids: list[str] = []
    current_tokens = 0

    for _, row in text_units.iterrows():
        text = str(row["text"]).strip()
        text_id = str(row["human_readable_id"])
        row_tokens = row.get("n_tokens", 0)
        try:
            row_tokens_int = int(row_tokens)
        except Exception:  # noqa: BLE001
            row_tokens_int = max(1, len(tokenize(text)) // 4)
        if not text:
            continue
        if current and current_tokens + row_tokens_int > max_tokens:
            chunks.append({"text": "\n\n".join(current), "text_unit_ids": current_ids[:]})
            current = []
            current_ids = []
            current_tokens = 0
        current.append(text)
        current_ids.append(text_id)
        current_tokens += row_tokens_int

    if current:
        chunks.append({"text": "\n\n".join(current), "text_unit_ids": current_ids[:]})
    return chunks


def run_text_summarization_baseline(
    *,
    question: str,
    text_units: pd.DataFrame,
    model: str,
    api_base: str,
    api_key: str,
    map_chunk_tokens: int = 6000,
    map_max_points: int = 5,
    reduce_max_words: int = 900,
) -> str:
    chunks = pack_text_units(text_units, max_tokens=map_chunk_tokens)
    if not chunks:
        return "I am sorry but I am unable to answer this question given the provided data."

    map_prompt_template = """\
You are a helpful assistant responding to questions about data in the provided source text chunks.

Goal:
Generate a JSON object with a list of key points that answers the user's question using only the source text chunk below.

Requirements:
- Each point must have a description and an importance score from 0 to 100.
- If the source text does not contain enough information, return a point that says you do not know and give it score 0.
- Do not make anything up.
- Keep the list to at most {max_points} points.
- The response must be valid JSON in the form:
  {{"points": [{{"description": "...", "score": 0}}]}}

Question:
{question}

Source text chunk:
{chunk}
"""

    reduce_prompt_template = """\
You are a helpful assistant synthesizing an answer from ranked analyst notes.

Goal:
Write a clear, direct, and complete answer to the question using only the notes below.

Requirements:
- Remove irrelevant material.
- Merge overlapping notes.
- Preserve important details.
- If the notes are insufficient, say you cannot answer from the provided data.
- Keep the answer within {max_words} words.
- Write in markdown.

Question:
{question}

Analyst notes:
{notes}
"""

    map_results: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        raw = llm_json_call(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": map_prompt_template.format(
                        question=question,
                        chunk=chunk["text"],
                        max_points=map_max_points,
                    ),
                }
            ],
            api_base=api_base,
            api_key=api_key,
            temperature=0.0,
            max_tokens=900,
            timeout=300,
        )
        points = raw.get("points") if isinstance(raw, dict) else []
        if not isinstance(points, list):
            points = []
        normalized_points: list[dict[str, Any]] = []
        for point in points[:map_max_points]:
            if not isinstance(point, dict):
                continue
            description = str(point.get("description", "")).strip()
            score = point.get("score", 0)
            try:
                score_value = int(score)
            except Exception:  # noqa: BLE001
                score_value = 0
            if description:
                normalized_points.append({"description": description, "score": score_value})
        map_results.append({"chunk_index": idx, "points": normalized_points, "text_unit_ids": chunk["text_unit_ids"]})

    flattened = sorted(
        (point for chunk in map_results for point in chunk["points"]),
        key=lambda item: item["score"],
        reverse=True,
    )
    if not flattened:
        return "I am sorry but I am unable to answer this question given the provided data."

    notes = "\n".join(f"- {point['description']} (importance {point['score']})" for point in flattened[:25])
    final = llm_call(
        model=model,
        messages=[
            {
                "role": "user",
                "content": reduce_prompt_template.format(question=question, notes=notes, max_words=reduce_max_words),
            }
        ],
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        max_tokens=reduce_max_words + 250,
        timeout=300,
    )
    return final.strip() or "I am sorry but I am unable to answer this question given the provided data."


def run_judge(
    *,
    question: str,
    answer_a: str,
    answer_b: str,
    criterion: str,
    model: str,
    api_base: str,
    api_key: str,
) -> JudgeExample:
    prompt = f"""
---Role---
You are a helpful assistant responsible for grading two answers to a question that are provided by two different people.

---Goal---
Given a question and two answers (Answer 1 and Answer 2), assess which answer is better according to the following measure:
{CRITERIA[criterion]}

Your assessment should include two parts:
- Winner: either 1 (if Answer 1 is better) and 2 (if Answer 2 is better) or 0 if they are fundamentally similar and the differences are immaterial.
- Reasoning: a short explanation of why you chose the winner with respect to the measure described above.

Format your response as a JSON object with the following structure:
{{
  "winner": <1, 2, or 0>,
  "reasoning": "Answer 1 is better because <your reasoning>."
}}

---Question---
{question}

---Answer 1---
{answer_a}

---Answer 2---
{answer_b}

Assess which answer is better according to the following measure:
{CRITERIA[criterion]}
Output:
"""
    raw = llm_json_call(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        max_tokens=450,
        timeout=300,
        retries=1,
    )
    winner = raw.get("winner", 0) if isinstance(raw, dict) else 0
    reasoning = str(raw.get("reasoning", "")).strip() if isinstance(raw, dict) else ""
    try:
        winner_value = int(winner)
    except Exception:  # noqa: BLE001
        winner_value = 0
    if winner_value not in {0, 1, 2}:
        winner_value = 0
    return JudgeExample(
        question_id="",
        condition_a="",
        condition_b="",
        criterion=criterion,
        winner=winner_value,
        reasoning=reasoning,
    )


def extract_claims(
    *,
    answer: str,
    model: str,
    api_base: str,
    api_key: str,
) -> list[str]:
    prompt = f"""
Extract all factual claims from the answer below.

Requirements:
- Return JSON with the shape {{"claims": ["claim 1", "claim 2", ...]}}.
- Each claim should be a short, self-contained, verifiable statement.
- Split compound sentences into simple atomic claims.
- Remove duplicates.
- Do not add commentary.

Answer:
{answer}
"""
    raw = llm_json_call(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        max_tokens=900,
        timeout=300,
        retries=1,
    )
    claims = raw.get("claims") if isinstance(raw, dict) else raw
    if not isinstance(claims, list):
        return []
    deduped: list[str] = []
    seen: set[str] = set()
    for claim in claims:
        claim_text = str(claim).strip()
        if not claim_text:
            continue
        claim_norm = normalize_text(claim_text)
        if claim_norm in seen:
            continue
        seen.add(claim_norm)
        deduped.append(claim_text)
    return deduped


def majority_vote(values: list[int]) -> int:
    counts = Counter(values)
    if not counts:
        return 0
    winner, count = counts.most_common(1)[0]
    if list(counts.values()).count(count) > 1:
        return 0
    return winner


def aggregate_judge_decisions(decisions: list[int]) -> int:
    if not decisions:
        return 0
    return majority_vote(decisions)


def compare_claim_metric(left: list[str], right: list[str]) -> int:
    if len(left) > len(right):
        return 1
    if len(right) > len(left):
        return 2
    return 0


def condition_label(condition: str) -> str:
    return {
        "C0": "Root Communities",
        "C1": "Level 1 Communities",
        "C2": "Level 2 Communities",
        "C3": "Level 3 Communities",
        "TS": "Text Summarization",
        "SS": "Semantic Search",
    }[condition]


def build_metrics_table(rows: list[dict[str, Any]], title: str) -> str:
    if not rows:
        return f"### {title}\n\nNo rows.\n"
    headers = list(rows[0].keys())
    lines = [f"### {title}", "", "|" + "|".join(headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("|" + "|".join(str(row.get(header, "")) for header in headers) + "|")
    lines.append("")
    return "\n".join(lines)


def render_html_report(md_report: str, title: str) -> str:
    escaped = (
        md_report.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    body {{
      font-family: "Segoe UI", Arial, sans-serif;
      line-height: 1.55;
      margin: 0;
      background: #f7f7f4;
      color: #1f2937;
    }}
    .wrap {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 32px 22px 64px;
    }}
    .card {{
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 8px 30px rgba(15, 23, 42, 0.06);
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      font-family: Consolas, "Courier New", monospace;
      font-size: 13px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <pre>{escaped}</pre>
    </div>
  </div>
</body>
</html>"""


def parse_condition_answers_by_question(answers: list[AnswerExample]) -> dict[str, dict[str, str]]:
    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    for item in answers:
        grouped[item.question_id][item.condition] = item.answer
    return grouped


def run_experiment(
    *,
    index_root: Path,
    text_units_path: Path,
    community_reports_path: Path,
    output_dir: Path,
    model: str,
    judge_model: str,
    api_base: str,
    api_key: str,
    generate_question_count_per_pair: int,
    max_pairs: int | None,
    judge_runs: int,
    run_global_levels: list[int],
    run_basic: bool,
    run_ts: bool,
    ts_max_text_units: int | None,
    cluster_thresholds: list[float],
) -> dict[str, Any]:
    ensure_dir(output_dir)
    ensure_dir(output_dir / "artifacts")

    text_units = load_parquet(text_units_path)
    community_reports = load_parquet(community_reports_path)
    corpus_profile = build_corpus_profile(text_units, community_reports)

    questions = generate_questions(
        model=model,
        api_base=api_base,
        api_key=api_key,
        corpus_profile=corpus_profile,
        questions_per_pair=generate_question_count_per_pair,
        max_pairs=max_pairs,
    )
    write_jsonl(output_dir / "questions.jsonl", [asdict(q) for q in questions])

    answers: list[AnswerExample] = []
    for q in questions:
        for level in run_global_levels:
            answer = run_graphrag_query(question=q.question, method="global", root=index_root, community_level=level)
            answers.append(
                AnswerExample(
                    question_id=q.question_id,
                    question=q.question,
                    condition=f"C{level}",
                    answer=answer,
                    source_meta={"community_level": level, "method": "global"},
                )
            )
        if run_ts:
            source_texts = text_units.head(ts_max_text_units) if ts_max_text_units else text_units
            answer = run_text_summarization_baseline(
                question=q.question,
                text_units=source_texts,
                model=model,
                api_base=api_base,
                api_key=api_key,
            )
            answers.append(
                AnswerExample(
                    question_id=q.question_id,
                    question=q.question,
                    condition="TS",
                    answer=answer,
                    source_meta={"method": "source-text map-reduce", "text_units_used": len(source_texts)},
                )
            )
        if run_basic:
            answer = run_graphrag_query(question=q.question, method="basic", root=index_root)
            answers.append(
                AnswerExample(
                    question_id=q.question_id,
                    question=q.question,
                    condition="SS",
                    answer=answer,
                    source_meta={"method": "basic"},
                )
            )

    write_jsonl(output_dir / "answers.jsonl", [asdict(a) for a in answers])

    grouped_answers = parse_condition_answers_by_question(answers)
    conditions = sorted({a.condition for a in answers}, key=lambda c: ["C0", "C1", "C2", "C3", "TS", "SS"].index(c))
    pairwise = list(itertools.combinations(conditions, 2))

    judge_records: list[JudgeExample] = []
    aggregate_scores: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    judge_alignment: list[dict[str, Any]] = []

    for q in questions:
        question_answers = grouped_answers[q.question_id]
        for left, right in pairwise:
            if left not in question_answers or right not in question_answers:
                continue
            for criterion in CRITERIA:
                replicate_winners: list[int] = []
                for _ in range(judge_runs):
                    decision = run_judge(
                        question=q.question,
                        answer_a=question_answers[left],
                        answer_b=question_answers[right],
                        criterion=criterion,
                        model=judge_model,
                        api_base=api_base,
                        api_key=api_key,
                    )
                    decision.question_id = q.question_id
                    decision.condition_a = left
                    decision.condition_b = right
                    judge_records.append(decision)
                    replicate_winners.append(decision.winner)

                aggregate_winner = aggregate_scores[(q.question_id, criterion)][f"{left}__{right}"]
                aggregate_winner.append(aggregate_judge_decisions(replicate_winners))

    # Collapse aggregated winners to one label per question/criterion/pair.
    pairwise_majority: dict[tuple[str, str, str], int] = {}
    for key, pair_map in aggregate_scores.items():
        question_id, criterion = key
        for pair_key, wins in pair_map.items():
            pairwise_majority[(question_id, criterion, pair_key)] = aggregate_judge_decisions(wins)

    # Experiment 2: claim extraction and clustering.
    claim_records: list[ClaimExample] = []
    for q in questions:
        question_answers = grouped_answers[q.question_id]
        for condition, answer in question_answers.items():
            claims = extract_claims(answer=answer, model=judge_model, api_base=api_base, api_key=api_key)
            cluster_counts = {}
            for threshold in cluster_thresholds:
                count, _clusters = complete_linkage_cluster_count(claims, threshold)
                cluster_counts[f"{threshold:g}"] = count
            claim_records.append(
                ClaimExample(
                    question_id=q.question_id,
                    condition=condition,
                    claims=claims,
                    cluster_counts=cluster_counts,
                )
            )

    write_jsonl(output_dir / "judgments.jsonl", [asdict(j) for j in judge_records])
    write_jsonl(output_dir / "claims.jsonl", [asdict(c) for c in claim_records])

    # Aggregate Experiment 1 and 2 metrics.
    exp1_rows: list[dict[str, Any]] = []
    for condition in conditions:
        exp1_rows.append({"condition": condition, "label": condition_label(condition)})

    metrics_summary: dict[str, Any] = {
        "questions_count": len(questions),
        "conditions": conditions,
        "judge_runs": judge_runs,
        "pairwise": {},
        "claim_based": {},
        "question_generation": {
            "users": [u["name"] for u in DEFAULT_USERS],
            "tasks_per_user": {user: len(tasks) for user, tasks in DEFAULT_TASKS_BY_USER.items()},
        },
    }

    pairwise_scores: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for q in questions:
        question_claims = {c.condition: c for c in claim_records if c.question_id == q.question_id}
        for left, right in pairwise:
            if left not in grouped_answers[q.question_id] or right not in grouped_answers[q.question_id]:
                continue
            for criterion in CRITERIA:
                votes = [
                    pairwise_majority.get((q.question_id, criterion, f"{left}__{right}"), 0),
                ]
                winner = aggregate_judge_decisions(votes)
                if winner == 1:
                    pairwise_scores[criterion][left].append(100)
                    pairwise_scores[criterion][right].append(0)
                elif winner == 2:
                    pairwise_scores[criterion][left].append(0)
                    pairwise_scores[criterion][right].append(100)
                else:
                    pairwise_scores[criterion][left].append(50)
                    pairwise_scores[criterion][right].append(50)

    for criterion, per_condition in pairwise_scores.items():
        metrics_summary["pairwise"][criterion] = {
            condition: round(mean(scores), 2) if scores else 0.0
            for condition, scores in sorted(per_condition.items(), key=lambda item: conditions.index(item[0]))
        }

    claim_metrics: dict[str, dict[str, list[int]]] = {
        "comprehensiveness": defaultdict(list),
        "diversity": defaultdict(list),
    }
    for claim_record in claim_records:
        claim_metrics["comprehensiveness"][claim_record.condition].append(len(claim_record.claims))
        # diversity uses threshold 0.5 as the primary summary point; the report also lists the range.
        claim_metrics["diversity"][claim_record.condition].append(claim_record.cluster_counts.get("0.5", 0))

    metrics_summary["claim_based"] = {
        metric: {
            condition: round(mean(values), 2) if values else 0.0
            for condition, values in sorted(per_condition.items(), key=lambda item: conditions.index(item[0]))
        }
        for metric, per_condition in claim_metrics.items()
    }

    alignment_rows: list[dict[str, Any]] = []
    for q in questions:
        for left, right in pairwise:
            if left not in grouped_answers[q.question_id] or right not in grouped_answers[q.question_id]:
                continue
            question_claim_lookup = {c.condition: c for c in claim_records if c.question_id == q.question_id}
            for criterion in ("comprehensiveness", "diversity"):
                llm_winner = pairwise_majority.get((q.question_id, criterion, f"{left}__{right}"), 0)
                if criterion == "comprehensiveness":
                    left_metric = len(question_claim_lookup[left].claims)
                    right_metric = len(question_claim_lookup[right].claims)
                else:
                    left_metric = question_claim_lookup[left].cluster_counts.get("0.5", 0)
                    right_metric = question_claim_lookup[right].cluster_counts.get("0.5", 0)
                if left_metric > right_metric:
                    claim_winner = 1
                elif right_metric > left_metric:
                    claim_winner = 2
                else:
                    claim_winner = 0
                alignment_rows.append(
                    {
                        "question_id": q.question_id,
                        "pair": f"{left} vs {right}",
                        "criterion": criterion,
                        "llm_winner": llm_winner,
                        "claim_winner": claim_winner,
                        "match": int(llm_winner == claim_winner),
                    }
                )
    metrics_summary["alignment"] = alignment_rows

    # Report generation.
    report_md = render_markdown_report(
        questions=questions,
        answers=answers,
        claim_records=claim_records,
        metrics_summary=metrics_summary,
        text_units=text_units,
        community_reports=community_reports,
        label_path=DEFAULT_LABELS_PATH,
    )
    report_html = render_html_report(report_md, "GraphRAG Experiment 1 & 2 Report")
    write_text(output_dir / "experiment_1_2_report.md", report_md)
    write_text(output_dir / "experiment_1_2_report.html", report_html)
    write_text(output_dir / "metrics_summary.json", json.dumps(metrics_summary, ensure_ascii=False, indent=2))

    return metrics_summary


def render_markdown_report(
    *,
    questions: list[QuestionExample],
    answers: list[AnswerExample],
    claim_records: list[ClaimExample],
    metrics_summary: dict[str, Any],
    text_units: pd.DataFrame,
    community_reports: pd.DataFrame,
    label_path: Path,
) -> str:
    conditions = metrics_summary["conditions"]
    lines: list[str] = []
    lines.append("# GraphRAG Experiment 1 & 2 Report")
    lines.append("")
    lines.append("## Overview")
    lines.append(
        "This report reproduces the paper-style evaluation flow for the NBA GraphRAG project: "
        "question generation, answer generation across C0-C3/TS/SS, LLM-as-a-judge pairwise comparison, "
        "and claim-based evaluation."
    )
    lines.append("")
    lines.append("## How to run")
    lines.append("```powershell")
    lines.append(
        "cd \"C:\\Users\\Doohee Cho\\Desktop\\github\\graphrag\"; "
        ".\\.venv\\Scripts\\python.exe .\\scripts\\run_experiment_1_2_paper_style.py"
    )
    lines.append("```")
    lines.append("")
    lines.append("### Data split")
    lines.append(f"- Indexed corpus: `{DEFAULT_TEXT_UNITS_PATH}`")
    lines.append(f"- Held-out reference labels (kept outside the graph): `{label_path}`")
    lines.append(f"- Questions generated: `{len(questions)}`")
    lines.append(f"- Conditions evaluated: `{', '.join(conditions)}`")
    lines.append("")

    lines.append("## Question generation")
    lines.append(
        "The benchmark questions are generated in the same spirit as the paper: each persona/task pair produces broad "
        "sensemaking questions that target corpus-level understanding rather than single-fact lookup."
    )
    lines.append("")
    sample_questions = [
        {"id": q.question_id, "user": q.user, "task": q.task, "question": q.question}
        for q in questions[:10]
    ]
    lines.append(build_metrics_table(sample_questions, "Sample generated questions"))

    lines.append("## Experiment 1 - LLM-as-a-judge")
    lines.append(
        "For each question, the answers from the six conditions are compared pairwise under the four paper criteria: "
        "comprehensiveness, diversity, directness, and empowerment. The judge returns winner/tie labels; repeated "
        "judgments are aggregated by majority vote."
    )
    lines.append("")
    lines.append("### Average pairwise scores")
    pairwise_rows = []
    for criterion, scores in metrics_summary["pairwise"].items():
        for condition, value in scores.items():
            pairwise_rows.append({"criterion": criterion, "condition": condition, "avg_score": value})
    lines.append(build_metrics_table(pairwise_rows, "Pairwise score summary"))
    lines.append("")

    lines.append("## Experiment 2 - Claim-based evaluation")
    lines.append(
        "Each answer is decomposed into atomic factual claims. Comprehensiveness is measured as the claim count, "
        "and diversity is estimated by the number of complete-linkage clusters at ROUGE-L distance threshold 0.5."
    )
    lines.append("")
    lines.append(build_metrics_table(
        [
            {"metric": metric, **scores}
            for metric, scores in metrics_summary["claim_based"].items()
        ],
        "Claim-based metrics"
    ))
    lines.append("")

    lines.append("### Judge / claim alignment")
    alignment_rows = metrics_summary["alignment"]
    if alignment_rows:
        match_rate = round(sum(row["match"] for row in alignment_rows) / len(alignment_rows) * 100.0, 2)
    else:
        match_rate = 0.0
    lines.append(f"- Alignment rate across comprehensiveness/diversity pairwise comparisons: **{match_rate}%**")
    lines.append("")
    lines.append("## Corpus snapshot")
    lines.append(f"- Text units: {len(text_units)}")
    lines.append(f"- Communities: {len(community_reports)}")
    lines.append(f"- Community levels: {community_reports['level'].value_counts().sort_index().to_dict()}")
    lines.append("")
    lines.append("## Held-out labels")
    lines.append(
        "The label file is retained as a held-out reference so the graph index is not contaminated by the gold summary."
    )
    lines.append("")
    lines.append("## Notes")
    lines.append(
        "- The experiment pipeline follows the paper's structure but is adapted to the NBA corpus.\n"
        "- Experiment 1 uses the paper's four criteria and pairwise judge format.\n"
        "- Experiment 2 uses LLM-based claim extraction plus ROUGE-L clustering to estimate comprehensiveness and diversity.\n"
        "- The script is configured to work with the current local OpenRouter proxy-based setup."
    )
    lines.append("")
    lines.append("## Representative samples")
    if answers:
        sample = answers[0]
        lines.append(f"### Sample answer: {sample.condition} for `{sample.question_id}`")
        lines.append("")
        lines.append(f"**Question**: {sample.question}")
        lines.append("")
        lines.append(sample.answer)
        lines.append("")
    if claim_records:
        sample_claim = claim_records[0]
        lines.append(f"### Sample claims: {sample_claim.condition} for `{sample_claim.question_id}`")
        lines.append("")
        lines.append("- " + "\n- ".join(sample_claim.claims[:10]))
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper-style Experiment 1 and 2 for GraphRAG.")
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT, help="GraphRAG project root used by query CLI.")
    parser.add_argument("--text-units", type=Path, default=DEFAULT_TEXT_UNITS_PATH, help="Path to text_units.parquet.")
    parser.add_argument("--community-reports", type=Path, default=DEFAULT_COMMUNITY_REPORTS_PATH, help="Path to community_reports.parquet.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for evaluation outputs.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="LLM used for question generation and TS baseline.")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="LLM used for judge and claim extraction.")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key sent to the OpenAI-compatible endpoint.")
    parser.add_argument("--questions-per-pair", type=int, default=5, help="Number of questions generated for each user/task pair.")
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional cap on user/task pairs for a smaller smoke run.")
    parser.add_argument(
        "--judge-runs",
        type=int,
        default=3,
        help="Number of repeated LLM judge runs per pair. Majority vote with 3 runs requires 2 wins.",
    )
    parser.add_argument(
        "--community-levels",
        type=int,
        nargs="+",
        default=[0, 3],
        help="Community levels to query for GraphRAG global search.",
    )
    parser.add_argument("--no-ts", action="store_true", help="Disable the text-summarization baseline.")
    parser.add_argument("--no-ss", action="store_true", help="Disable the semantic-search baseline.")
    parser.add_argument("--ts-max-text-units", type=int, default=None, help="Optional cap on text units used by the TS baseline.")
    parser.add_argument(
        "--cluster-thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.6, 0.7],
        help="ROUGE-L distance thresholds used for claim clustering.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    if not args.text_units.exists():
        raise FileNotFoundError(f"Missing text units parquet: {args.text_units}")
    if not args.community_reports.exists():
        raise FileNotFoundError(f"Missing community reports parquet: {args.community_reports}")
    if not GRAPHRAG_EXE.exists():
        raise FileNotFoundError(f"Missing GraphRAG executable: {GRAPHRAG_EXE}")

    metrics = run_experiment(
        index_root=args.index_root,
        text_units_path=args.text_units,
        community_reports_path=args.community_reports,
        output_dir=args.output_dir,
        model=args.model,
        judge_model=args.judge_model,
        api_base=args.api_base,
        api_key=args.api_key,
        generate_question_count_per_pair=args.questions_per_pair,
        max_pairs=args.max_pairs,
        judge_runs=args.judge_runs,
        run_global_levels=args.community_levels,
        run_basic=not args.no_ss,
        run_ts=not args.no_ts,
        ts_max_text_units=args.ts_max_text_units,
        cluster_thresholds=args.cluster_thresholds,
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nWrote evaluation artifacts to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
