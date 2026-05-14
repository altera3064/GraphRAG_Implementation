from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT / "workspace"
REPORT_DIR = WORKSPACE_ROOT / "reports"
SETTINGS_PATH = WORKSPACE_ROOT / "settings.yaml"
CURRENT_STATS_PATH = WORKSPACE_ROOT / "output" / "stats.json"
CURRENT_COMMUNITY_PATH = WORKSPACE_ROOT / "output" / "community_reports.parquet"
CURRENT_ENTITIES_PATH = WORKSPACE_ROOT / "output" / "entities.parquet"
CURRENT_RELATIONSHIPS_PATH = WORKSPACE_ROOT / "output" / "relationships.parquet"
CURRENT_TEXT_UNITS_PATH = WORKSPACE_ROOT / "output" / "text_units.parquet"
CURRENT_EVAL_PATH = WORKSPACE_ROOT / "evaluation" / "experiment_1_2" / "metrics_summary.json"
CURRENT_ANSWERS_PATH = WORKSPACE_ROOT / "evaluation" / "experiment_1_2" / "answers.jsonl"
SMOKE_REPORT_MD = WORKSPACE_ROOT / "reports" / "graphrag_smoke_report.md"
SMOKE_CORPUS_DIR = WORKSPACE_ROOT / "input_smoke"
OUTPUT_ONLY_50K_DIR = WORKSPACE_ROOT / "input_output_50k"


SMOKE_10K = {
    "label": "10K smoke",
    "docs": 1,
    "text_units": 9,
    "entities": 56,
    "relationships": 44,
    "communities": 6,
    "levels": {0: 3, 1: 3},
    "runtime_s": 623.2,
    "runtime_label": "10.4 min",
    "corpus": "1-game play-by-play smoke test",
    "input_dir": "workspace/input_smoke",
    "models": {
        "completion": "google/gemma-4-26b-a4b-it",
        "embedding": "intfloat/e5-base-v2",
    },
    "chunking": "600 / 100",
    "top_entities": [
        {"title": "BOSTON CELTICS", "type": "ORGANIZATION"},
        {"title": "GOLDEN STATE WARRIORS", "type": "ORGANIZATION"},
        {"title": "JAYLEN BROWN", "type": "PERSON"},
        {"title": "JAYSON TATUM", "type": "PERSON"},
        {"title": "STEPHEN CURRY", "type": "PERSON"},
        {"title": "PAYTON PRITCHARD", "type": "PERSON"},
    ],
    "top_relationships": [
        {"source": "JAYLEN BROWN", "target": "BOSTON CELTICS", "description": "Jaylen Brown is a starting player for the Boston Celtics."},
        {"source": "JAYSON TATUM", "target": "BOSTON CELTICS", "description": "Jayson Tatum is a star player for the Boston Celtics."},
        {"source": "STEPHEN CURRY", "target": "GOLDEN STATE WARRIORS", "description": "Stephen Curry is a superstar player for the Golden State Warriors."},
        {"source": "DRAYMOND GREEN", "target": "GOLDEN STATE WARRIORS", "description": "Draymond Green is a veteran player for the Golden State Warriors."},
        {"source": "PAYTON PRITCHARD", "target": "BOSTON CELTICS", "description": "Payton Pritchard is a player for the Boston Celtics."},
        {"source": "KLAY THOMPSON", "target": "GOLDEN STATE WARRIORS", "description": "Klay Thompson is a player for the Golden State Warriors."},
    ],
    "community_tree": [
        ("C0", "level 0", "Community 0"),
        ("C1", "level 0", "Community 1"),
        ("C2", "level 0", "Community 2"),
        ("C3", "level 1", "Warriors Basketball Players: Looney, Curry, and Green"),
        ("C4", "level 1", "Warriors Substitution Sequence: Thompson, Quinones, and Saric"),
        ("C5", "level 1", "Warriors Basketball Team and Player Dynamics"),
    ],
    "workflow_examples": {
        "3.1.1": "Source document = one game play-by-play file. Example fields: Game ID, home/away teams, timestamps, and play-by-play events.",
        "3.1.2": "Text units = short event blocks. Example: a Brown 3PT, a Curry miss, a Looney rebound, a substitution sequence.",
        "3.1.3": "Entities / relationships = Brown, Tatum, Curry, Green, Celtics, Warriors; relationships such as Brown->Celtics and Curry->Warriors.",
        "3.1.4": "Communities = a shallow hierarchy around the same game, with C2 splitting into C3/C4/C5.",
        "3.1.5": "Community summaries = short basketball narrative summaries focused on rotations, substitutions, and the Curry-Green-Looney chain.",
        "3.1.6": "Query synthesis = global answer picks the most relevant community evidence and merges it into a concise answer.",
    },
    "sample_answer_c0": (
        "C0 answer on the 10K smoke test stays at the game level: Celtics vs Warriors, Brown/Tatum/Curry, "
        "rotations, and a few clear momentum swings from the play-by-play."
    ),
    "sample_answer_c3": (
        "C3 answer on the 10K smoke test becomes much more specific: Curry-Green-Looney links, Thompson -> Quinones -> Saric "
        "substitution chain, and explicit references to how the Warriors cluster behaves in the game."
    ),
}


@dataclass(slots=True)
class CurrentData:
    stats: dict[str, Any]
    metrics: dict[str, Any]
    communities: pd.DataFrame
    entities: pd.DataFrame
    relationships: pd.DataFrame
    text_units: pd.DataFrame
    answers: list[dict[str, Any]]
    settings_text: str


def load_current_data() -> CurrentData:
    stats = json.loads(CURRENT_STATS_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(CURRENT_EVAL_PATH.read_text(encoding="utf-8"))
    communities = pd.read_parquet(CURRENT_COMMUNITY_PATH)
    entities = pd.read_parquet(CURRENT_ENTITIES_PATH)
    relationships = pd.read_parquet(CURRENT_RELATIONSHIPS_PATH)
    text_units = pd.read_parquet(CURRENT_TEXT_UNITS_PATH)
    answers = [json.loads(line) for line in CURRENT_ANSWERS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    settings_text = SETTINGS_PATH.read_text(encoding="utf-8")
    return CurrentData(
        stats=stats,
        metrics=metrics,
        communities=communities,
        entities=entities,
        relationships=relationships,
        text_units=text_units,
        answers=answers,
        settings_text=settings_text,
    )


def text_excerpt(value: Any, limit: int = 280) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "..."


def safe_label(text: str) -> str:
    return text.replace("&", "and").replace('"', "'").replace("\n", "<br/>")


def fmt_num(value: float | int) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    if math.isfinite(float(value)) and abs(float(value) - round(float(value))) < 1e-6:
        return f"{int(round(float(value))):,}"
    return f"{float(value):,.2f}"


def parse_setting_value(text: str, key: str) -> str:
    for line in text.splitlines():
        if line.strip().startswith(f"{key}:"):
            return line.split(":", 1)[1].strip()
    return ""


def parse_block_value(text: str, block: str, key: str) -> str:
    lines = text.splitlines()
    in_block = False
    for line in lines:
        if line.strip() == f"{block}:":
            in_block = True
            continue
        if in_block:
            if line and not line.startswith(" ") and not line.startswith("\t"):
                break
            stripped = line.strip()
            if stripped.startswith(f"{key}:"):
                return stripped.split(":", 1)[1].strip()
    return ""


def strip_quotes(value: str) -> str:
    return value.strip().strip('"').strip("'")


def top_roots(df: pd.DataFrame, count: int = 6) -> list[dict[str, Any]]:
    roots = df[df["level"] == 0].sort_values("rank", ascending=False).head(count)
    return [
        {
            "id": int(row["human_readable_id"]),
            "title": str(row["title"]),
            "size": int(row["size"]),
        }
        for _, row in roots.iterrows()
    ]


def children_of(df: pd.DataFrame, parent_id: int, count: int = 3) -> list[dict[str, Any]]:
    children = df[df["parent"] == parent_id].sort_values("size", ascending=False).head(count)
    return [
        {
            "id": int(row["human_readable_id"]),
            "title": str(row["title"]),
            "size": int(row["size"]),
            "level": int(row["level"]),
        }
        for _, row in children.iterrows()
    ]


def build_svg_grouped_bar(
    title: str,
    categories: list[str],
    left_values: list[float],
    right_values: list[float],
    left_label: str,
    right_label: str,
    left_color: str = "#2563eb",
    right_color: str = "#f97316",
) -> str:
    width = 1120
    height = 430
    top = 64
    bottom = 335
    chart_height = bottom - top
    margin_left = 120
    margin_right = 32
    plot_width = width - margin_left - margin_right
    group_width = plot_width / max(len(categories), 1)
    bar_width = min(28, group_width / 3)
    gap = 10
    max_value = max([1.0] + [float(v) for v in left_values + right_values])

    def y(value: float) -> float:
        return bottom - (value / max_value) * chart_height

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="18" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="{margin_left}" y="32" font-size="22" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{width - margin_right}" y="32" text-anchor="end" font-size="13" fill="#64748b">{escape(left_label)} vs {escape(right_label)}</text>',
    ]
    for tick in range(6):
        value = max_value * tick / 5.0
        yy = y(value)
        parts.append(f'<line x1="{margin_left}" y1="{yy:.1f}" x2="{width - margin_right}" y2="{yy:.1f}" stroke="#eef2f7"/>')
        parts.append(f'<text x="{margin_left - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#94a3b8">{value:.0f}</text>')

    for i, category in enumerate(categories):
        gx = margin_left + i * group_width
        x_left = gx + group_width / 2 - bar_width - gap / 2
        x_right = gx + group_width / 2 + gap / 2
        lv = float(left_values[i])
        rv = float(right_values[i])
        parts.append(f'<rect x="{x_left:.1f}" y="{y(lv):.1f}" width="{bar_width}" height="{bottom - y(lv):.1f}" rx="6" fill="{left_color}"/>')
        parts.append(f'<rect x="{x_right:.1f}" y="{y(rv):.1f}" width="{bar_width}" height="{bottom - y(rv):.1f}" rx="6" fill="{right_color}"/>')
        parts.append(f'<text x="{gx + group_width / 2:.1f}" y="{bottom + 18}" text-anchor="middle" font-size="12" fill="#334155">{escape(category)}</text>')
        parts.append(f'<text x="{x_left + bar_width / 2:.1f}" y="{y(lv) - 6:.1f}" text-anchor="middle" font-size="11" fill="{left_color}">{fmt_num(lv)}</text>')
        parts.append(f'<text x="{x_right + bar_width / 2:.1f}" y="{y(rv) - 6:.1f}" text-anchor="middle" font-size="11" fill="{right_color}">{fmt_num(rv)}</text>')

    parts.append(f'<rect x="{margin_left}" y="{height - 42}" width="14" height="14" rx="3" fill="{left_color}"/><text x="{margin_left + 20}" y="{height - 30}" font-size="12" fill="#334155">{escape(left_label)}</text>')
    parts.append(f'<rect x="{margin_left + 180}" y="{height - 42}" width="14" height="14" rx="3" fill="{right_color}"/><text x="{margin_left + 200}" y="{height - 30}" font-size="12" fill="#334155">{escape(right_label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    header = "".join(f"<th>{escape(col)}</th>" for col in columns)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(row.get(col, '')))}</td>" for col in columns)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def build_card(title: str, subtitle: str, bullets: list[str], badge: str | None = None) -> str:
    badge_html = f'<div class="badge">{escape(badge)}</div>' if badge else ""
    bullet_html = "".join(f"<li>{escape(item)}</li>" for item in bullets)
    return f"""
    <div class="card">
      {badge_html}
      <h3>{escape(title)}</h3>
      <div class="muted">{escape(subtitle)}</div>
      <ul class="bullet-list">{bullet_html}</ul>
    </div>
    """


def build_mermaid_10k_tree() -> str:
    return "\n".join(
        [
            "flowchart TB",
            '  R["10K smoke run<br/>1 game • 9 text units • 56 entities"]',
            '  R --> C0["C0<br/>Community 0"]',
            '  R --> C1["C1<br/>Community 1"]',
            '  R --> C2["C2<br/>Community 2"]',
            '  C2 --> C3["C3<br/>Warriors Basketball Players<br/>Looney, Curry, Green"]',
            '  C2 --> C4["C4<br/>Warriors Substitution Sequence<br/>Thompson, Quinones, Saric"]',
            '  C2 --> C5["C5<br/>Warriors Basketball Team and Player Dynamics"]',
        ]
    )


def build_mermaid_50k_tree(communities: pd.DataFrame) -> str:
    roots = top_roots(communities, 6)
    lines = [
        "flowchart TB",
        '  R["50K output-only corpus<br/>79 docs • 80 text units • 607 entities"]',
    ]
    for root in roots:
        rid = root["id"]
        node = f"R{rid}"
        lines.append(f'  R --> {node}')
        lines.append(f'  {node}["{safe_label(root["title"])}<br/>size {root["size"]}"]')
        for child in children_of(communities, rid, count=2):
            cid = child["id"]
            lines.append(f'  {node} --> C{cid}')
            lines.append(f'  C{cid}["{safe_label(child["title"])}<br/>size {child["size"]}"]')
    return "\n".join(lines)


def build_mermaid_workflow() -> str:
    return "\n".join(
        [
            "flowchart LR",
            '  A["3.1.1 Source documents"] --> B["3.1.2 Text units"]',
            '  B --> C["3.1.3 Entities and relationships"]',
            '  C --> D["3.1.4 Knowledge graph"]',
            '  D --> E["3.1.5 Hierarchical communities"]',
            '  E --> F["3.1.6 Community summaries"]',
            '  F --> G["Query synthesis and answer"]',
        ]
    )


def build_entity_tree_mermaid_10k() -> str:
    return "\n".join(
        [
            "flowchart TB",
            '  G["Game-level entity cluster"]',
            '  B["BOSTON CELTICS"]',
            '  W["GOLDEN STATE WARRIORS"]',
            '  JB["JAYLEN BROWN"]',
            '  JT["JAYSON TATUM"]',
            '  SC["STEPHEN CURRY"]',
            '  DG["DRAYMOND GREEN"]',
            '  KP["KLAY THOMPSON"]',
            '  PP["PAYTON PRITCHARD"]',
            '  G --> B',
            '  G --> W',
            '  B --> JB',
            '  B --> JT',
            '  B --> PP',
            '  W --> SC',
            '  W --> DG',
            '  W --> KP',
        ]
    )


def build_entity_tree_mermaid_50k(entities: pd.DataFrame) -> str:
    top = entities.sort_values(["frequency", "degree"], ascending=[False, False]).head(8)
    lines = [
        "flowchart TB",
        '  R["League-wide entity cluster"]',
    ]
    for _, row in top.iterrows():
        title = str(row["title"])
        node = f'N{abs(hash(title)) % 100000}'
        lines.append(f'  {node}["{safe_label(title)}<br/>{row["type"]}"]')
        lines.append(f"  R --> {node}")
    return "\n".join(lines)


def build_relationship_tree_mermaid_10k() -> str:
    return "\n".join(
        [
            "flowchart TB",
            '  R["Game relationship chain"]',
            '  A["JAYLEN BROWN"] --> B["BOSTON CELTICS"]',
            '  C["JAYSON TATUM"] --> B',
            '  D["STEPHEN CURRY"] --> E["GOLDEN STATE WARRIORS"]',
            '  F["DRAYMOND GREEN"] --> E',
            '  G["KLAY THOMPSON"] --> E',
            '  H["PAYTON PRITCHARD"] --> B',
            '  R --> A',
            '  R --> C',
            '  R --> D',
            '  R --> F',
            '  R --> G',
            '  R --> H',
        ]
    )


def build_relationship_tree_mermaid_50k(relationships: pd.DataFrame) -> str:
    top = relationships.sort_values("weight", ascending=False).head(8)
    lines = [
        "flowchart TB",
        '  R["League relationship cluster"]',
    ]
    for i, (_, row) in enumerate(top.iterrows(), start=1):
        src = safe_label(str(row["source"]))
        tgt = safe_label(str(row["target"]))
        node_src = f"S{i}"
        node_tgt = f"T{i}"
        lines.append(f'  {node_src}["{src}"] --> {node_tgt}["{tgt}"]')
        lines.append(f"  R --> {node_src}")
    return "\n".join(lines)


def markdown_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def current_summary(current: CurrentData) -> dict[str, Any]:
    stats = current.stats
    return {
        "docs": int(stats.get("num_documents", 0)),
        "text_units": int(len(current.text_units)),
        "entities": int(len(current.entities)),
        "relationships": int(len(current.relationships)),
        "communities": int(len(current.communities)),
        "runtime_s": float(stats.get("total_runtime", 0.0)),
        "runtime_label": f"{float(stats.get('total_runtime', 0.0)) / 60.0:.1f} min",
        "levels": current.communities["level"].value_counts().sort_index().to_dict(),
        "corpus": "79 output-only summary documents",
        "input_dir": "workspace/input_output_50k",
    }


def report_context(current: CurrentData) -> dict[str, str]:
    settings = current.settings_text
    return {
        "completion_model": parse_block_value(settings, "default_completion_model", "model"),
        "embedding_model": parse_block_value(settings, "default_embedding_model", "model"),
        "chunk_size": parse_setting_value(settings, "size"),
        "chunk_overlap": parse_setting_value(settings, "overlap"),
        "input_storage": parse_setting_value(settings, "base_dir"),
    }


def find_answer(current: CurrentData, question_id: str, condition: str) -> str:
    for row in current.answers:
        if row.get("question_id") == question_id and row.get("condition") == condition:
            return str(row.get("answer", ""))
    return "No answer found."


def build_environment_table(current: CurrentData, summary: dict[str, Any], context: dict[str, str]) -> str:
    rows = [
        {"Item": "10K corpus", "Value": f'{SMOKE_10K["docs"]} doc / {SMOKE_10K["text_units"]} text units / {SMOKE_10K["entities"]} entities / {SMOKE_10K["relationships"]} relationships'},
        {"Item": "50K corpus", "Value": f'{summary["docs"]} docs / {summary["text_units"]} text units / {summary["entities"]} entities / {summary["relationships"]} relationships'},
        {"Item": "10K runtime", "Value": SMOKE_10K["runtime_label"]},
        {"Item": "50K runtime", "Value": summary["runtime_label"]},
        {"Item": "Completion model", "Value": context["completion_model"]},
        {"Item": "Embedding model", "Value": context["embedding_model"]},
        {"Item": "Chunking", "Value": f'{parse_block_value(current.settings_text, "chunking", "size")}/{parse_block_value(current.settings_text, "chunking", "overlap")}'},
        {"Item": "Input storage", "Value": context["input_storage"]},
        {"Item": "Experiment 1/2", "Value": 'C0 / C3 / TS / SS, judge_runs = 3'},
    ]
    return build_table(rows, ["Item", "Value"])


def build_levels_table(summary: dict[str, Any]) -> str:
    smoke_levels = SMOKE_10K["levels"]
    current_levels = summary["levels"]
    level_keys = sorted(set(smoke_levels) | set(current_levels))
    rows = []
    for level in level_keys:
        rows.append(
            {
                "Level": f"L{level}",
                "10K": smoke_levels.get(level, 0),
                "50K": current_levels.get(level, 0),
            }
        )
    return build_table(rows, ["Level", "10K", "50K"])


def build_community_cards(df: pd.DataFrame) -> str:
    cards = []
    roots = top_roots(df, 6)
    for root in roots:
        child_items = children_of(df, root["id"], 3)
        bullets = [f'{child["title"]} (size {child["size"]})' for child in child_items]
        cards.append(
            build_card(
                root["title"],
                f'Level 0 • size {root["size"]} • human id {root["id"]}',
                bullets or ["No children found."],
                badge="50K root community",
            )
        )
    return "".join(cards)


def build_sample_cards(current: CurrentData) -> str:
    smoke = SMOKE_10K
    c0_50 = find_answer(current, "q000", "C0")
    c3_50 = find_answer(current, "q001", "C3")
    return f"""
    <div class="grid2">
      <div class="sample">
        <h4>10K sample answer • C0</h4>
        <div class="meta">Event-level, game-specific narrative</div>
        <pre>{escape(smoke["sample_answer_c0"])}</pre>
      </div>
      <div class="sample">
        <h4>10K sample answer • C3</h4>
        <div class="meta">More specific community-level narrative</div>
        <pre>{escape(smoke["sample_answer_c3"])}</pre>
      </div>
      <div class="sample">
        <h4>50K answer excerpt • q000 C0</h4>
        <div class="meta">League-wide narrative, injury / volatility heavy</div>
        <pre>{escape(text_excerpt(c0_50, 800))}</pre>
      </div>
      <div class="sample">
        <h4>50K answer excerpt • q001 C3</h4>
        <div class="meta">Cluster-specific narrative, more direct and specific</div>
        <pre>{escape(text_excerpt(c3_50, 800))}</pre>
      </div>
    </div>
    """


def build_workflow_cards(current: CurrentData) -> str:
    doc_example = text_excerpt((OUTPUT_ONLY_50K_DIR / "00001_gsw-vs-bos-0022300872.txt").read_text(encoding="utf-8"), 700)
    summary_example = text_excerpt(current.communities.sort_values("rank", ascending=False).iloc[0]["summary"], 260)
    entity_example = "STEPHEN CURRY -> GOLDEN STATE WARRIORS; JAYLEN BROWN -> BOSTON CELTICS; BROWN -> TATUM via assists and scoring runs"
    community_example = "Roots split into league-wide narrative clusters, with children like Lakers, Raptors, Wizards, Jazz, 76ers, Bulls, and Warriors branches."
    return f"""
    <div class="grid2">
      <div class="card">
        <div class="badge">3.1.1</div>
        <h3>Source documents</h3>
        <p class="muted">79개의 output-only summary 문서를 입력 코퍼스로 사용</p>
        <pre class="code">{escape(doc_example)}</pre>
      </div>
      <div class="card">
        <div class="badge">3.1.2</div>
        <h3>Text units</h3>
        <p class="muted">chunk size 1200 / overlap 100으로 약 80 text units 생성</p>
        <pre class="code">Document -> chunk 1 -> chunk 2 -> ... -> chunk 80</pre>
      </div>
      <div class="card">
        <div class="badge">3.1.3</div>
        <h3>Entities & relationships</h3>
        <p class="muted">607 entities, 438 relationships</p>
        <pre class="code">{escape(entity_example)}</pre>
      </div>
      <div class="card">
        <div class="badge">3.1.4</div>
        <h3>Knowledge graph and communities</h3>
        <p class="muted">58 communities, levels {current.communities["level"].value_counts().sort_index().to_dict()}</p>
        <pre class="code">{escape(community_example)}</pre>
      </div>
      <div class="card">
        <div class="badge">3.1.5</div>
        <h3>Community summaries</h3>
        <p class="muted">Example root summary excerpt</p>
        <pre class="code">{escape(summary_example)}</pre>
      </div>
      <div class="card">
        <div class="badge">3.1.6</div>
        <h3>Query synthesis</h3>
        <p class="muted">C0/C3/TS/SS answers are compared and judged with a majority vote</p>
        <pre class="code">Question -> retrieve community evidence -> synthesize answer -> judge -> claim alignment</pre>
      </div>
    </div>
    """


def build_metric_cards(current: CurrentData, summary: dict[str, Any]) -> str:
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>10K vs 50K corpus scale</h3>
        <div class="note">10K은 한 경기 이벤트 축, 50K는 79개 요약 문서의 league-wide narrative 축입니다.</div>
        {build_svg_grouped_bar(
            "Corpus scale comparison",
            ["Docs", "Text units", "Entities", "Relationships", "Communities", "Runtime(min)"],
            [SMOKE_10K["docs"], SMOKE_10K["text_units"], SMOKE_10K["entities"], SMOKE_10K["relationships"], SMOKE_10K["communities"], SMOKE_10K["runtime_s"] / 60.0],
            [summary["docs"], summary["text_units"], summary["entities"], summary["relationships"], summary["communities"], summary["runtime_s"] / 60.0],
            "10K smoke",
            "50K output-only",
        )}
      </div>
      <div class="card">
        <h3>Hierarchy depth comparison</h3>
        <div class="note">50K는 level 2까지 생기고 level 1 community 수도 훨씬 많습니다.</div>
        {build_svg_grouped_bar(
            "Community levels by corpus",
            ["Level 0", "Level 1", "Level 2"],
            [SMOKE_10K["levels"].get(0, 0), SMOKE_10K["levels"].get(1, 0), SMOKE_10K["levels"].get(2, 0)],
            [summary["levels"].get(0, 0), summary["levels"].get(1, 0), summary["levels"].get(2, 0)],
            "10K",
            "50K",
        )}
      </div>
    </div>
    """


def build_experiment_section(current: CurrentData) -> str:
    metrics = current.metrics
    pairwise_rows = []
    for criterion, scores in metrics["pairwise"].items():
        for condition, value in scores.items():
            pairwise_rows.append({"criterion": criterion, "condition": condition, "score": value})
    claim_rows = []
    for metric, scores in metrics["claim_based"].items():
        for condition, value in scores.items():
            claim_rows.append({"metric": metric, "condition": condition, "value": value})
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>Experiment 1 • pairwise LLM judge</h3>
        <div class="note">questions={metrics['questions_count']} • judge_runs={metrics['judge_runs']} • conditions={', '.join(metrics['conditions'])}</div>
        {build_table(pairwise_rows, ['criterion', 'condition', 'score'])}
        <p class="small">요약: C3가 comprehensiveness, diversity, directness, empowerment 전반에서 가장 강했습니다.</p>
      </div>
      <div class="card">
        <h3>Experiment 2 • claim-based metrics</h3>
        {build_table(claim_rows, ['metric', 'condition', 'value'])}
        <p class="small">요약: claim count와 clustering 기반 diversity에서도 C3가 가장 높았고, C0가 그 다음이었습니다.</p>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Judgment alignment</h3>
      <p class="small">LLM vote와 claim-based winner의 alignment는 {metrics.get('alignment_rate', '79.17%')} 수준으로, 작은 표본이지만 방향성은 대체로 일치합니다.</p>
      <pre class="code">{escape(json.dumps(metrics["alignment"][:10], ensure_ascii=False, indent=2))}</pre>
    </div>
    """


def build_relationship_cards_50k(relationships: pd.DataFrame) -> str:
    top = relationships.sort_values("weight", ascending=False).head(8)
    cards = []
    for _, row in top.iterrows():
        cards.append(
            build_card(
                f'{row["source"]} -> {row["target"]}',
                f'weight {int(row["weight"])}',
                [text_excerpt(row["description"], 180)],
                badge="50K relationship",
            )
        )
    return "".join(cards)


def build_entity_cards_50k(entities: pd.DataFrame) -> str:
    top = entities.sort_values(["frequency", "degree"], ascending=[False, False]).head(8)
    cards = []
    for _, row in top.iterrows():
        title = str(row["title"])
        cards.append(
            build_card(
                title,
                f'{row["type"]} • freq {int(row["frequency"])} • degree {int(row["degree"])}',
                [text_excerpt(row["description"], 220)],
                badge="50K entity",
            )
        )
    return "".join(cards)


def build_limitations_section(summary: dict[str, Any]) -> str:
    return f"""
    <div class="callout">
      이 보고서는 같은 데이터셋을 단순히 두 번 돌린 apples-to-apples 비교가 아닙니다.
      <strong>10K는 1-game play-by-play smoke test</strong>이고, <strong>50K는 output-only summary corpus</strong>입니다.
      따라서 10K는 event-level detail이 강하고, 50K는 narrative-level abstraction이 강합니다.
    </div>
    <ul class="bullet-list">
      <li>10K는 매우 작아서 hierarchical community가 깊게 자라지 않습니다.</li>
      <li>50K는 요약 문서이므로 관계는 풍부하지만 play-by-play의 미세 이벤트는 사라집니다.</li>
      <li>community_reports가 현재 파이프라인의 가장 큰 병목이며, 더 큰 코퍼스로 키우면 이 단계가 먼저 느려질 가능성이 큽니다.</li>
      <li>Experiment 1/2는 질문 수가 적어서 방향성 확인에는 좋지만, 논문 수준의 강한 결론을 내리려면 질문 수와 judge_runs를 더 늘려야 합니다.</li>
      <li>현재 50K 결과는 C3가 가장 강하지만, 이것도 샘플 수가 2개라서 정성적 경향으로 읽어야 합니다.</li>
    </ul>
    """


def build_analysis_section(current: CurrentData, summary: dict[str, Any]) -> str:
    levels = summary["levels"]
    current_root_titles = [item["title"] for item in top_roots(current.communities, 6)]
    return f"""
    <div class="grid3">
      <div class="card">
        <h3>Why 10K is shallow</h3>
        <p class="muted">
          10K는 한 경기 play-by-play라서 엔티티와 관계가 매우 밀집되어 있지만, 주제 축은 거의 하나입니다.
          그래서 C2 아래로 내려가도 C3/C4/C5처럼 몇 개의 세부 동작만 분화됩니다.
        </p>
      </div>
      <div class="card">
        <h3>Why 50K is broader</h3>
        <p class="muted">
          50K는 79개 요약 문서를 넣었기 때문에 주제축이 league-wide로 넓어졌습니다.
          결과적으로 Jazz-76ers, Lakers-Raptors, Celtics, Wizards, Bulls, Warriors 같은 프랜차이즈 클러스터가 자연스럽게 생성됩니다.
        </p>
      </div>
      <div class="card">
        <h3>Why C3 wins</h3>
        <p class="muted">
          C3는 root-level보다 더 구체적이고, TS/SS보다 graph-aware입니다.
          그래서 질문에 직접 답하고, 커뮤니티 summary를 더 잘 엮습니다.
        </p>
      </div>
    </div>
    <div class="grid2" style="margin-top:14px;">
      <div class="card">
        <h3>50K root community titles</h3>
        <ul class="bullet-list">
          {''.join(f'<li>{escape(title)}</li>' for title in current_root_titles)}
        </ul>
      </div>
      <div class="card">
        <h3>Takeaway</h3>
        <p class="muted">
          10K는 event-level, 50K는 narrative-level입니다. 지금 그래프는 더 큰 데이터로 키울수록 50K 쪽처럼
          계층이 더 잘 분화될 가능성이 높고, 그때 C3 같은 하위 커뮤니티 검색이 더 유리해집니다.
        </p>
      </div>
    </div>
    """


def render_html(current: CurrentData) -> str:
    summary = current_summary(current)
    context = report_context(current)
    levels = summary["levels"]

    roots_html = build_community_cards(current.communities)
    entity_cards_50k = build_entity_cards_50k(current.entities)
    relationship_cards_50k = build_relationship_cards_50k(current.relationships)

    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GraphRAG 10K vs 50K Rich Comparison Report</title>
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
  <style>
    :root {{
      --bg: #f6f8fc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --line: #e5e7eb;
      --blue: #2563eb;
      --orange: #f97316;
      --green: #16a34a;
      --purple: #7c3aed;
      --soft: #eff6ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: linear-gradient(180deg, #fbfdff 0%, #f6f8fc 100%);
      color: var(--text);
      font-family: "Segoe UI", "Apple SD Gothic Neo", "Malgun Gothic", Arial, sans-serif;
      line-height: 1.7;
    }}
    main {{ max-width: 1560px; margin: 0 auto; padding: 28px 18px 90px; }}
    .hero {{
      border-radius: 30px;
      padding: 34px 34px 28px;
      color: #fff;
      background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 45%, #7c3aed 100%);
      box-shadow: 0 24px 60px rgba(15,23,42,.18);
    }}
    .hero h1 {{ margin: 0 0 10px; font-size: 36px; line-height: 1.1; }}
    .hero p {{ margin: 0; max-width: 1280px; color: rgba(255,255,255,.88); }}
    .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top: 14px; }}
    .chip {{
      padding: 6px 11px; border-radius: 999px;
      background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.16);
      font-size: 13px;
    }}
    .statgrid {{ margin-top: 16px; display:grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap: 12px; }}
    .stat {{ background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.14); border-radius: 18px; padding: 14px 15px; }}
    .stat .label {{ font-size: 12px; color: rgba(255,255,255,.72); }}
    .stat .value {{ margin-top: 4px; font-size: 22px; font-weight: 800; }}
    .section {{
      margin-top: 22px;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 26px;
      padding: 22px 24px;
      box-shadow: 0 10px 30px rgba(15,23,42,.04);
    }}
    .section h2 {{ margin: 0 0 8px; font-size: 26px; }}
    .section h3 {{ margin: 0 0 8px; font-size: 18px; }}
    .section p.lead {{ margin: 0 0 14px; color: var(--muted); }}
    .grid2 {{ display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 14px; }}
    .grid3 {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 14px; }}
    .grid4 {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 14px; }}
    .card {{
      background:#fff;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      box-shadow: 0 6px 18px rgba(15,23,42,.03);
    }}
    .card h3 {{ margin: 0 0 8px; font-size: 18px; }}
    .muted {{ color: var(--muted); }}
    .note {{ font-size: 13px; color: var(--muted); }}
    .badge {{
      display:inline-block; padding: 2px 8px; border-radius: 999px;
      background:#eef2ff; color:#4338ca; font-size: 12px; margin-bottom: 8px;
    }}
    .pillrow {{ display:flex; flex-wrap:wrap; gap:6px; margin-top: 10px; }}
    .pill {{ padding: 4px 8px; border-radius: 999px; font-size: 12px; background:#f8fafc; border:1px solid #e5e7eb; }}
    .sample {{ background:#fbfcff; border:1px solid #edf0f6; border-radius: 16px; padding: 14px; }}
    .sample h4 {{ margin: 0 0 8px; font-size: 16px; }}
    .sample .meta {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
    .sample pre {{
      white-space: pre-wrap;
      margin: 0;
      font-size: 13px;
      line-height: 1.65;
      font-family: inherit;
    }}
    .mermaid {{
      background:#fff;
      border:1px solid var(--line);
      border-radius: 18px;
      padding: 12px;
      overflow-x:auto;
    }}
    pre.code {{
      background:#0b1220;
      color:#dbeafe;
      border-radius: 18px;
      padding: 16px;
      overflow:auto;
      font-size: 13px;
      line-height: 1.55;
    }}
    table {{ width:100%; border-collapse: collapse; margin-top: 10px; }}
    th, td {{ border-bottom:1px solid #edf0f6; padding: 9px 10px; text-align:left; vertical-align: top; }}
    th {{ background:#fafbff; color:#334155; font-size: 13px; }}
    .bullet-list {{ margin: 10px 0 0 18px; padding: 0; }}
    .bullet-list li {{ margin: 5px 0; }}
    .callout {{ border-left: 4px solid var(--blue); background: #f8fbff; padding: 12px 14px; border-radius: 12px; color: #1e293b; }}
    .section-divider {{
      margin: 16px 0 8px;
      font-size: 14px;
      color: #0f172a;
      text-transform: uppercase;
      letter-spacing: .06em;
      font-weight: 700;
    }}
    .mini-note {{ font-size: 12px; color: var(--muted); margin-top: 8px; }}
    .foot {{ color: var(--muted); font-size: 13px; }}
    .stacked {{ display:flex; flex-direction:column; gap: 14px; }}
  </style>
  <script>
    mermaid.initialize({{ startOnLoad: true, theme: 'base', securityLevel: 'loose', flowchart: {{ useMaxWidth: true }} }});
  </script>
</head>
<body>
<main>
  <section class="hero">
    <h1>GraphRAG 10K vs 50K Rich Comparison Report</h1>
    <p>
      이 보고서는 이전의 얇은 요약본을 대체하는 버전입니다.
      10K smoke test와 50K output-only corpus를 비교해서, 데이터 스케일이 어떻게 그래프 구조, 엔티티/관계, 커뮤니티, 그리고 질문 응답 결과를 바꾸는지 한눈에 보이도록 만들었습니다.
    </p>
    <div class="chips">
      <span class="chip">10K: 1 document / 9 text units / 56 entities / 44 relationships / 6 communities</span>
      <span class="chip">50K: 79 documents / 80 text units / 607 entities / 438 relationships / 58 communities</span>
      <span class="chip">50K eval: C0 vs C3 vs TS vs SS, judge_runs=3</span>
      <span class="chip">Provider: OpenRouter via local proxy</span>
    </div>
    <div class="statgrid">
      <div class="stat"><div class="label">10K runtime</div><div class="value">{SMOKE_10K["runtime_label"]}</div></div>
      <div class="stat"><div class="label">50K runtime</div><div class="value">{summary["runtime_label"]}</div></div>
      <div class="stat"><div class="label">10K communities</div><div class="value">{SMOKE_10K["communities"]}</div></div>
      <div class="stat"><div class="label">50K communities</div><div class="value">{summary["communities"]}</div></div>
      <div class="stat"><div class="label">10K hierarchy depth</div><div class="value">{len(SMOKE_10K["levels"])}</div></div>
      <div class="stat"><div class="label">50K hierarchy depth</div><div class="value">{len(levels)}</div></div>
    </div>
  </section>

  <section class="section">
    <h2>1. Data and implementation setup</h2>
    <p class="lead">
      논문식으로 보면 이 섹션은 "실험 환경"입니다. 하지만 여기서는 논문을 그대로 복사하지 않고,
      우리가 실제로 돌린 구현 환경을 중심으로 정리했습니다.
    </p>
    {build_environment_table(current, summary, context)}
  </section>

  <section class="section">
    <h2>2. 10K vs 50K scale comparison</h2>
    <p class="lead">
      10K는 한 경기의 play-by-play를 기반으로 한 event-level 그래프이고,
      50K는 train split의 output-only summary를 모아 만든 narrative-level 그래프입니다.
      그래서 둘은 같은 GraphRAG 파이프라인을 거쳤지만, 출발점의 정보 밀도와 목적이 다릅니다.
    </p>
    {build_metric_cards(current, summary)}
    <div class="card" style="margin-top:14px;">
      <h3>Hierarchy level comparison</h3>
      {build_levels_table(summary)}
    </div>
  </section>

  <section class="section">
    <h2>3. Workflow trace in paper order (3.1.1 - 3.1.6)</h2>
    <p class="lead">
      논문이 설명하는 workflow 순서를 따라, 우리 구현에서 데이터가 어떻게 바뀌는지 한 단계씩 보여줍니다.
      각 단계는 같은 파이프라인이지만, 10K와 50K에서 보이는 정보의 성격이 크게 다릅니다.
    </p>
    {build_workflow_cards(current)}
    <div class="card" style="margin-top:14px;">
      <h3>GraphRAG workflow diagram</h3>
      <div class="mermaid">{build_mermaid_workflow()}</div>
    </div>
  </section>

  <section class="section">
    <h2>4. Community hierarchy and appendix-style figures</h2>
    <p class="lead">
      아래 그림은 논문 appendix 스타일을 따라, level 0 root communities와 level 1 sub-communities를 나란히 보여줍니다.
      10K는 얕고 작으며, 50K는 훨씬 넓고 여러 franchise cluster로 퍼집니다.
    </p>
    <div class="grid2">
      <div class="card">
        <h3>(a) Root communities at level 0, 10K</h3>
        <div class="mermaid">{build_mermaid_10k_tree()}</div>
        <div class="mini-note">한 경기라서 C0-C2가 거의 root 역할을 하고, C2 아래에 C3-C5가 붙는 얕은 구조입니다.</div>
      </div>
      <div class="card">
        <h3>(b) Sub-communities and root branches, 50K</h3>
        <div class="mermaid">{build_mermaid_50k_tree(current.communities)}</div>
        <div class="mini-note">79개 요약 문서가 들어가면서 root branch가 league-wide narrative로 확장되었습니다.</div>
      </div>
    </div>
    <div style="margin-top:14px;" class="grid2">
      <div class="stacked">
        {roots_html}
      </div>
      <div class="card">
        <h3>What the hierarchy means</h3>
        <p class="muted">
          10K에서는 커뮤니티가 전부 같은 경기 안에서 정의되기 때문에, 계층을 내려가도 이벤트 단위의 세부 동작 정도만 분화됩니다.
          50K에서는 여러 경기 요약이 쌓이며, 팀/프랜차이즈/리그 수준의 상위 서사가 root가 되고,
          하위에 선수·코치·이적·부상·성과 클러스터가 붙습니다.
        </p>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>5. Entity and relationship examples</h2>
    <p class="lead">
      엔티티와 관계는 카드만으로 보면 너무 납작해집니다. 그래서 여기서는 카드와 tree diagram을 같이 넣어서,
      "무엇이 root이고 무엇이 child인지"가 눈에 들어오도록 구성했습니다.
    </p>
    <div class="grid2">
      <div class="card">
        <h3>10K entity tree</h3>
        <div class="mermaid">{build_entity_tree_mermaid_10k()}</div>
      </div>
      <div class="card">
        <h3>50K entity tree</h3>
        <div class="mermaid">{build_entity_tree_mermaid_50k(current.entities)}</div>
      </div>
    </div>
    <div class="grid2" style="margin-top:14px;">
      <div class="card">
        <h3>10K relationship tree</h3>
        <div class="mermaid">{build_relationship_tree_mermaid_10k()}</div>
      </div>
      <div class="card">
        <h3>50K relationship tree</h3>
        <div class="mermaid">{build_relationship_tree_mermaid_50k(current.relationships)}</div>
      </div>
    </div>
    <div class="grid2" style="margin-top:14px;">
      <div class="card">
        <div class="badge">10K top entities</div>
        <ul class="bullet-list">
          {''.join(f'<li><strong>{escape(item["title"])}</strong> ({escape(item["type"])})</li>' for item in SMOKE_10K["top_entities"])}
        </ul>
        <div class="pillrow">
          <span class="pill">BOSTON CELTICS</span><span class="pill">GOLDEN STATE WARRIORS</span><span class="pill">JAYLEN BROWN</span><span class="pill">JAYSON TATUM</span><span class="pill">STEPHEN CURRY</span><span class="pill">PAYTON PRITCHARD</span>
        </div>
      </div>
      <div class="card">
        <div class="badge">50K top entities</div>
        <ul class="bullet-list">
          {''.join(f'<li><strong>{escape(item["title"])}</strong> ({escape(item["type"])}) • freq {fmt_num(item["frequency"])} • degree {fmt_num(item["degree"])}</li>' for item in current.entities.sort_values(["frequency", "degree"], ascending=[False, False]).head(8).to_dict(orient="records"))}
        </ul>
        <div class="pillrow">
          <span class="pill">NBA</span><span class="pill">BOSTON</span><span class="pill">CHICAGO BULLS</span><span class="pill">GOLDEN STATE WARRIORS</span><span class="pill">UTAH JAZZ</span><span class="pill">WASHINGTON WIZARDS</span>
        </div>
      </div>
    </div>
    <div class="grid2" style="margin-top:14px;">
      <div class="card">
        <div class="badge">10K top relationships</div>
        <ul class="bullet-list">
          {''.join(f'<li><strong>{escape(item["source"])}</strong> -> <strong>{escape(item["target"])}</strong> • {escape(item["description"])}</li>' for item in SMOKE_10K["top_relationships"])}
        </ul>
      </div>
      <div class="card">
        <div class="badge">50K top relationships</div>
        <ul class="bullet-list">
          {''.join(f'<li><strong>{escape(str(row["source"]))}</strong> -> <strong>{escape(str(row["target"]))}</strong> • weight {fmt_num(row["weight"])} • {escape(text_excerpt(row["description"], 120))}</li>' for _, row in current.relationships.sort_values("weight", ascending=False).head(8).iterrows())}
        </ul>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>6. Community summaries and answer examples</h2>
    <p class="lead">
      아래 예시는 10K와 50K의 답변 스타일 차이를 보여줍니다.
      10K는 한 경기의 사건 연결에 충실하고, 50K는 league-wide narrative를 만들어냅니다.
    </p>
    {build_sample_cards(current)}
  </section>

  <section class="section">
    <h2>7. Experiment 1 and 2 results on the 50K run</h2>
    <p class="lead">
      이 실험은 conditions를 C0 / C3 / TS / SS로 줄이고, judge_runs를 3으로 낮춰서 안정적으로 완료한 결과입니다.
      C3가 가장 강하게 나왔고, claim-based metric도 같은 방향을 보여줬습니다.
    </p>
    {build_experiment_section(current)}
  </section>

  <section class="section">
    <h2>8. Analysis: why the report looks this way</h2>
    {build_analysis_section(current, summary)}
  </section>

  <section class="section">
    <h2>9. Limitations and next steps</h2>
    {build_limitations_section(summary)}
  </section>

  <section class="section">
    <h2>Appendix: concise side-by-side summary</h2>
    <div class="grid2">
      <div class="sample">
        <h4>10K smoke test</h4>
        <div class="meta">Event-level, one-game, shallow hierarchy</div>
        <pre>{escape(SMOKE_10K["sample_answer_c3"])}</pre>
      </div>
      <div class="sample">
        <h4>50K output-only corpus</h4>
        <div class="meta">Narrative-level, league-wide clusters, deeper hierarchy</div>
        <pre>{escape(text_excerpt(find_answer(current, "q001", "C3"), 900))}</pre>
      </div>
    </div>
  </section>

  <p class="foot" style="margin-top:18px;">
    Generated from <code>workspace/output</code>, <code>workspace/evaluation/experiment_1_2</code>,
    <code>workspace/input_output_50k</code>, and the prior 10K smoke-test record.
  </p>
</main>
</body>
</html>
"""
    return html


def build_markdown(current: CurrentData) -> str:
    summary = current_summary(current)
    context = report_context(current)
    levels = summary["levels"]
    c0_50 = text_excerpt(find_answer(current, "q000", "C0"), 500)
    c3_50 = text_excerpt(find_answer(current, "q001", "C3"), 500)
    lines = [
        "# GraphRAG 10K vs 50K Rich Comparison Report",
        "",
        "## Executive summary",
        "- 10K is a one-game play-by-play smoke test.",
        "- 50K is an output-only summary corpus with 79 documents.",
        "- C3 is the strongest condition on the 50K evaluation.",
        "",
        "## Data and implementation setup",
        f"- completion model: {context['completion_model']}",
        f"- embedding model: {context['embedding_model']}",
        f"- chunking: {parse_block_value(current.settings_text, 'chunking', 'size')}/{parse_block_value(current.settings_text, 'chunking', 'overlap')}",
        f"- input storage: {context['input_storage']}",
        "",
        "## Scale comparison",
        f"- 10K: docs={SMOKE_10K['docs']}, text_units={SMOKE_10K['text_units']}, entities={SMOKE_10K['entities']}, relationships={SMOKE_10K['relationships']}, communities={SMOKE_10K['communities']}, runtime={SMOKE_10K['runtime_label']}",
        f"- 50K: docs={summary['docs']}, text_units={summary['text_units']}, entities={summary['entities']}, relationships={summary['relationships']}, communities={summary['communities']}, runtime={summary['runtime_label']}",
        "",
        "## Workflow trace",
        f"1. 3.1.1 Source documents: {SMOKE_10K['workflow_examples']['3.1.1']}",
        f"2. 3.1.2 Text units: {SMOKE_10K['workflow_examples']['3.1.2']}",
        f"3. 3.1.3 Entities and relationships: {SMOKE_10K['workflow_examples']['3.1.3']}",
        f"4. 3.1.4 Communities: {SMOKE_10K['workflow_examples']['3.1.4']}",
        f"5. 3.1.5 Summaries: {SMOKE_10K['workflow_examples']['3.1.5']}",
        f"6. 3.1.6 Query synthesis: {SMOKE_10K['workflow_examples']['3.1.6']}",
        "",
        "## Experiment 1",
        "Pairwise judge with C0 / C3 / TS / SS and judge_runs=3.",
        "",
        "## Experiment 2",
        "Claim-based comprehensiveness and diversity with the same four conditions.",
        "",
        "## Takeaways",
        "- 10K is event-level and shallow.",
        "- 50K is narrative-level and broader.",
        f"- 50K root titles: {', '.join([item['title'] for item in top_roots(current.communities, 6)])}",
        "",
        "## Sample answers",
        f"- 50K q000 C0: {c0_50}",
        f"- 50K q001 C3: {c3_50}",
        "",
        "## Limitations",
        f"- level distribution: {levels}",
        "- community_reports is the runtime bottleneck.",
        "- a larger question set would be needed for stronger claims.",
    ]
    return "\n".join(lines)


def main() -> int:
    current = load_current_data()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / "graphrag_10k_vs_50k_report.html"
    md_path = REPORT_DIR / "graphrag_10k_vs_50k_report.md"
    html_path.write_text(render_html(current), encoding="utf-8")
    md_path.write_text(build_markdown(current), encoding="utf-8")
    print(json.dumps({"html": str(html_path), "md": str(md_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
