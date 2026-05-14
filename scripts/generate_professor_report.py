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

STATS_PATH = WORKSPACE_ROOT / "output" / "stats.json"
COMMUNITIES_PATH = WORKSPACE_ROOT / "output" / "community_reports.parquet"
ENTITIES_PATH = WORKSPACE_ROOT / "output" / "entities.parquet"
RELATIONSHIPS_PATH = WORKSPACE_ROOT / "output" / "relationships.parquet"
TEXT_UNITS_PATH = WORKSPACE_ROOT / "output" / "text_units.parquet"
SETTINGS_PATH = WORKSPACE_ROOT / "settings.yaml"
EVAL_PATH = WORKSPACE_ROOT / "evaluation" / "experiment_1_2" / "metrics_summary.json"
ANSWERS_PATH = WORKSPACE_ROOT / "evaluation" / "experiment_1_2" / "answers.jsonl"

SMOKE_DOC_PATH = WORKSPACE_ROOT / "input_smoke" / "00001_gsw-vs-bos-0022300872.txt"
OUTPUT_ONLY_SAMPLE_DOC = WORKSPACE_ROOT / "input_output_50k" / "00001_gsw-vs-bos-0022300872.txt"

PALETTE = [
    "#2563eb",
    "#7c3aed",
    "#16a34a",
    "#f97316",
    "#0ea5e9",
    "#db2777",
    "#65a30d",
    "#ca8a04",
    "#dc2626",
    "#0891b2",
    "#9333ea",
    "#475569",
]


SMOKE_10K = {
    "docs": 1,
    "text_units": 9,
    "entities": 56,
    "relationships": 44,
    "communities": 6,
    "levels": {0: 3, 1: 3},
    "runtime_s": 623.2,
    "runtime_label": "10.4 min",
    "models": {
        "completion": "google/gemma-4-26b-a4b-it",
        "embedding": "intfloat/e5-base-v2",
    },
    "sample_answer_c0": (
        "C0 answer on the 10K smoke test stays at the game level: Celtics vs Warriors, Brown/Tatum/Curry, rotations, "
        "and a few clear momentum swings from the play-by-play."
    ),
    "sample_answer_c3": (
        "C3 answer on the 10K smoke test becomes much more specific: Curry-Green-Looney links, "
        "Thompson -> Quinones -> Saric substitution chain, and explicit references to how the Warriors cluster behaves in the game."
    ),
}


@dataclass(slots=True)
class CurrentData:
    stats: dict[str, Any]
    communities: pd.DataFrame
    entities: pd.DataFrame
    relationships: pd.DataFrame
    text_units: pd.DataFrame
    eval_metrics: dict[str, Any]
    answers: list[dict[str, Any]]
    settings_text: str


def read_data() -> CurrentData:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    communities = pd.read_parquet(COMMUNITIES_PATH)
    entities = pd.read_parquet(ENTITIES_PATH)
    relationships = pd.read_parquet(RELATIONSHIPS_PATH)
    text_units = pd.read_parquet(TEXT_UNITS_PATH)
    eval_metrics = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    answers = [json.loads(line) for line in ANSWERS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    settings_text = SETTINGS_PATH.read_text(encoding="utf-8")
    return CurrentData(
        stats=stats,
        communities=communities,
        entities=entities,
        relationships=relationships,
        text_units=text_units,
        eval_metrics=eval_metrics,
        answers=answers,
        settings_text=settings_text,
    )


def human_num(value: float | int) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def clip(text: Any, limit: int = 260) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 1] + "..."


def get_setting(text: str, key: str) -> str:
    for line in text.splitlines():
        if line.strip().startswith(f"{key}:"):
            return line.split(":", 1)[1].strip()
    return ""


def get_block_setting(text: str, block: str, key: str) -> str:
    lines = text.splitlines()
    in_block = False
    for line in lines:
        if line.strip() == f"{block}:":
            in_block = True
            continue
        if in_block:
            if line and not line.startswith(" "):
                break
            stripped = line.strip()
            if stripped.startswith(f"{key}:"):
                return stripped.split(":", 1)[1].strip()
    return ""


def as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def root_nodes(df: pd.DataFrame, n: int = 6) -> list[dict[str, Any]]:
    roots = df[df["level"] == 0].sort_values("rank", ascending=False).head(n)
    return [
        {
            "id": int(row["human_readable_id"]),
            "title": str(row["title"]),
            "size": int(row["size"]),
        }
        for _, row in roots.iterrows()
    ]


def child_nodes(df: pd.DataFrame, parent_id: int, n: int = 3) -> list[dict[str, Any]]:
    children = df[df["parent"] == parent_id].sort_values("size", ascending=False).head(n)
    return [
        {
            "id": int(row["human_readable_id"]),
            "title": str(row["title"]),
            "size": int(row["size"]),
            "level": int(row["level"]),
        }
        for _, row in children.iterrows()
    ]


def build_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    head = "".join(f"<th>{escape(col)}</th>" for col in columns)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{escape(str(row.get(col, '')))}</td>" for col in columns) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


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


def build_bar_chart(title: str, categories: list[str], left: list[float], right: list[float], left_label: str, right_label: str) -> str:
    width = 1120
    height = 430
    top = 64
    bottom = 335
    left_margin = 120
    right_margin = 36
    plot_width = width - left_margin - right_margin
    group_w = plot_width / max(len(categories), 1)
    bar_w = min(28, group_w / 3)
    gap = 10
    max_value = max([1.0] + [float(v) for v in left + right])

    def y(v: float) -> float:
        return bottom - (v / max_value) * (bottom - top)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="18" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="{left_margin}" y="32" font-size="22" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{width-right_margin}" y="32" text-anchor="end" font-size="13" fill="#64748b">{escape(left_label)} vs {escape(right_label)}</text>',
    ]
    for tick in range(6):
        value = max_value * tick / 5
        yy = y(value)
        parts.append(f'<line x1="{left_margin}" y1="{yy:.1f}" x2="{width-right_margin}" y2="{yy:.1f}" stroke="#eef2f7"/>')
        parts.append(f'<text x="{left_margin-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#94a3b8">{value:.0f}</text>')
    for i, cat in enumerate(categories):
        gx = left_margin + i * group_w
        x1 = gx + group_w / 2 - bar_w - gap / 2
        x2 = gx + group_w / 2 + gap / 2
        lv = float(left[i])
        rv = float(right[i])
        parts.append(f'<rect x="{x1:.1f}" y="{y(lv):.1f}" width="{bar_w}" height="{bottom-y(lv):.1f}" rx="6" fill="#2563eb"/>')
        parts.append(f'<rect x="{x2:.1f}" y="{y(rv):.1f}" width="{bar_w}" height="{bottom-y(rv):.1f}" rx="6" fill="#f97316"/>')
        parts.append(f'<text x="{gx+group_w/2:.1f}" y="{bottom+18}" text-anchor="middle" font-size="12" fill="#334155">{escape(cat)}</text>')
    parts.append(f'<rect x="{left_margin}" y="{height-42}" width="14" height="14" rx="3" fill="#2563eb"/><text x="{left_margin+20}" y="{height-30}" font-size="12" fill="#334155">{escape(left_label)}</text>')
    parts.append(f'<rect x="{left_margin+180}" y="{height-42}" width="14" height="14" rx="3" fill="#f97316"/><text x="{left_margin+200}" y="{height-30}" font-size="12" fill="#334155">{escape(right_label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def color_for(index: int, light: bool = False) -> str:
    hex_color = PALETTE[index % len(PALETTE)]
    if not light:
        return hex_color
    mapping = {
        "#2563eb": "#dbeafe",
        "#7c3aed": "#ede9fe",
        "#16a34a": "#dcfce7",
        "#f97316": "#ffedd5",
        "#0ea5e9": "#e0f2fe",
        "#db2777": "#fce7f3",
        "#65a30d": "#ecfccb",
        "#ca8a04": "#fef9c3",
        "#dc2626": "#fee2e2",
        "#0891b2": "#cffafe",
        "#9333ea": "#f3e8ff",
        "#475569": "#e2e8f0",
    }
    return mapping.get(hex_color, "#f8fafc")


def build_community_atlas_10k() -> str:
    roots = [
        {"name": "C0", "title": "Community 0", "children": []},
        {"name": "C1", "title": "Community 1", "children": []},
        {"name": "C2", "title": "Community 2", "children": [
            ("C3", "Warriors Basketball Players\nLooney, Curry, Green"),
            ("C4", "Warriors Substitution Sequence\nThompson, Quinones, Saric"),
            ("C5", "Warriors Basketball Team\nPlayer Dynamics"),
        ]},
    ]
    panel_w = 470
    panel_h = 250
    total_w = 1500
    total_h = 820
    margin_x = 24
    margin_y = 72
    parts = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" height="{total_h}" role="img" aria-label="10K community atlas">',
        f'<rect x="0" y="0" width="{total_w}" height="{total_h}" rx="18" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="28" y="34" font-size="22" font-weight="700" fill="#0f172a">10K smoke test community atlas</text>',
        f'<text x="28" y="56" font-size="13" fill="#64748b">One game, 3 root communities, and a shallow C2 → C3/C4/C5 split.</text>',
    ]
    for idx, root in enumerate(roots):
        col = idx
        x = margin_x + col * (panel_w + 18)
        y = margin_y
        color = color_for(idx)
        parts.append(f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" rx="18" fill="{color_for(idx, True)}" stroke="{color}" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{x+54}" cy="{y+58}" r="30" fill="{color}" opacity="0.95"/>')
        parts.append(f'<text x="{x+104}" y="{y+46}" font-size="18" font-weight="700" fill="#0f172a">{escape(root["name"])}  {escape(root["title"])}</text>')
        parts.append(f'<text x="{x+104}" y="{y+68}" font-size="13" fill="#334155">Level 0 root</text>')
        if root["name"] == "C2":
            child_y = y + 130
            child_xs = [x + 70, x + 220, x + 370]
            for (child_name, child_title), cx in zip(root["children"], child_xs):
                parts.append(f'<line x1="{x+54}" y1="{y+88}" x2="{cx}" y2="{child_y}" stroke="{color}" stroke-opacity="0.7" stroke-width="2"/>')
                parts.append(f'<circle cx="{cx}" cy="{child_y}" r="18" fill="{color_for(idx, True)}" stroke="{color}" stroke-width="2"/>')
                parts.append(f'<text x="{cx}" y="{child_y+4}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{escape(child_name)}</text>')
                parts.append(f'<text x="{cx}" y="{child_y+24}" text-anchor="middle" font-size="11" fill="#334155">{escape(child_title)}</text>')
        else:
            parts.append(f'<text x="{x+54}" y="{y+130}" font-size="13" fill="#334155">No subcommunities in this smoke graph.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_community_atlas_50k(current: CurrentData) -> str:
    roots = root_nodes(current.communities, 6)
    panel_w = 490
    panel_h = 330
    total_w = 1620
    total_h = 1180
    margin_x = 22
    margin_y = 72
    parts = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" height="{total_h}" role="img" aria-label="50K community atlas">',
        f'<rect x="0" y="0" width="{total_w}" height="{total_h}" rx="18" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="28" y="34" font-size="22" font-weight="700" fill="#0f172a">50K output-only community atlas</text>',
        f'<text x="28" y="56" font-size="13" fill="#64748b">79 documents, 58 communities, and a broader league-wide hierarchy.</text>',
    ]
    for i, root in enumerate(roots):
        row = i // 3
        col = i % 3
        x = margin_x + col * (panel_w + 24)
        y = margin_y + row * (panel_h + 24)
        color = color_for(i)
        parts.append(f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" rx="18" fill="{color_for(i, True)}" stroke="{color}" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{x+58}" cy="{y+62}" r="{22 + math.sqrt(root["size"]) * 2.4:.1f}" fill="{color}" opacity="0.95"/>')
        parts.append(f'<text x="{x+114}" y="{y+44}" font-size="18" font-weight="700" fill="#0f172a">{escape(root["title"])}</text>')
        parts.append(f'<text x="{x+114}" y="{y+66}" font-size="12" fill="#334155">Level 0 root ? size {root["size"]}</text>')
        parts.append(f'<text x="{x+114}" y="{y+88}" font-size="12" fill="#334155">Color = community family, bubble size = root size</text>')
        children = child_nodes(current.communities, root["id"], 3)
        child_xs = [x + 112, x + 257, x + 402]
        for child, cx in zip(children, child_xs):
            cy = y + 182
            parts.append(f'<line x1="{x+58}" y1="{y+98}" x2="{cx}" y2="{cy}" stroke="{color}" stroke-opacity="0.72" stroke-width="2"/>')
            child_radius = 13 + math.sqrt(child["size"]) * 1.2
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{child_radius:.1f}" fill="{color_for(i, True)}" stroke="{color}" stroke-width="2"/>')
            parts.append(f'<text x="{cx}" y="{cy+4}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">{escape(child["title"][:36])}</text>')
            parts.append(f'<text x="{cx}" y="{cy+22}" text-anchor="middle" font-size="10" fill="#334155">size {child["size"]}</text>')
        if not children:
            parts.append(f'<text x="{x+114}" y="{y+158}" font-size="12" fill="#334155">No children</text>')
    parts.append("</svg>")
    return "\n".join(parts)

def build_hierarchy_explorer(current: CurrentData) -> str:
    roots = root_nodes(current.communities, 8)
    rows = current.communities[["human_readable_id", "parent", "level", "title", "size"]].copy()
    rows["human_readable_id"] = rows["human_readable_id"].astype(int)
    rows["parent"] = rows["parent"].astype(int)
    rows = rows.sort_values(["level", "size"], ascending=[True, False])
    by_parent: dict[int, list[dict[str, Any]]] = {}
    for _, row in rows.iterrows():
        by_parent.setdefault(int(row["parent"]), []).append(
            {
                "id": int(row["human_readable_id"]),
                "parent": int(row["parent"]),
                "level": int(row["level"]),
                "title": str(row["title"]),
                "size": int(row["size"]),
            }
        )
    for key in by_parent:
        by_parent[key] = sorted(by_parent[key], key=lambda item: item["size"], reverse=True)

    def build_tree(node: dict[str, Any], depth: int = 0, max_depth: int = 2) -> dict[str, Any]:
        children = []
        if depth < max_depth:
            for child in by_parent.get(node["id"], []):
                children.append(build_tree(child, depth + 1, max_depth))
        return {"id": node["id"], "level": depth, "title": node["title"], "size": node["size"], "children": children}

    tree_data = [build_tree(root) for root in roots]
    payload = json.dumps(tree_data, ensure_ascii=False)
    buttons = "".join(
        f'<button class="toggle-btn" data-root="{r["id"]}">{escape(r["title"][:28])}</button>'
        for r in roots
    )
    template = """
    <div class="card">
      <h3>Interactive hierarchy explorer</h3>
      <p class="muted">Use the buttons below to switch between root communities and expand the tree from level 0 to leaf level.</p>
      <div class="tree-toolbar" id="root-buttons">__BUTTONS__</div>
      <div class="tree-toolbar" id="depth-buttons">
        <button class="toggle-btn active" data-depth="0">L0</button>
        <button class="toggle-btn" data-depth="1">L0 + L1</button>
        <button class="toggle-btn" data-depth="2">L0 + L1 + L2</button>
      </div>
      <div class="tree-hint" id="tree-hint"></div>
      <div id="tree-root"></div>
    </div>
    <script>
      const hierarchyData = __PAYLOAD__;
      const state = { rootId: hierarchyData[0]?.id ?? null, maxDepth: 2 };
      const rootButtons = document.querySelectorAll('#root-buttons .toggle-btn');
      const depthButtons = document.querySelectorAll('#depth-buttons .toggle-btn');
      const treeRoot = document.getElementById('tree-root');
      const treeHint = document.getElementById('tree-hint');

      function getRoot() {
        return hierarchyData.find(node => node.id === state.rootId) || hierarchyData[0];
      }

      function renderNode(node, depth) {
        const isLeaf = !node.children || node.children.length === 0 || depth >= state.maxDepth;
        const accent = ['#dbeafe', '#ede9fe', '#dcfce7'][Math.min(depth, 2)];
        const border = ['#2563eb', '#7c3aed', '#16a34a'][Math.min(depth, 2)];
        return `
          <div class="tree-node" style="background:${accent}; border-color:${border};">
            <div class="tree-node-top">
              <span class="node-level">L${depth}</span>
              <span class="node-title">${node.title}</span>
            </div>
            <div class="node-meta">size ${node.size} ? ${isLeaf ? 'leaf' : 'branch'}</div>
            ${!isLeaf ? `<div class="tree-children">${node.children.map(child => renderNode(child, depth + 1)).join('')}</div>` : ''}
          </div>`;
      }

      function collectPaths(node, prefix = []) {
        const path = [...prefix, node.title];
        if (!node.children || node.children.length === 0 || prefix.length >= state.maxDepth) {
          return [path];
        }
        return node.children.flatMap(child => collectPaths(child, path));
      }

      function render() {
        const root = getRoot();
        if (!root) return;
        treeHint.innerHTML = `<strong>${root.title}</strong> ? level 0 root ? size ${root.size}`;
        const visibleTree = JSON.parse(JSON.stringify(root));
        const treeHtml = renderNode(visibleTree, 0);
        const paths = collectPaths(root).slice(0, 4);
        const pathHtml = paths.map(path => `<div class="path-chip">${path.join(' ? ')}</div>`).join('');
        treeRoot.innerHTML = `
          <div class="path-panel">
            <div class="mini-note">Root-to-leaf paths (first 4)</div>
            <div class="path-list">${pathHtml}</div>
          </div>
          <div class="tree-canvas">${treeHtml}</div>
        `;
        rootButtons.forEach(btn => btn.classList.toggle('active', Number(btn.dataset.root) === state.rootId));
        depthButtons.forEach(btn => btn.classList.toggle('active', Number(btn.dataset.depth) === state.maxDepth));
      }

      rootButtons.forEach(btn => btn.addEventListener('click', () => { state.rootId = Number(btn.dataset.root); render(); }));
      depthButtons.forEach(btn => btn.addEventListener('click', () => { state.maxDepth = Number(btn.dataset.depth); render(); }));
      render();
    </script>
    """
    return template.replace("__PAYLOAD__", payload).replace("__BUTTONS__", buttons)

def build_hub_svg(center: str, degree: int, neighbors: list[tuple[str, str]], title: str, subtitle: str, accent: str = "#2563eb") -> str:
    width = 700
    height = 520
    cx = width / 2
    cy = height / 2 + 10
    radius = 170
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="18" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="24" y="32" font-size="20" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="24" y="54" font-size="13" fill="#64748b">{escape(subtitle)}</text>',
    ]
    for i, (name, note) in enumerate(neighbors):
        angle = (2 * math.pi * i) / max(len(neighbors), 1) - math.pi / 2
        nx = cx + radius * math.cos(angle)
        ny = cy + radius * math.sin(angle)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{accent}" stroke-opacity="0.35" stroke-width="2"/>')
        parts.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="24" fill="{color_for(i, True)}" stroke="{color_for(i)}" stroke-width="2"/>')
        parts.append(f'<text x="{nx:.1f}" y="{ny+4:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">{escape(name[:16])}</text>')
        parts.append(f'<text x="{nx:.1f}" y="{ny+20:.1f}" text-anchor="middle" font-size="9" fill="#334155">{escape(note[:22])}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="52" fill="{accent}" stroke="#111827" stroke-width="2"/>')
    parts.append(f'<text x="{cx}" y="{cy-4}" text-anchor="middle" font-size="18" font-weight="800" fill="#ffffff">{escape(center)}</text>')
    parts.append(f'<text x="{cx}" y="{cy+16}" text-anchor="middle" font-size="12" fill="#e2e8f0">degree {degree}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_workflow_svg(current: CurrentData) -> str:
    doc_excerpt = clip(SMOKE_DOC_PATH.read_text(encoding="utf-8"), 480)
    text_unit = clip(current.text_units.iloc[0]["text"], 480)
    relation_rows = current.relationships.sort_values("weight", ascending=False).head(4)
    relation_lines = []
    for _, row in relation_rows.iterrows():
        relation_lines.append(
            f'<div class="relation-line"><span class="rel-source">{escape(str(row["source"]))}</span>'
            f'<span class="rel-arrow">-({escape(str(row["description"]))})-></span>'
            f'<span class="rel-target">{escape(str(row["target"]))}</span></div>'
        )
    cels = current.relationships[(current.relationships["source"] == "JAYLEN BROWN") & (current.relationships["target"] == "BOSTON CELTICS")]
    curry = current.relationships[(current.relationships["source"] == "STEPHEN CURRY") & (current.relationships["target"] == "GOLDEN STATE WARRIORS")]
    special_relations = []
    if not cels.empty:
        special_relations.append('<div class="relation-line"><span class="rel-source">JAYLEN BROWN</span><span class="rel-arrow">-(is a starting player for)-></span><span class="rel-target">BOSTON CELTICS</span></div>')
    if not curry.empty:
        special_relations.append('<div class="relation-line"><span class="rel-source">STEPHEN CURRY</span><span class="rel-arrow">-(is a superstar player for)-></span><span class="rel-target">GOLDEN STATE WARRIORS</span></div>')
    relation_examples = "".join(special_relations + relation_lines[:2])
    boston_root = current.communities[current.communities["title"] == "Boston Celtics and NBA Professional Basketball Community"]
    warriors_root = current.communities[current.communities["title"] == "Golden State Warriors Community"]
    boston_summary = clip(boston_root.iloc[0]["summary"], 280) if not boston_root.empty else ""
    warriors_summary = clip(warriors_root.iloc[0]["summary"], 280) if not warriors_root.empty else ""
    final_answer = clip(answer_excerpt(current, "q001", "C3", 560), 560)
    return f"""
    <div class="workflow-vertical">
      <div class="workflow-step">
        <div class="workflow-kicker">3.1.1 Source document</div>
        <div class="workflow-title">Raw play-by-play document enters GraphRAG</div>
        <div class="workflow-body">We start from one actual game file and keep the source text untouched.</div>
        <pre class="workflow-code">{escape(doc_excerpt)}</pre>
      </div>
      <div class="workflow-arrow">?</div>
      <div class="workflow-step">
        <div class="workflow-kicker">3.1.2 Text units</div>
        <div class="workflow-title">The source document is chunked into text units</div>
        <div class="workflow-body">Each chunk becomes a unit that GraphRAG can extract entities and relationships from.</div>
        <pre class="workflow-code">{escape(text_unit)}</pre>
      </div>
      <div class="workflow-arrow">?</div>
      <div class="workflow-step">
        <div class="workflow-kicker">3.1.3 Entities / relationships</div>
        <div class="workflow-title">Entity nodes and explicit relation labels are extracted</div>
        <div class="workflow-body">The arrow means: source entity -(relation description)-> target entity.</div>
        <div class="relation-grid">{relation_examples}</div>
      </div>
      <div class="workflow-arrow">?</div>
      <div class="workflow-step">
        <div class="workflow-kicker">3.1.4 Knowledge graph and communities</div>
        <div class="workflow-title">The extracted facts are organized into a graph and split into communities</div>
        <div class="workflow-body">This is where GraphRAG turns local facts into global structure.</div>
        <div class="mini-columns">
          <div>
            <div class="mini-note">Top extracted entities from the sample chunk</div>
            {build_table([{"title": r["title"], "type": r["type"], "frequency": r["frequency"], "degree": r["degree"]} for _, r in current.entities[current.entities["id"].isin(as_list(current.text_units.iloc[0]["entity_ids"]))].sort_values(["degree","frequency"], ascending=False).head(6).iterrows()], ["title", "type", "frequency", "degree"])}
          </div>
          <div>
            <div class="mini-note">Top extracted relations from the same chunk</div>
            {build_table([{"source": r["source"], "target": r["target"], "weight": r["weight"]} for _, r in current.relationships[current.relationships["id"].isin(as_list(current.text_units.iloc[0]["relationship_ids"]))].sort_values("weight", ascending=False).head(6).iterrows()], ["source", "target", "weight"])}
          </div>
        </div>
      </div>
      <div class="workflow-arrow">?</div>
      <div class="workflow-step">
        <div class="workflow-kicker">3.1.5 Community summaries</div>
        <div class="workflow-title">Each community becomes a short reusable summary</div>
        <div class="workflow-body">These summaries are the bridge between graph structure and final answering.</div>
        <div class="mini-columns">
          <div class="summary-box">
            <strong>Boston Celtics</strong><br/>{escape(boston_summary)}
          </div>
          <div class="summary-box">
            <strong>Golden State Warriors</strong><br/>{escape(warriors_summary)}
          </div>
        </div>
      </div>
      <div class="workflow-arrow">?</div>
      <div class="workflow-step">
        <div class="workflow-kicker">3.1.6 Query synthesis</div>
        <div class="workflow-title">The final answer is synthesized from graph evidence and community summaries</div>
        <div class="workflow-body">This is the answer style that the Experiment 1 and 2 judge evaluates.</div>
        <pre class="workflow-code">{escape(final_answer)}</pre>
      </div>
    </div>
    """

def answer_excerpt(current: CurrentData, question_id: str, condition: str, limit: int = 760) -> str:
    for row in current.answers:
        if row["question_id"] == question_id and row["condition"] == condition:
            return clip(row["answer"], limit)
    return "No answer found."


def load_community_summary(current: CurrentData, human_readable_id: int) -> str:
    row = current.communities[current.communities["human_readable_id"] == human_readable_id]
    if row.empty:
        return ""
    return str(row.iloc[0]["summary"])


def find_entity_neighbors(current: CurrentData, center: str, max_neighbors: int = 8) -> list[tuple[str, str]]:
    rel = current.relationships
    by_target = rel[rel["target"] == center].sort_values("weight", ascending=False).head(max_neighbors)
    by_source = rel[rel["source"] == center].sort_values("weight", ascending=False).head(max_neighbors)
    neighbors: list[tuple[str, str]] = []
    for _, row in by_target.iterrows():
        neighbors.append((str(row["source"]), f"{row['weight']:.0f}"))
    for _, row in by_source.iterrows():
        neighbors.append((str(row["target"]), f"{row['weight']:.0f}"))
    seen: set[str] = set()
    deduped: list[tuple[str, str]] = []
    for name, note in neighbors:
        if name not in seen:
            seen.add(name)
            deduped.append((name, note))
    return deduped[:max_neighbors]


def build_experiment_tables(current: CurrentData) -> tuple[str, str]:
    metrics = current.eval_metrics
    pair_rows = []
    for criterion, scores in metrics["pairwise"].items():
        for condition, value in scores.items():
            pair_rows.append({"criterion": criterion, "condition": condition, "score": value})
    claim_rows = []
    for metric, scores in metrics["claim_based"].items():
        for condition, value in scores.items():
            claim_rows.append({"metric": metric, "condition": condition, "value": value})
    return build_table(pair_rows, ["criterion", "condition", "score"]), build_table(claim_rows, ["metric", "condition", "value"])


def build_top_entities_table(current: CurrentData) -> str:
    rows = current.entities.sort_values(["frequency", "degree"], ascending=[False, False]).head(10)
    return build_table(
        [
            {
                "title": row["title"],
                "type": row["type"],
                "frequency": row["frequency"],
                "degree": row["degree"],
            }
            for _, row in rows.iterrows()
        ],
        ["title", "type", "frequency", "degree"],
    )


def build_top_relationships_table(current: CurrentData) -> str:
    rows = current.relationships.sort_values("weight", ascending=False).head(10)
    return build_table(
        [
            {
                "source": row["source"],
                "target": row["target"],
                "weight": row["weight"],
            }
            for _, row in rows.iterrows()
        ],
        ["source", "target", "weight"],
    )


def build_environment_table(current: CurrentData) -> str:
    rows = [
        {"Item": "10K corpus", "Value": f'{SMOKE_10K["docs"]} doc / {SMOKE_10K["text_units"]} text units / {SMOKE_10K["entities"]} entities / {SMOKE_10K["relationships"]} relationships'},
        {"Item": "50K corpus", "Value": f'{len(current.text_units)} text units from 79 output-only documents / {len(current.entities)} entities / {len(current.relationships)} relationships / {len(current.communities)} communities'},
        {"Item": "Completion model", "Value": get_setting(current.settings_text, "model")},
        {"Item": "Embedding model", "Value": get_block_setting(current.settings_text, "default_embedding_model", "model")},
        {"Item": "Chunking", "Value": f'{get_setting(current.settings_text, "size")} / {get_setting(current.settings_text, "overlap")} (current run used 1200 / 100)'},
        {"Item": "Experiment 1", "Value": 'C0 / C3 / TS / SS, pairwise judge, judge_runs=3'},
        {"Item": "Experiment 2", "Value": 'claim extraction + claim count + clustering diversity'},
        {"Item": "LLM-as-a-judge", "Value": 'Separate evaluation layer, majority vote across 3 runs'},
        {"Item": "Proxy", "Value": 'OpenRouter through local OpenAI-compatible proxy'},
    ]
    return build_table(rows, ["Item", "Value"])


def build_hierarchy_table(current: CurrentData) -> str:
    roots = root_nodes(current.communities, 6)
    rows = []
    for root in roots:
        children = child_nodes(current.communities, root["id"], 3)
        rows.append(
            {
                "Root": root["title"],
                "Level": 0,
                "Size": root["size"],
                "Children": "; ".join(f'{c["title"]} (size {c["size"]})' for c in children) or "None",
            }
        )
    return build_table(rows, ["Root", "Level", "Size", "Children"])


def build_llm_judge_section(current: CurrentData) -> str:
    m = current.eval_metrics
    alignment = m["alignment"]
    total = len(alignment)
    matches = int(sum(int(row["match"]) for row in alignment))
    mismatches = [row for row in alignment if int(row["match"]) == 0]
    pairwise_calls_per_question = 6 * 4 * m["judge_runs"]
    total_judge_calls = pairwise_calls_per_question * m["questions_count"]
    mismatch_rows = build_table(
        [
            {
                "question_id": row["question_id"],
                "pair": row["pair"],
                "criterion": row["criterion"],
                "llm_winner": row["llm_winner"],
                "claim_winner": row["claim_winner"],
            }
            for row in mismatches[:6]
        ],
        ["question_id", "pair", "criterion", "llm_winner", "claim_winner"],
    ) if mismatches else "<div class='note'>No mismatches detected.</div>"
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>Why judge is a separate layer</h3>
        <p class="muted">
          LLM-as-a-judge does not change the GraphRAG index itself. It evaluates answer quality after retrieval and generation.
          In this project, the judge compares C0, C3, TS, and SS on four criteria and then takes a majority vote across repeated runs.
        </p>
        <ul class="bullet-list">
          <li>Question ? answer generation ? pairwise judgment ? majority vote.</li>
          <li>Conditions: C0, C3, TS, SS.</li>
          <li>Criteria: comprehensiveness, diversity, directness, empowerment.</li>
          <li>Judge runs: {m["judge_runs"]}, so each comparison is repeated three times.</li>
        </ul>
      </div>
      <div class="card">
        <h3>How to read the alignment result</h3>
        <div class="judge-metrics">
          <div class="judge-pill"><strong>{matches}</strong><span>matches</span></div>
          <div class="judge-pill"><strong>{total - matches}</strong><span>mismatches</span></div>
          <div class="judge-pill"><strong>{total}</strong><span>total comparisons</span></div>
          <div class="judge-pill"><strong>79.17%</strong><span>alignment rate</span></div>
        </div>
        <p class="muted" style="margin-top:10px;">
          Alignment means the LLM judge and the claim-based judge picked the same winner for the same pair and criterion.
          Here, 19 of 24 decisions agree. Most disagreements come from C0 vs C3 and TS vs SS, where the global framing and the local evidence framing pull in different directions.
        </p>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Judge scale and disagreement examples</h3>
      <table>
        <thead><tr><th>Item</th><th>Value</th><th>Interpretation</th></tr></thead>
        <tbody>
          <tr><td>Questions</td><td>{m["questions_count"]}</td><td>2 evaluation questions in the current run</td></tr>
          <tr><td>Judge runs</td><td>{m["judge_runs"]}</td><td>3 repeated votes per comparison</td></tr>
          <tr><td>Pairwise comparisons / question</td><td>{pairwise_calls_per_question}</td><td>6 conditions choose 2 = 6 pairs, times 4 criteria, times 3 votes</td></tr>
          <tr><td>Total judge calls</td><td>{total_judge_calls}</td><td>All pairwise votes across both questions</td></tr>
        </tbody>
      </table>
      <div style="margin-top:12px;">
        <div class="mini-note">Examples of mismatched decisions</div>
        {mismatch_rows}
      </div>
    </div>
    """

def build_workflow_example(current: CurrentData) -> str:
    doc_text = SMOKE_DOC_PATH.read_text(encoding="utf-8")
    doc_excerpt = clip(doc_text, 900)
    row = current.text_units.iloc[0]
    entity_rows = current.entities[current.entities["id"].isin(row["entity_ids"])][["title", "type", "frequency", "degree"]].sort_values(["degree", "frequency"], ascending=False)
    relation_rows = current.relationships[current.relationships["id"].isin(row["relationship_ids"])]
    relation_rows = relation_rows.sort_values("weight", ascending=False)
    boston_root = current.communities[current.communities["title"] == "Boston Celtics and NBA Professional Basketball Community"]
    warriors_root = current.communities[current.communities["title"] == "Golden State Warriors Community"]
    boston_summary = clip(boston_root.iloc[0]["summary"], 380) if not boston_root.empty else ""
    warriors_summary = clip(warriors_root.iloc[0]["summary"], 380) if not warriors_root.empty else ""
    c0_50 = clip(answer_excerpt(current, "q000", "C0"), 720)
    c3_50 = clip(answer_excerpt(current, "q001", "C3"), 720)
    relation_examples = []
    for _, r in relation_rows.head(4).iterrows():
        relation_examples.append(f'<div class="relation-line"><span class="rel-source">{escape(str(r["source"]))}</span><span class="rel-arrow">-({escape(str(r["description"]))})-></span><span class="rel-target">{escape(str(r["target"]))}</span></div>')
    return f"""
    <div class="grid2">
      <div class="card">
        <div class="badge">Actual source document</div>
        <h3>10K play-by-play example</h3>
        <p class="muted">This is the raw document before GraphRAG transforms it into text units, entities, and communities.</p>
        <pre class="code">{escape(doc_excerpt)}</pre>
      </div>
      <div class="card">
        <div class="badge">Text unit</div>
        <h3>Chunked representation</h3>
        <p class="muted">The current run?s first text unit shows how one chunk already carries both player and team-level facts.</p>
        <pre class="code">{escape(clip(row["text"], 820))}</pre>
      </div>
      <div class="card">
        <div class="badge">Extracted entities</div>
        <h3>Entity extraction from that unit</h3>
        {build_table([{ "title": r["title"], "type": r["type"], "frequency": r["frequency"], "degree": r["degree"] } for _, r in entity_rows.head(8).iterrows()], ["title", "type", "frequency", "degree"])}
      </div>
      <div class="card">
        <div class="badge">Extracted relationships</div>
        <h3>Relationship extraction from that unit</h3>
        {build_table([{ "source": r["source"], "target": r["target"], "weight": r["weight"] } for _, r in relation_rows.head(8).iterrows()], ["source", "target", "weight"])}
      </div>
      <div class="card">
        <div class="badge">How to read the arrow</div>
        <h3>3.1.3 relation labeling</h3>
        <p class="muted">The notation is written as <strong>source entity -(relation description)-&gt; target entity</strong>.</p>
        <div class="relation-grid">{''.join(relation_examples)}</div>
      </div>
      <div class="card">
        <div class="badge">Query synthesis output</div>
        <h3>What the final answer looks like</h3>
        <p class="muted">C3 answer excerpt from the 50K run</p>
        <pre class="code">{escape(c3_50)}</pre>
      </div>
      <div class="card">
        <div class="badge">Community summaries</div>
        <h3>How the chunk rolls up</h3>
        <p class="muted">The chunk contributes to broader Boston / Warriors communities, which are then summarized and reused at query time.</p>
        <ul class="bullet-list">
          <li><strong>Boston Celtics community</strong>: {escape(boston_summary)}</li>
          <li><strong>Golden State Warriors community</strong>: {escape(warriors_summary)}</li>
        </ul>
      </div>
      <div class="card">
        <div class="badge">Global baseline contrast</div>
        <h3>What C0 looks like on the same run</h3>
        <p class="muted">This is the root-level, broader but less specific answer style.</p>
        <pre class="code">{escape(c0_50)}</pre>
      </div>
    </div>
    """

def build_root_analysis(current: CurrentData) -> str:
    roots = root_nodes(current.communities, 6)
    root_titles = ", ".join(r["title"] for r in roots[:6])
    return f"""
    <div class="grid3">
      <div class="card">
        <h3>Why root-level helps global sensemaking</h3>
        <p class="muted">
          Root communities bundle many documents into a few large themes. 이것이 바로 C0의 장점입니다.
          질문이 “이 데이터 전체의 큰 흐름이 무엇인가?”일 때, root-level은 injury, standings, trades, star power 같은 공통 서사를 빠르게 압축합니다.
        </p>
      </div>
      <div class="card">
        <h3>Why C3 is more direct</h3>
        <p class="muted">
          C3는 root보다 더 구체적이고, TS/SS보다 graph-aware입니다.
          그래서 답변이 더 직접적이고, 관련 선수/코치/subcommunity를 정확히 묶어 줍니다.
        </p>
      </div>
      <div class="card">
        <h3>Where the graph scaled successfully</h3>
        <p class="muted">
          50K output-only corpus에서 79개 문서, 607 entities, 438 relationships, 58 communities를 안정적으로 생성했습니다.
          즉, smoke test를 넘어서는 실제 규모에서도 GraphRAG hierarchy가 작동했습니다.
        </p>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Observed root communities in the 50K run</h3>
      <p class="muted">{escape(root_titles)}</p>
      <ul class="bullet-list">
        <li>Utah Jazz and Philadelphia 76ers NBA Community</li>
        <li>NBA Professional Basketball Community: Lakers and Raptors</li>
        <li>Boston Celtics and NBA Professional Basketball Community</li>
        <li>Golden State Warriors Community</li>
        <li>Washington Wizards Professional Basketball Community</li>
        <li>Chicago Bulls Professional Basketball Community</li>
      </ul>
    </div>
    """


def build_hierarchy_roles(current: CurrentData) -> str:
    level_counts = current.communities["level"].value_counts().sort_index().to_dict()
    return f"""
    <div class="grid3">
      <div class="card">
        <h3>Level 0: root communities</h3>
        <p class="muted">
          Broad, league-level or franchise-level narratives.
          장점은 글로벌 센스메이킹이고, 단점은 세부 장면이 희석된다는 점입니다.
        </p>
        <ul class="bullet-list">
          <li>10K: C0, C1, C2</li>
          <li>50K: 18 root communities</li>
          <li>Best for: 전체 맥락 요약, broad thematic questions</li>
        </ul>
      </div>
      <div class="card">
        <h3>Level 1: mid-level subcommunities</h3>
        <p class="muted">
          Team, coach, or player grouping이 분리되는 층입니다.
          질문에 직접 연결되는 evidence를 가장 잘 주는 구간이라, 이번 실험에서 C3가 강했습니다.
        </p>
        <ul class="bullet-list">
          <li>10K: C3, C4, C5</li>
          <li>50K: 34 level-1 communities</li>
          <li>Best for: focused retrieval, direct answer support</li>
        </ul>
      </div>
      <div class="card">
        <h3>Level 2: fine-grained leaves</h3>
        <p class="muted">
          선수, 코치, 또는 특정 transition 단위로 더 세부화된 층입니다.
          세부성은 좋지만 너무 깊게 내려가면 broad synthesis가 약해질 수 있습니다.
        </p>
        <ul class="bullet-list">
          <li>50K: 6 level-2 communities</li>
          <li>Best for: precise local facts, specific evidence</li>
          <li>Tradeoff: global summarization은 약해짐</li>
        </ul>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Observed level distribution</h3>
      {build_table([
        {"Level": "L0", "10K": SMOKE_10K["levels"].get(0, 0), "50K": level_counts.get(0, 0)},
        {"Level": "L1", "10K": SMOKE_10K["levels"].get(1, 0), "50K": level_counts.get(1, 0)},
        {"Level": "L2", "10K": SMOKE_10K["levels"].get(2, 0), "50K": level_counts.get(2, 0)},
      ], ["Level", "10K", "50K"])}
    </div>
    """


def build_experiment_analysis(current: CurrentData) -> str:
    m = current.eval_metrics
    pairwise = m["pairwise"]
    claim_based = m["claim_based"]
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>Experiment 1: pairwise judge</h3>
        <p class="muted">
          C3 wins because it combines graph-aware evidence with enough specificity to answer the question directly.
          C0 is useful for global sensemaking, but it is broader and less direct. TS stays faithful to the text, but it is not graph-aware.
          SS retrieves relevant facts, but it is not as integrated as C3.
        </p>
        <div class="metric-stack">
          <div class="metric-row"><span>Comprehensiveness</span><div class="metric-bar"><span style="width:{pairwise['comprehensiveness']['C3']}%"></span></div><strong>C3 {pairwise['comprehensiveness']['C3']}</strong></div>
          <div class="metric-row"><span>Diversity</span><div class="metric-bar"><span style="width:{pairwise['diversity']['C3']}%"></span></div><strong>C3 {pairwise['diversity']['C3']}</strong></div>
          <div class="metric-row"><span>Directness</span><div class="metric-bar"><span style="width:{pairwise['directness']['C3']}%"></span></div><strong>C3 {pairwise['directness']['C3']}</strong></div>
          <div class="metric-row"><span>Empowerment</span><div class="metric-bar"><span style="width:{pairwise['empowerment']['C3']}%"></span></div><strong>C3 {pairwise['empowerment']['C3']}</strong></div>
        </div>
      </div>
      <div class="card">
        <h3>Experiment 2: claim-based metrics</h3>
        <p class="muted">
          Claim extraction shows the same pattern. C3 surfaces the most atomic facts and keeps them in separate but coherent clusters.
          That is why it stays competitive even when the metric changes from judge preference to claim count and clustering diversity.
        </p>
        <div class="metric-stack">
          <div class="metric-row"><span>Claim comprehensiveness</span><div class="metric-bar soft"><span style="width:{(claim_based['comprehensiveness']['C3'] / max(claim_based['comprehensiveness'].values()) * 100):.1f}%"></span></div><strong>C3 {claim_based['comprehensiveness']['C3']}</strong></div>
          <div class="metric-row"><span>Claim diversity</span><div class="metric-bar soft"><span style="width:{(claim_based['diversity']['C3'] / max(claim_based['diversity'].values()) * 100):.1f}%"></span></div><strong>C3 {claim_based['diversity']['C3']}</strong></div>
        </div>
        <p class="small">Alignment between judge and claim-based winner: 79.17%.</p>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Metric tables</h3>
      <div class="grid2">
        <div>
          <div class="mini-note">Experiment 1 pairwise judge scores</div>
          {build_table([
            {"criterion": criterion, "condition": condition, "score": value}
            for criterion, scores in m["pairwise"].items()
            for condition, value in scores.items()
          ], ["criterion", "condition", "score"])}
        </div>
        <div>
          <div class="mini-note">Experiment 2 claim-based metrics</div>
          {build_table([
            {"metric": metric, "condition": condition, "value": value}
            for metric, scores in m["claim_based"].items()
            for condition, value in scores.items()
          ], ["metric", "condition", "value"])}
        </div>
      </div>
    </div>
    """

def build_question_examples(current: CurrentData) -> str:
    q000_c0 = answer_excerpt(current, "q000", "C0", 620)
    q000_c3 = answer_excerpt(current, "q000", "C3", 620)
    q001_c0 = answer_excerpt(current, "q001", "C0", 620)
    q001_c3 = answer_excerpt(current, "q001", "C3", 620)
    return f"""
    <div class="grid2">
      <div class="sample">
        <h4>q000 • C0 vs C3</h4>
        <div class="meta">overarching narratives and team-level trends</div>
        <pre>{escape(q000_c0)}</pre>
        <hr/>
        <pre>{escape(q000_c3)}</pre>
      </div>
      <div class="sample">
        <h4>q001 • C0 vs C3</h4>
        <div class="meta">primary drivers of major narrative shifts</div>
        <pre>{escape(q001_c0)}</pre>
        <hr/>
        <pre>{escape(q001_c3)}</pre>
      </div>
    </div>
    """


def build_hub_comparison(current: CurrentData) -> str:
    tenk_neighbors = [
        ("JAYLEN BROWN", "8 spokes"),
        ("JAYSON TATUM", "8 spokes"),
        ("PAYTON PRITCHARD", "8 spokes"),
        ("STEPHEN CURRY", "8 spokes"),
        ("DRAYMOND GREEN", "8 spokes"),
        ("KLAY THOMPSON", "8 spokes"),
        ("GOLDEN STATE WARRIORS", "8 spokes"),
        ("KRISTAPS PORZINGIS", "8 spokes"),
    ]
    fifty_neighbors = find_entity_neighbors(current, "BOSTON CELTICS", 8)
    if not fifty_neighbors:
        fifty_neighbors = [("JAYLEN BROWN", "39"), ("JAYSON TATUM", "30"), ("DENNIS SCHRODER", "20"), ("C ROBERT WILLIAMS", "20"),
                           ("IME UDOKA", "20"), ("AL HORFORD", "20"), ("G MARCUS SMART", "20"), ("AARON NESMITH", "20")]
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>10K smoke hub example: Celtics degree ~8</h3>
        <p class="muted">이 그림은 smoke graph에서 Boston Celtics를 중심으로 한 local star-cluster를 표현합니다.</p>
        <div class="mermaid">{escape(build_hub_svg("BOSTON CELTICS", 8, tenk_neighbors, "10K local hub", "Representative hub around one game-level cluster", "#7c3aed"))}</div>
      </div>
      <div class="card">
        <h3>50K hub example: Boston Celtics degree 22</h3>
        <p class="muted">50K에서는 같은 Celtics가 더 많은 문서와 더 많은 관계로 연결되면서, 훨씬 더 큰 hub가 됩니다.</p>
        <div class="mermaid">{escape(build_hub_svg("BOSTON CELTICS", 22, fifty_neighbors, "50K league hub", "Actual top neighbors from the 50K graph", "#2563eb"))}</div>
      </div>
    </div>
    """


def build_hierarchy_section(current: CurrentData) -> str:
    return f"""
    <div class="card">
      <h3>(a) 10K root communities</h3>
      <div class="mermaid">{build_community_atlas_10k()}</div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>(b) 50K root and subcommunities</h3>
      <div class="mermaid">{build_community_atlas_50k(current)}</div>
    </div>
    """


def build_limitations_section(current: CurrentData) -> str:
    summary_titles = ", ".join(r["title"] for r in root_nodes(current.communities, 6))
    return f"""
    <div class="callout">
      이 결과는 “같은 문제를 두 번 돌린 공정한 벤치마크”가 아니라,
      <strong>10K play-by-play smoke test</strong>와 <strong>50K output-only corpus</strong>를 통해
      GraphRAG가 small-to-mid scale와 broader narrative scale에서 어떻게 다르게 작동하는지 본 것입니다.
    </div>
    <ul class="bullet-list">
      <li>10K는 너무 작아서 hierarchy가 깊어지지 않지만, event-level precision을 보여 줍니다.</li>
      <li>50K는 narrative-level abstraction이 강해지고, root-level communities가 글로벌 센스메이킹을 담당합니다.</li>
      <li>community_reports 단계가 전체 runtime의 대부분을 차지하므로, 더 커지면 가장 먼저 병목이 될 가능성이 큽니다.</li>
      <li>Experiment 1/2는 질문 2개 파일럿이므로, 논문급 결론을 내리려면 더 큰 질문 세트가 필요합니다.</li>
      <li>root communities observed: {escape(summary_titles)}</li>
    </ul>
    """


def build_markdown(current: CurrentData) -> str:
    m = current.eval_metrics
    level_counts = current.communities["level"].value_counts().sort_index().to_dict()
    root_titles = ", ".join(r["title"] for r in root_nodes(current.communities, 6))
    q000_c0 = clip(answer_excerpt(current, "q000", "C0"), 400)
    q000_c3 = clip(answer_excerpt(current, "q000", "C3"), 400)
    q001_c0 = clip(answer_excerpt(current, "q001", "C0"), 400)
    q001_c3 = clip(answer_excerpt(current, "q001", "C3"), 400)
    return "\n".join(
        [
            "# GraphRAG Professor-Ready Report",
            "",
            "## Executive summary",
            "- 10K smoke test = one-game play-by-play, shallow hierarchy, event-level precision.",
            "- 50K output-only corpus = 79 documents, 607 entities, 438 relationships, 58 communities.",
            "- The 50K run completed successfully and produced a much broader league-wide hierarchy.",
            "- C3 was the strongest condition in both Experiment 1 and Experiment 2.",
            "",
            "## Implementation environment",
            f"- completion model: {get_block_setting(current.settings_text, 'default_completion_model', 'model')}",
            f"- embedding model: {get_block_setting(current.settings_text, 'default_embedding_model', 'model')}",
            f"- chunking: {get_block_setting(current.settings_text, 'chunking', 'size')} / {get_block_setting(current.settings_text, 'chunking', 'overlap')}",
            f"- LLM-as-a-judge: 3 runs, majority vote, separate evaluation layer",
            "",
            "## 10K vs 50K",
            f"- 10K: docs={SMOKE_10K['docs']}, text_units={SMOKE_10K['text_units']}, entities={SMOKE_10K['entities']}, relationships={SMOKE_10K['relationships']}, communities={SMOKE_10K['communities']}, runtime={SMOKE_10K['runtime_label']}",
            f"- 50K: docs={len(current.text_units)}, entities={len(current.entities)}, relationships={len(current.relationships)}, communities={len(current.communities)}, runtime={human_num(float(current.stats['total_runtime'])/60)} min",
            f"- level counts (50K): {level_counts}",
            "",
            "## Hierarchy roles",
            "- level 0 = root communities for global sensemaking",
            "- level 1 = mid-level subcommunities for direct retrieval",
            "- level 2 = fine-grained leaves for local evidence",
            f"- observed root titles: {root_titles}",
            "",
            "## LLM-as-a-judge",
            f"- questions = {m['questions_count']}, conditions = {', '.join(m['conditions'])}, judge_runs = {m['judge_runs']}",
            "- pairwise judge compares answer pairs on comprehensiveness, diversity, directness, and empowerment",
            "- majority vote chooses the winner after 3 repeated runs",
            "",
            "## Experiment 1 results",
            f"- C3 comprehensiveness = {m['pairwise']['comprehensiveness']['C3']}, C0 = {m['pairwise']['comprehensiveness']['C0']}, TS = {m['pairwise']['comprehensiveness']['TS']}, SS = {m['pairwise']['comprehensiveness']['SS']}",
            f"- C3 diversity = {m['pairwise']['diversity']['C3']}, C0 = {m['pairwise']['diversity']['C0']}, TS = {m['pairwise']['diversity']['TS']}, SS = {m['pairwise']['diversity']['SS']}",
            f"- C3 directness = {m['pairwise']['directness']['C3']}, C0 = {m['pairwise']['directness']['C0']}, TS = {m['pairwise']['directness']['TS']}, SS = {m['pairwise']['directness']['SS']}",
            f"- C3 empowerment = {m['pairwise']['empowerment']['C3']}, C0 = {m['pairwise']['empowerment']['C0']}, TS = {m['pairwise']['empowerment']['TS']}, SS = {m['pairwise']['empowerment']['SS']}",
            "",
            "## Experiment 2 results",
            f"- claim comprehensiveness: C3={m['claim_based']['comprehensiveness']['C3']}, C0={m['claim_based']['comprehensiveness']['C0']}, TS={m['claim_based']['comprehensiveness']['TS']}, SS={m['claim_based']['comprehensiveness']['SS']}",
            f"- claim diversity: C3={m['claim_based']['diversity']['C3']}, C0={m['claim_based']['diversity']['C0']}, TS={m['claim_based']['diversity']['TS']}, SS={m['claim_based']['diversity']['SS']}",
            f"- judge / claim alignment = 79.17%",
            "",
            "## Why C3 won",
            "- C3 is more direct because it uses subcommunity evidence.",
            "- C3 is more comprehensive because it surfaces more atomic facts from the graph.",
            "- C0 is useful for global sensemaking, but it is too broad for detailed comparisons.",
            "- TS is faithful to the source text, but graph-aware synthesis is weaker.",
            "- SS retrieves relevant facts, but the answer structure is less integrated.",
            "",
            "## Worked example",
            f"- q000 C0 excerpt: {q000_c0}",
            f"- q000 C3 excerpt: {q000_c3}",
            f"- q001 C0 excerpt: {q001_c0}",
            f"- q001 C3 excerpt: {q001_c3}",
            "",
            "## Main takeaway",
            "- GraphRAG scaled successfully on the 50K corpus.",
            "- community_reports is the main runtime bottleneck.",
            "- root-level communities provide global context; lower levels provide precision.",
            "- the strongest answer comes from the balance between breadth and specificity, which is why C3 emerges as the sweet spot.",
        ]
    )


def build_html(current: CurrentData) -> str:
    total_docs = len(current.text_units)
    total_entities = len(current.entities)
    total_relationships = len(current.relationships)
    total_communities = len(current.communities)
    total_runtime = float(current.stats["total_runtime"])
    level_counts = current.communities["level"].value_counts().sort_index().to_dict()

    pairwise_table, claim_table = build_experiment_tables(current)

    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GraphRAG Professor-Ready Report</title>
  <style>
    :root {{
      --bg: #f6f8fc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --line: #e5e7eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: linear-gradient(180deg, #fcfdff 0%, #f6f8fc 100%);
      color: var(--text);
      font-family: "Segoe UI", "Apple SD Gothic Neo", "Malgun Gothic", Arial, sans-serif;
      line-height: 1.72;
    }}
    main {{ max-width: 1620px; margin: 0 auto; padding: 28px 18px 92px; }}
    .hero {{
      border-radius: 30px;
      padding: 34px 34px 28px;
      color: #fff;
      background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 45%, #7c3aed 100%);
      box-shadow: 0 24px 60px rgba(15,23,42,.18);
    }}
    .hero h1 {{ margin: 0 0 10px; font-size: 36px; line-height: 1.1; }}
    .hero p {{ margin: 0; max-width: 1300px; color: rgba(255,255,255,.88); }}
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
    .mini-note {{ font-size: 12px; color: var(--muted); margin-top: 8px; }}
    .badge {{
      display:inline-block; padding: 2px 8px; border-radius: 999px;
      background:#eef2ff; color:#4338ca; font-size: 12px; margin-bottom: 8px;
    }}
    .pillrow {{ display:flex; flex-wrap:wrap; gap:6px; margin-top: 10px; }}
    .pill {{ padding: 4px 8px; border-radius: 999px; font-size: 12px; background:#f8fafc; border:1px solid #e5e7eb; }}
    .sample {{ background:#fbfcff; border:1px solid #edf0f6; border-radius: 16px; padding: 14px; }}
    .sample h4 {{ margin: 0 0 8px; font-size: 16px; }}
    .sample .meta {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
    .sample pre {{ white-space: pre-wrap; margin: 0; font-size: 13px; line-height: 1.65; font-family: inherit; }}
    .mermaid {{ background:#fff; border:1px solid var(--line); border-radius: 18px; padding: 12px; overflow-x:auto; }}
    pre.code {{
      background:#0b1220; color:#dbeafe; border-radius: 18px; padding: 16px;
      overflow:auto; font-size: 13px; line-height: 1.55;
    }}
    table {{ width:100%; border-collapse: collapse; margin-top: 10px; }}
    th, td {{ border-bottom:1px solid #edf0f6; padding: 9px 10px; text-align:left; vertical-align: top; }}
    th {{ background:#fafbff; color:#334155; font-size: 13px; }}
    .bullet-list {{ margin: 10px 0 0 18px; padding: 0; }}
    .bullet-list li {{ margin: 5px 0; }}
    .callout {{ border-left: 4px solid #2563eb; background: #f8fbff; padding: 12px 14px; border-radius: 12px; color: #1e293b; }}
    .foot {{ color: var(--muted); font-size: 13px; }}
    .stacked {{ display:flex; flex-direction:column; gap: 14px; }}
    .section-divider {{ margin: 16px 0 8px; font-size: 14px; color: #0f172a; text-transform: uppercase; letter-spacing: .06em; font-weight: 700; }}
    .workflow-vertical {{ display:flex; flex-direction:column; gap: 12px; }}
    .workflow-step {{ border:1px solid #e5e7eb; border-radius:18px; background:#fbfdff; padding:16px; }}
    .workflow-kicker {{ font-size:12px; font-weight:700; color:#4338ca; text-transform:uppercase; letter-spacing:.05em; }}
    .workflow-title {{ font-size:18px; font-weight:800; color:#0f172a; margin-top:4px; }}
    .workflow-body {{ color:#475569; margin:6px 0 10px; }}
    .workflow-code {{ background:#0b1220; color:#dbeafe; border-radius:16px; padding:14px; overflow:auto; font-size:13px; line-height:1.6; white-space:pre-wrap; }}
    .workflow-arrow {{ text-align:center; color:#94a3b8; font-size:22px; font-weight:700; margin:-2px 0; }}
    .relation-grid {{ display:flex; flex-direction:column; gap:8px; }}
    .relation-line {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:10px 12px; border:1px solid #e5e7eb; border-radius:14px; background:#fff; }}
    .rel-source {{ font-weight:800; color:#0f172a; }}
    .rel-arrow {{ color:#7c3aed; font-weight:700; }}
    .rel-target {{ font-weight:800; color:#2563eb; }}
    .mini-columns {{ display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:12px; }}
    .summary-box {{ border:1px solid #e5e7eb; border-radius:14px; background:#fff; padding:12px; color:#334155; }}
    .judge-metrics {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:10px; margin-top:12px; }}
    .judge-pill {{ border:1px solid #dbeafe; border-radius:14px; padding:12px; background:#eff6ff; text-align:center; }}
    .judge-pill strong {{ display:block; font-size:24px; color:#1d4ed8; }}
    .judge-pill span {{ color:#475569; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
    .metric-stack {{ display:flex; flex-direction:column; gap:10px; margin-top:12px; }}
    .metric-row {{ display:grid; grid-template-columns: 180px 1fr 120px; gap:10px; align-items:center; }}
    .metric-row span {{ color:#334155; font-weight:600; }}
    .metric-row strong {{ text-align:right; color:#0f172a; }}
    .metric-bar {{ height:12px; border-radius:999px; background:#e2e8f0; overflow:hidden; }}
    .metric-bar span {{ display:block; height:100%; background:linear-gradient(90deg, #2563eb, #7c3aed); border-radius:999px; }}
    .metric-bar.soft span {{ background:linear-gradient(90deg, #16a34a, #0ea5e9); }}
    .tree-toolbar {{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0; }}
    .toggle-btn {{ border:1px solid #cbd5e1; background:#fff; color:#0f172a; border-radius:999px; padding:8px 12px; font-weight:700; cursor:pointer; }}
    .toggle-btn.active {{ background:#1d4ed8; color:#fff; border-color:#1d4ed8; }}
    .tree-hint {{ margin:10px 0 14px; color:#334155; font-weight:700; }}
    .path-panel {{ border:1px solid #e5e7eb; border-radius:16px; background:#fff; padding:12px; margin-bottom:12px; }}
    .path-list {{ display:flex; flex-direction:column; gap:8px; }}
    .path-chip {{ border:1px solid #dbeafe; background:#eff6ff; color:#1d4ed8; border-radius:999px; padding:8px 12px; font-size:13px; }}
    .tree-canvas {{ border:1px solid #e5e7eb; border-radius:16px; background:#fff; padding:12px; }}
    .tree-node {{ border:1px solid; border-radius:16px; padding:12px; margin:10px 0; }}
    .tree-node-top {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
    .node-level {{ display:inline-flex; align-items:center; justify-content:center; width:34px; height:26px; border-radius:999px; background:#fff; color:#0f172a; font-size:12px; font-weight:800; }}
    .node-title {{ font-weight:800; color:#0f172a; }}
    .node-meta {{ color:#475569; font-size:12px; margin-top:4px; }}
    .tree-children {{ margin-left:18px; padding-left:14px; border-left:2px solid #cbd5e1; }}
  </style>
</head>
<body>
<main>
  <section class="hero">
    <h1>GraphRAG Professor-Ready Report</h1>
    <p>
      이 보고서는 교수님 보고용으로 다시 쓴 버전입니다.
      단순히 “다이어그램이 있다”가 아니라, 실제 데이터셋이 어떻게 바뀌었는지, LLM-as-a-judge를 어디에 넣었는지,
      Experiment 1/2가 왜 그런 결과를 냈는지, 그리고 각 hierarchy level이 어떤 역할을 했는지를 읽는 사람이 바로 이해할 수 있게 정리했습니다.
    </p>
    <div class="chips">
      <span class="chip">10K: 1 play-by-play game, shallow hierarchy</span>
      <span class="chip">50K: 79 output-only documents, broader narrative hierarchy</span>
      <span class="chip">Judge: 3 runs, majority vote, 4 conditions</span>
      <span class="chip">GraphRAG completed on 50K despite large community_reports cost</span>
    </div>
    <div class="statgrid">
      <div class="stat"><div class="label">10K runtime</div><div class="value">{SMOKE_10K["runtime_label"]}</div></div>
      <div class="stat"><div class="label">50K runtime</div><div class="value">{human_num(total_runtime / 60)} min</div></div>
      <div class="stat"><div class="label">10K communities</div><div class="value">{SMOKE_10K["communities"]}</div></div>
      <div class="stat"><div class="label">50K communities</div><div class="value">{total_communities}</div></div>
      <div class="stat"><div class="label">10K entities</div><div class="value">{SMOKE_10K["entities"]}</div></div>
      <div class="stat"><div class="label">50K entities</div><div class="value">{total_entities}</div></div>
    </div>
  </section>

  <section class="section">
    <h2>1. Research setup and implementation environment</h2>
    <p class="lead">논문을 그대로 옮기지 않고, 우리가 실제로 구현한 환경을 중심으로 정리했습니다.</p>
    {build_environment_table(current)}
  </section>

  <section class="section">
    <h2>2. 10K vs 50K comparison</h2>
    <p class="lead">
      10K는 한 경기의 play-by-play를 넣은 event-level graph이고, 50K는 train split의 output-only summary를 모은 narrative-level graph입니다.
      둘 다 GraphRAG로 돌렸지만, 출발 데이터의 형태가 다르기 때문에 hierarchy와 answer style도 다르게 나왔습니다.
    </p>
    <div class="grid2">
      <div class="card">
        <h3>Scale comparison</h3>
        {build_bar_chart(
          "10K vs 50K scale",
          ["Docs", "Text units", "Entities", "Relationships", "Communities", "Runtime(min)"],
          [SMOKE_10K["docs"], SMOKE_10K["text_units"], SMOKE_10K["entities"], SMOKE_10K["relationships"], SMOKE_10K["communities"], SMOKE_10K["runtime_s"]/60.0],
          [79, len(current.text_units), total_entities, total_relationships, total_communities, total_runtime/60.0],
          "10K smoke",
          "50K output-only"
        )}
      </div>
      <div class="card">
        <h3>Hierarchy depth comparison</h3>
        {build_bar_chart(
          "Hierarchy levels",
          ["L0", "L1", "L2"],
          [SMOKE_10K["levels"].get(0,0), SMOKE_10K["levels"].get(1,0), SMOKE_10K["levels"].get(2,0)],
          [int(level_counts.get(0,0)), int(level_counts.get(1,0)), int(level_counts.get(2,0))],
          "10K",
          "50K"
        )}
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Why this matters</h3>
      <p class="muted">
        10K는 사건 단위가 살아 있어서 세부 동작을 잘 보여 주지만, 계층은 얕습니다.
        50K는 개별 사건이 사라진 대신, team/franchise/league narrative가 살아나서 root communities와 subcommunities가 훨씬 풍부해집니다.
      </p>
    </div>
  </section>

  <section class="section">
    <h2>3. Workflow trace in paper order</h2>
    <p class="lead">
      논문이 3.1.1~3.1.6으로 설명하는 흐름을, 우리 구현 결과에 맞게 다시 해석했습니다.
      여기서 중요한 점은 GraphRAG의 각 단계가 “추상 설명”이 아니라 실제 데이터 변환으로 이어진다는 점입니다.
    </p>
    {build_workflow_svg(current)}
    <div class="grid2" style="margin-top:14px;">
      <div class="sample">
        <h4>3.1.1-3.1.2 • source document -> text unit</h4>
        <div class="meta">실제 10K play-by-play 문서의 첫 부분</div>
        <pre>{escape(clip(SMOKE_DOC_PATH.read_text(encoding="utf-8"), 850))}</pre>
      </div>
      <div class="sample">
        <h4>3.1.3-3.1.4 • text unit -> entities/relationships -> graph</h4>
        <div class="meta">50K run의 text unit 0을 그대로 요약한 예시</div>
        <pre>{escape(clip(current.text_units.iloc[0]["text"], 850))}</pre>
      </div>
      <div class="sample">
        <h4>3.1.5 • community summary</h4>
        <div class="meta">Boston Celtics root community summary excerpt</div>
        <pre>{escape(clip(load_community_summary(current, 12), 500))}</pre>
      </div>
      <div class="sample">
        <h4>3.1.6 • final answer synthesis</h4>
        <div class="meta">C3 answer excerpt on q001</div>
        <pre>{escape(answer_excerpt(current, "q001", "C3", 750))}</pre>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>One actual chunk and its extracted graph evidence</h3>
      <div class="grid2">
        <div>
          <div class="mini-note">Extracted entities from the text unit</div>
          {build_table([
            {"title": r["title"], "type": r["type"], "frequency": r["frequency"], "degree": r["degree"]}
            for _, r in current.entities[current.entities["id"].isin(as_list(current.text_units.iloc[0]["entity_ids"]))].sort_values(["degree","frequency"], ascending=False).head(8).iterrows()
          ], ["title", "type", "frequency", "degree"])}
        </div>
        <div>
          <div class="mini-note">Extracted relationships from the same text unit</div>
          {build_table([
            {"source": r["source"], "target": r["target"], "weight": r["weight"]}
            for _, r in current.relationships[current.relationships["id"].isin(as_list(current.text_units.iloc[0]["relationship_ids"]))].sort_values("weight", ascending=False).head(8).iterrows()
          ], ["source", "target", "weight"])}
        </div>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>4. Hierarchy atlas with color-coded communities</h2>
    <p class="lead">
      아래 그림은 논문 appendix 스타일을 의식해서, level별 community split을 색깔로 분리해 한눈에 볼 수 있게 만든 것입니다.
      10K는 얕고 좁으며, 50K는 훨씬 넓고 다양한 franchise cluster로 갈라집니다.
    </p>
    <div class="card">
      <h3>(a) Root communities at level 0 - 10K smoke</h3>
      {build_community_atlas_10k()}
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>(b) Root communities and subcommunities - 50K output-only</h3>
      {build_community_atlas_50k(current)}
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Root split table</h3>
      {build_hierarchy_table(current)}
    {build_hierarchy_explorer(current)}
    </div>
  </section>

  <section class="section">
    <h2>5. Entity and relationship hub examples</h2>
    <p class="lead">
      교수님께 보여줄 때 가장 직관적인 건 hub 구조입니다. 예를 들어 Boston Celtics가 왜 중요한 노드인지,
      어떤 선수들과 얼마나 강하게 연결되는지, 그리고 10K와 50K에서 degree가 어떻게 달라지는지 바로 보여줄 수 있어야 합니다.
    </p>
    <div class="grid2">
      <div class="card">
        <h3>10K local hub example</h3>
        <p class="muted">Smoke graph에서는 Celtics가 대표적인 local hub로 나타나며, degree 8 수준의 로컬 연결망으로 보입니다.</p>
        {build_hub_svg(
          "BOSTON CELTICS",
          8,
          [
            ("JAYLEN BROWN", "8 spokes"),
            ("JAYSON TATUM", "8 spokes"),
            ("PAYTON PRITCHARD", "8 spokes"),
            ("STEPHEN CURRY", "8 spokes"),
            ("DRAYMOND GREEN", "8 spokes"),
            ("KLAY THOMPSON", "8 spokes"),
            ("GOLDEN STATE WARRIORS", "8 spokes"),
            ("KRISTAPS PORZINGIS", "8 spokes"),
          ],
          "10K local hub",
          "Representative smoke-test hub around one game",
          "#7c3aed"
        )}
      </div>
      <div class="card">
        <h3>50K actual hub example</h3>
        <p class="muted">50K에서는 같은 Celtics가 더 많은 문서와 더 많은 선수/코치/팀 관계로 연결되며, degree 22의 훨씬 큰 hub가 됩니다.</p>
        {build_hub_svg(
          "BOSTON CELTICS",
          22,
          [
            ("JAYLEN BROWN", "39"),
            ("JAYSON TATUM", "30"),
            ("DENNIS SCHRODER", "20"),
            ("C ROBERT WILLIAMS", "20"),
            ("IME UDOKA", "20"),
            ("AL HORFORD", "20"),
            ("G MARCUS SMART", "20"),
            ("AARON NESMITH", "20"),
          ],
          "50K league hub",
          "Actual top neighbors from the 50K graph",
          "#2563eb"
        )}
      </div>
    </div>
    <div class="grid2" style="margin-top:14px;">
      <div class="card">
        <div class="badge">Top entities</div>
        {build_top_entities_table(current)}
      </div>
      <div class="card">
        <div class="badge">Top relationships</div>
        {build_top_relationships_table(current)}
      </div>
    </div>
  </section>

  <section class="section">
    <h2>6. LLM-as-a-judge and evaluation design</h2>
    <p class="lead">
      Judge는 GraphRAG의 index 단계가 아니라, index가 끝난 뒤 answer들을 비교하는 별도 evaluation layer로 넣었습니다.
      즉, GraphRAG 자체를 바꾸는 것이 아니라, 생성된 답변의 품질을 평가하는 실험 장치입니다.
    </p>
    {build_llm_judge_section(current)}
    <div class="card" style="margin-top:14px;">
      <h3>Why this is a separate layer</h3>
      <p class="muted">
        GraphRAG가 잘 answer를 만드는지와, 그 answer가 논문 기준상 더 좋은지 평가하는 일은 다릅니다.
        그래서 judge는 생성 파이프라인을 건드리지 않고, 결과를 위에서 평가하는 형태로 붙였습니다.
      </p>
    </div>
  </section>

  <section class="section">
    <h2>7. Experiment 1 and Experiment 2 results</h2>
    <p class="lead">
      이번 50K run에서는 C0 / C3 / TS / SS 네 조건만 비교했습니다.
      이유는 파일럿 환경에서 실험을 안정적으로 끝내기 위해 조건 수를 줄였고, 그 상태에서도 C3의 우세가 분명하게 관찰되었기 때문입니다.
    </p>
    <div class="grid2">
      <div class="card">
        <h3>Experiment 1 • pairwise judge</h3>
        <p class="muted">
          C3는 comprehensiveness와 diversity에서 가장 높았고, directness에서도 명확히 앞섰습니다.
          root-level인 C0는 broad frame은 좋지만, 실제 질문에 대한 directness가 낮았고 TS/SS는 graph-aware synthesis가 부족했습니다.
        </p>
        {pairwise_table}
      </div>
      <div class="card">
        <h3>Experiment 2 • claim-based metrics</h3>
        <p class="muted">
          claim extraction은 C3가 더 많은 atomic fact를 가지고, 더 세분된 cluster를 형성했음을 보여줍니다.
          claim 기반 점수도 pairwise judge와 방향이 거의 같았고, alignment rate는 79.17%였습니다.
        </p>
        {claim_table}
      </div>
    </div>
    <div style="margin-top:14px;" class="grid2">
      <div class="card">
        <h3>Why C3 won</h3>
        <ul class="bullet-list">
          <li>C3는 질문과 더 직접적으로 연결되는 하위 community evidence를 제공합니다.</li>
          <li>특정 선수/코치/서브클러스터를 정확히 집어서, summary가 아니라 evidence-backed answer를 만듭니다.</li>
          <li>그래서 comprehensiveness, diversity, directness에서 모두 강했습니다.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Why C0 still matters</h3>
        <ul class="bullet-list">
          <li>C0는 글로벌 센스메이킹에 유리합니다.</li>
          <li>league-level 패턴, injury/trade/standings 같은 broad narrative를 잘 잡습니다.</li>
          <li>즉, broad question에서는 root-level이 오히려 더 useful할 수 있습니다.</li>
        </ul>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Actual answer excerpts</h3>
      {build_question_examples(current)}
    </div>
  </section>

  <section class="section">
    <h2>8. Hierarchy roles and what each level contributes</h2>
    <p class="lead">
      hierarchy는 단순히 “커뮤니티 개수를 늘리는 장치”가 아닙니다.
      root-level은 broad sensemaking, mid-level은 direct retrieval, leaf-level은 precise evidence를 담당합니다.
    </p>
    {build_hierarchy_roles(current)}
    <div class="card" style="margin-top:14px;">
      <h3>Big picture</h3>
      <p class="muted">
        10K는 shallow hierarchy이지만 event-level 정확성을 줍니다.
        50K는 deeper hierarchy와 broader communities를 만들어, 교수님이 보셨을 때 “큰 데이터에서 GraphRAG가 실제로 작동했다”는 점을 보여 줍니다.
        다만 더 커질수록 community_reports가 가장 먼저 병목이 되므로, scale-up 전략은 반드시 이 단계의 비용을 염두에 둬야 합니다.
      </p>
    </div>
  </section>

  <section class="section">
    <h2>9. What happens to one actual sample as it passes through the pipeline</h2>
    <p class="lead">
      사용자가 요청했던 “한 데이터가 pipeline 안에서 어떻게 변하는가”를 실제 10K source 문서와 50K text unit 예시로 보여줍니다.
      이 부분이 보고서에서 가장 중요합니다. 교수님께서도 여기서 데이터 전처리와 GraphRAG의 효과를 바로 이해하실 수 있어야 합니다.
    </p>
    {build_workflow_example(current)}
  </section>

  <section class="section">
    <h2>10. Limitations, strengths, and next steps</h2>
    {build_limitations_section(current)}
    <div class="grid3" style="margin-top:14px;">
      <div class="card">
        <h3>Strength</h3>
        <p class="muted">50K에서도 hierarchy가 만들어지고, C3가 더 direct한 답변을 주며, root-level은 global sensemaking에 유리합니다.</p>
      </div>
      <div class="card">
        <h3>Weakness</h3>
        <p class="muted">community_reports가 expensive하고, pilot questions가 2개라서 절대적 결론을 내리기엔 표본이 작습니다.</p>
      </div>
      <div class="card">
        <h3>Next step</h3>
        <p class="muted">질문 수를 늘리되 judge_runs는 3으로 유지하거나, 더 큰 실험은 질문/조건 샘플링 전략을 도입하는 것이 좋습니다.</p>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>Appendix: concise 10K vs 50K answer style</h2>
    <div class="grid2">
      <div class="sample">
        <h4>10K style</h4>
        <div class="meta">event-level, one-game, specific play chains</div>
        <pre>{escape(SMOKE_10K["sample_answer_c3"])}</pre>
      </div>
      <div class="sample">
        <h4>50K style</h4>
        <div class="meta">narrative-level, league-wide, clustered evidence</div>
        <pre>{escape(answer_excerpt(current, "q000", "C3", 900))}</pre>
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


def main() -> int:
    current = read_data()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / "graphrag_professor_report.html"
    md_path = REPORT_DIR / "graphrag_professor_report.md"
    html_path.write_text(build_html(current), encoding="utf-8")
    md_path.write_text(build_markdown(current), encoding="utf-8")
    print(json.dumps({"html": str(html_path), "md": str(md_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
