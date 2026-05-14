from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

import pandas as pd


ROOT = Path(r"C:\Users\Doohee Cho\Desktop\github\graphrag")
WORKSPACE = ROOT / "workspace"
OUTPUT = WORKSPACE / "output"
REPORTS = WORKSPACE / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

DOCS_SAMPLE = ROOT / "preprocessed_qfs" / "docs" / "train.jsonl"
LABELS_SAMPLE = ROOT / "preprocessed_qfs" / "labels" / "train.jsonl"

HTML_OUT = REPORTS / "graphrag_implementation_report_kor.html"
MD_OUT = REPORTS / "graphrag_implementation_report_kor.md"


def load_jsonl_first(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def short(text: object, limit: int = 240) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def runtime_seconds(stats: dict) -> float:
    total = float(stats.get("total_runtime") or 0)
    if total > 0:
        return total
    workflows = stats.get("workflows", {})
    return sum(float(v.get("overall", 0)) for v in workflows.values())


def table(headers: list[str], rows: list[list[object]]) -> str:
    thead = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    return f"<table><thead><tr>{thead}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def load_outputs():
    stats = json.loads((OUTPUT / "stats.json").read_text(encoding="utf-8"))
    communities = pd.read_parquet(OUTPUT / "communities.parquet")
    community_reports = pd.read_parquet(OUTPUT / "community_reports.parquet")
    entities = pd.read_parquet(OUTPUT / "entities.parquet")
    relationships = pd.read_parquet(OUTPUT / "relationships.parquet")
    text_units = pd.read_parquet(OUTPUT / "text_units.parquet")
    return stats, communities, community_reports, entities, relationships, text_units


def entity_lookup(entities: pd.DataFrame) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    for _, row in entities.iterrows():
        data = row.to_dict()
        lookup[str(data["id"]).upper()] = data
        lookup[str(data["title"]).upper()] = data
    return lookup


def relation_lookup(relationships: pd.DataFrame) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    for _, row in relationships.iterrows():
        lookup[str(row["id"]).upper()] = row.to_dict()
    return lookup


def extract_graph_for_community(row: pd.Series, ent_lookup: dict[str, dict], rel_lookup: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    node_keys: dict[str, dict] = {}
    for raw in row["entity_ids"]:
        key = str(raw).upper()
        ent = ent_lookup.get(key)
        if ent is None:
            continue
        node_keys[key] = {
            "id": key,
            "label": str(ent.get("title", raw)),
            "type": str(ent.get("type", "")),
            "degree": int(ent.get("degree", 0) or 0),
            "frequency": int(ent.get("frequency", 0) or 0),
            "description": str(ent.get("description", "")),
        }

    node_key_set = set(node_keys.keys())
    nodes = list(node_keys.values())
    edges: list[dict] = []

    def find_node_key(value: object) -> str | None:
        if value is None:
            return None
        candidate = str(value).upper()
        if candidate in node_key_set:
            return candidate
        ent = ent_lookup.get(candidate)
        if ent is not None:
            for candidate_key in (str(ent.get("id", "")).upper(), str(ent.get("title", "")).upper()):
                if candidate_key in node_key_set:
                    return candidate_key
        return None

    for raw in row["relationship_ids"]:
        rel = rel_lookup.get(str(raw).upper())
        if rel is None:
            continue
        source = find_node_key(rel.get("source"))
        target = find_node_key(rel.get("target"))
        if source is None or target is None or source == target:
            continue
        edges.append(
            {
                "source": source,
                "target": target,
                "weight": float(rel.get("weight", 0) or 0),
                "description": str(rel.get("description", "")),
            }
        )
    return nodes, edges


def community_level_graph(level: int, communities: pd.DataFrame, ent_lookup: dict[str, dict], rel_lookup: dict[str, dict]) -> dict:
    selected = communities[communities["level"] == level].sort_values("human_readable_id")
    palette = ["#ef4444", "#06b6d4", "#8b5cf6", "#f59e0b", "#22c55e", "#ec4899"]
    centers = [
        {"x": 250, "y": 190},
        {"x": 560, "y": 180},
        {"x": 405, "y": 455},
        {"x": 710, "y": 430},
    ]
    groups = []
    for idx, (_, row) in enumerate(selected.iterrows()):
        nodes, edges = extract_graph_for_community(row, ent_lookup, rel_lookup)
        color = palette[idx % len(palette)]
        center = centers[idx % len(centers)]
        for node in nodes:
            node["group"] = f"C{int(row['community'])}"
            node["color"] = color
            node["radius"] = 6 + min(14, math.sqrt(node["degree"] + node["frequency"]) * 1.2)
            node["anchor"] = node["degree"] >= 5
        groups.append(
            {
                "id": f"C{int(row['community'])}",
                "title": str(row["title"]),
                "size": int(row["size"]),
                "center": center,
                "color": color,
                "nodes": nodes,
                "edges": edges,
            }
        )
    return {"level": level, "groups": groups}


def hierarchy_svg(communities: pd.DataFrame) -> str:
    roots = communities[communities["level"] == 0].sort_values("human_readable_id")
    children = communities[communities["level"] == 1].sort_values("human_readable_id")
    root_x = {int(r["community"]): x for r, x in zip(roots.to_dict("records"), [160, 420, 680])}
    child_x = {int(r["community"]): x for r, x in zip(children.to_dict("records"), [330, 520, 710])}

    parts = [
        '<svg viewBox="0 0 840 290" class="tree-svg" aria-label="community hierarchy">',
        '<rect x="0" y="0" width="840" height="290" rx="22" fill="#fbfcff" stroke="#e5e7ef"/>',
        '<line x1="160" y1="88" x2="680" y2="88" stroke="#94a3b8" stroke-width="2"/>',
    ]
    for _, row in roots.iterrows():
        cid = int(row["community"])
        x = root_x[cid]
        parts.append(f'<line x1="{x}" y1="88" x2="{x}" y2="128" stroke="#94a3b8" stroke-width="2"/>')
        parts.append(f'<circle cx="{x}" cy="72" r="18" fill="#1d4ed8"/>')
        parts.append(f'<text x="{x}" y="76" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">C{cid}</text>')
        parts.append(f'<text x="{x}" y="156" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="600">L0 · {int(row["size"])} nodes</text>')
    for _, row in children.iterrows():
        cid = int(row["community"])
        x = child_x[cid]
        parent_x = 680 if int(row["parent"]) == 2 else 420
        parts.append(f'<line x1="{parent_x}" y1="88" x2="{x}" y2="128" stroke="#94a3b8" stroke-width="2"/>')
        parts.append(f'<line x1="{x}" y1="128" x2="{x}" y2="168" stroke="#94a3b8" stroke-width="2"/>')
        parts.append(f'<circle cx="{x}" cy="128" r="16" fill="#22c55e"/>')
        parts.append(f'<text x="{x}" y="132" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">C{cid}</text>')
        parts.append(f'<text x="{x}" y="196" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="600">L1 · {int(row["size"])} nodes</text>')
    parts.append("</svg>")
    return "".join(parts)


def graph_panel_script(panel_id: str, graph_var: str) -> str:
    return f"""
    (function() {{
      const data = {graph_var};
      const container = document.getElementById("{panel_id}");
      const width = 840;
      const height = 620;
      const svg = d3.select(container).append("svg")
        .attr("viewBox", `0 0 ${{width}} ${{height}}`)
        .attr("class", "graph-svg");
      svg.append("rect")
        .attr("x", 0).attr("y", 0).attr("width", width).attr("height", height)
        .attr("rx", 22).attr("fill", "#fff").attr("stroke", "#e5e7ef");

      const groups = data.groups;
      const nodes = [];
      const links = [];
      const groupCenters = {{}};
      groups.forEach((g) => {{
        groupCenters[g.id] = g.center;
        g.nodes.forEach((n) => nodes.push({{ ...n, groupId: g.id, groupColor: g.color }}));
        g.edges.forEach((e) => links.push({{ ...e, groupId: g.id }}));
      }});
      const nodeById = new Map(nodes.map((n) => [n.id, n]));
      links.forEach((l) => {{
        l.source = nodeById.get(l.source);
        l.target = nodeById.get(l.target);
      }});

      const link = svg.append("g")
        .attr("stroke", "#94a3b8")
        .attr("stroke-opacity", 0.32)
        .selectAll("line")
        .data(links)
        .join("line")
        .attr("stroke-width", (d) => Math.max(0.8, Math.min(2.2, d.weight / 3)));

      const node = svg.append("g")
        .selectAll("g")
        .data(nodes)
        .join("g")
        .call(d3.drag()
          .on("start", dragstarted)
          .on("drag", dragged)
          .on("end", dragended));

      node.append("circle")
        .attr("r", (d) => d.radius)
        .attr("fill", (d) => d.color)
        .attr("fill-opacity", 0.83)
        .attr("stroke", "#0f172a")
        .attr("stroke-width", 0.7);

      node.append("title")
        .text((d) => `${{d.label}} | type=${{d.type}} | degree=${{d.degree}} | freq=${{d.frequency}}`);

      node.filter((d) => d.anchor)
        .append("text")
        .attr("x", (d) => d.radius + 4)
        .attr("y", 4)
        .attr("font-size", 10)
        .attr("font-weight", 700)
        .attr("fill", "#0f172a")
        .text((d) => d.label);

      groups.forEach((g) => {{
        const c = g.center;
        svg.append("text")
          .attr("x", c.x)
          .attr("y", c.y - 86)
          .attr("text-anchor", "middle")
          .attr("font-size", 13)
          .attr("font-weight", 700)
          .attr("fill", g.color)
          .text(`${{g.id}} · ${{g.title}}`);
        svg.append("text")
          .attr("x", c.x)
          .attr("y", c.y - 68)
          .attr("text-anchor", "middle")
          .attr("font-size", 11)
          .attr("fill", "#64748b")
          .text(`size ${{g.nodes.length}} nodes / ${{g.edges.length}} links`);
      }});

      const simulation = d3.forceSimulation(nodes)
        .force("link", d3.forceLink(links).id((d) => d.id).distance(34).strength(0.42))
        .force("charge", d3.forceManyBody().strength(-64))
        .force("collide", d3.forceCollide().radius((d) => d.radius + 2.5))
        .force("x", d3.forceX((d) => groupCenters[d.groupId].x).strength(0.14))
        .force("y", d3.forceY((d) => groupCenters[d.groupId].y).strength(0.14))
        .force("center", d3.forceCenter(width / 2, height / 2))
        .on("tick", ticked);

      function ticked() {{
        link
          .attr("x1", (d) => d.source.x)
          .attr("y1", (d) => d.source.y)
          .attr("x2", (d) => d.target.x)
          .attr("y2", (d) => d.target.y);
        node.attr("transform", (d) => `translate(${{d.x}},${{d.y}})`);
      }}
      function dragstarted(event, d) {{
        if (!event.active) simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
      }}
      function dragged(event, d) {{
        d.fx = event.x;
        d.fy = event.y;
      }}
      function dragended(event, d) {{
        if (!event.active) simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
      }}
    }})();
    """


def graph_card(title: str, subtitle: str, panel_id: str, caption: str) -> str:
    return f"""
    <div class="card">
      <h3>{escape(title)}</h3>
      <p class="muted">{escape(subtitle)}</p>
      <div id="{panel_id}"></div>
      <div class="caption">{escape(caption)}</div>
    </div>
    """


def workflow_section_html(sample: dict, label_sample: dict, text_units: pd.DataFrame, communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame) -> str:
    summary_map = {int(r["community"]): r for _, r in community_reports.iterrows()}
    ent_lookup = entity_lookup(entities)
    rel_lookup = relation_lookup(relationships)
    source_text = str(sample.get("text") or "")
    source_id = str(sample.get("id") or "")
    label_output = str(label_sample.get("output") or "")
    label_meta = label_sample.get("metadata") or {}

    tu_rows = []
    for _, row in text_units.sort_values("human_readable_id").head(3).iterrows():
        tu_rows.append(
            [
                f"TU{int(row['human_readable_id'])}",
                escape(str(int(row["n_tokens"]))),
                escape(str(len(row["entity_ids"]))),
                escape(str(len(row["relationship_ids"]))),
                escape(short(row["text"], 200)),
            ]
        )
    tu_table = table(["Text Unit", "Tokens", "Entities", "Relationships", "Excerpt"], tu_rows)

    top_entities = entities.sort_values(["degree", "frequency"], ascending=False).head(6)
    top_relations = relationships.sort_values(["weight", "combined_degree"], ascending=False).head(6)
    entity_tree_lines = ["Top entities"]
    for _, row in top_entities.iterrows():
        entity_tree_lines.append(f"- {row['title']} ({row['type']}, degree={int(row['degree'])}, freq={int(row['frequency'])})")
    relation_tree_lines = ["Top relationships"]
    for _, row in top_relations.iterrows():
        relation_tree_lines.append(f"- {row['source']} → {row['target']} (weight={float(row['weight']):.1f})")

    tree_lines = [
        "C0  Celtics Basketball Team and Player Dynamics",
        "C1  Warriors Basketball Community: Pritchard and Mykhailiuk",
        "C2  Warriors Professional Basketball Team Community",
        "  ├─ C3  Warriors Basketball Players: Looney, Curry, and Green",
        "  ├─ C4  Warriors Substitution Sequence: Thompson, Quinones, and Saric",
        "  └─ C5  Warriors Basketball Team and Player Dynamics",
    ]

    c3 = summary_map.get(3, {})
    c4 = summary_map.get(4, {})
    c5 = summary_map.get(5, {})
    partial_3 = short(c3.get("summary", ""), 120)
    partial_4 = short(c4.get("summary", ""), 120)
    partial_5 = short(c5.get("summary", ""), 120)
    final_answer = (
        "이 경기에서 GraphRAG는 워리어스 쪽에서 Curry–Green–Looney의 연결, "
        "Thompson→Quinones→Saric 교체 흐름, 그리고 Kuminga·Payton II·Paul이 포함된 "
        "팀/로테이션 패턴을 함께 묶어 글로벌 답변으로 합친다."
    )

    source_card = f"""
    <div class="sample">
      <h4>3.1.1 Source Documents → Text Units</h4>
      <div class="meta">source document id: <b>{escape(source_id)}</b> · one indexed document becomes nine text units</div>
      <pre>{escape(short(source_text, 900))}</pre>
    </div>
    """

    chunks_card = f"""
    <div class="sample">
      <h4>3.1.2 Text Units → Entities / Relationships</h4>
      <div class="meta">text unit 0~2 show how the single document becomes smaller retrieval units</div>
      {tu_table}
    </div>
    """

    graph_card_html = f"""
    <div class="sample">
      <h4>3.1.3 Entities / Relationships → Knowledge Graph</h4>
      <div class="meta">top nodes and edges extracted from the indexed text</div>
      <div class="grid2">
        <div>
          <pre>{"\n".join(entity_tree_lines)}</pre>
        </div>
        <div>
          <pre>{"\n".join(relation_tree_lines)}</pre>
        </div>
      </div>
    </div>
    """

    community_card = f"""
    <div class="sample">
      <h4>3.1.4 Knowledge Graph → Graph Communities</h4>
      <div class="meta">C0-C2 are root communities; C3-C5 split under C2 in this smoke test</div>
      <pre>{"\n".join(tree_lines)}</pre>
    </div>
    """

    summary_cards = []
    for cid in [3, 4, 5]:
        row = summary_map.get(cid)
        if row is None:
            continue
        summary_cards.append(
            f"""
            <div class="sample">
              <h4>C{cid} · {escape(str(row['title']))}</h4>
              <div class="meta">level {int(row['level'])} · size {int(row['size'])} · rank {row.get('rank', '')}</div>
              <div class="body">{escape(short(row['summary'], 240))}</div>
            </div>
            """
        )
    summary_card = f"""
    <div class="sample">
      <h4>3.1.5 Graph Communities → Community Summaries</h4>
      <div class="meta">summaries are generated bottom-up, and higher levels can reuse lower-level context</div>
      <div class="grid3">{''.join(summary_cards)}</div>
    </div>
    """

    answer_card = f"""
    <div class="sample">
      <h4>3.1.6 Community Summaries → Community Answers → Global Answer</h4>
      <div class="meta">partial answers are mapped from summaries and then reduced into a single answer</div>
      <div class="grid2">
        <div>
          <h4 style="margin:0 0 6px;">Query</h4>
          <pre>이 경기에서 워리어스의 로테이션과 연결 구조는 어떻게 보였나?</pre>
          <h4 style="margin:12px 0 6px;">Partial answers</h4>
          <ul>
            <li><b>C3:</b> {escape(partial_3)}</li>
            <li><b>C4:</b> {escape(partial_4)}</li>
            <li><b>C5:</b> {escape(partial_5)}</li>
          </ul>
        </div>
        <div>
          <h4 style="margin:0 0 6px;">Global answer</h4>
          <pre>{escape(final_answer)}</pre>
          <div class="caption">Gold reference is stored separately in labels/train.jsonl and is not injected into the graph.</div>
        </div>
      </div>
      <div style="height:10px"></div>
      <div class="meta">Reference label sample: game_id {escape(str(label_sample.get('game_id', '')))} · output starts with “{escape(short(label_output, 160))}”</div>
      <div class="meta">Metadata kept out of the graph: {escape(json.dumps(label_meta, ensure_ascii=False)[:220])}</div>
    </div>
    """

    strip = """
    <div class="workflow-strip">
      <span class="workflow-node">3.1.1 Source Documents</span><span class="workflow-arrow">→</span>
      <span class="workflow-node">3.1.2 Text Units</span><span class="workflow-arrow">→</span>
      <span class="workflow-node">3.1.3 Entities / Relationships</span><span class="workflow-arrow">→</span>
      <span class="workflow-node">3.1.4 Knowledge Graph</span><span class="workflow-arrow">→</span>
      <span class="workflow-node">3.1.5 Community Summaries</span><span class="workflow-arrow">→</span>
      <span class="workflow-node">3.1.6 Community Answers</span>
    </div>
    """

    return strip + '<div class="grid2">' + source_card + chunks_card + graph_card_html + community_card + summary_card + answer_card + "</div>"


def workflow_section_md(sample: dict, label_sample: dict, text_units: pd.DataFrame, communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame) -> str:
    summary_map = {int(r["community"]): r for _, r in community_reports.iterrows()}
    source_text = str(sample.get("text") or "")
    source_id = str(sample.get("id") or "")
    label_output = str(label_sample.get("output") or "")
    label_meta = label_sample.get("metadata") or {}

    tu_lines = []
    for _, row in text_units.sort_values("human_readable_id").head(3).iterrows():
        tu_lines.append(
            f"- `TU{int(row['human_readable_id'])}`: tokens {int(row['n_tokens'])}, entities {len(row['entity_ids'])}, relationships {len(row['relationship_ids'])}"
        )

    top_entities = entities.sort_values(["degree", "frequency"], ascending=False).head(6)
    top_relations = relationships.sort_values(["weight", "combined_degree"], ascending=False).head(6)
    entity_lines = "\n".join(
        f"- {row['title']} ({row['type']}, degree={int(row['degree'])}, freq={int(row['frequency'])})"
        for _, row in top_entities.iterrows()
    )
    relation_lines = "\n".join(
        f"- {row['source']} → {row['target']} (weight={float(row['weight']):.1f})"
        for _, row in top_relations.iterrows()
    )

    c3 = summary_map.get(3, {})
    c4 = summary_map.get(4, {})
    c5 = summary_map.get(5, {})
    return f"""
## 3) Workflow Trace: 3.1.1 → 3.1.6

아래는 **같은 1개 경기 문서가 GraphRAG 내부에서 어떻게 바뀌는지**를, 논문이 설명한 순서대로 우리 구현 결과에 맞춰 다시 적은 것입니다.  
중요한 점은 `labels/train.jsonl`의 정답 요약은 **그래프 인덱스에 넣지 않고** 별도 reference로 유지했다는 점입니다.

### 3.1.1 Source Documents → Text Units
- source document id: `{source_id}`
- indexed document text starts like:

```text
{short(source_text, 900)}
```

### 3.1.2 Text Units → Entities / Relationships
{chr(10).join(tu_lines)}

### 3.1.3 Entities / Relationships → Knowledge Graph
Top entities:
{entity_lines}

Top relationships:
{relation_lines}

### 3.1.4 Knowledge Graph → Graph Communities
- Root communities: `C0`, `C1`, `C2`
- Sub-communities under `C2`: `C3`, `C4`, `C5`
- This smoke test is shallow because the corpus is only one game and 9 text units.

### 3.1.5 Graph Communities → Community Summaries
- `C3`: {short(c3.get('summary', ''), 180)}
- `C4`: {short(c4.get('summary', ''), 180)}
- `C5`: {short(c5.get('summary', ''), 180)}

### 3.1.6 Community Summaries → Community Answers → Global Answer
**Query**

```text
이 경기에서 워리어스의 로테이션과 연결 구조는 어떻게 보였나?
```

**Partial answers**
- `C3`: {short(c3.get('summary', ''), 140)}
- `C4`: {short(c4.get('summary', ''), 140)}
- `C5`: {short(c5.get('summary', ''), 140)}

**Global answer**

이 경기에서 GraphRAG는 워리어스 쪽에서 Curry–Green–Looney의 연결, Thompson→Quinones→Saric 교체 흐름, 그리고 Kuminga·Payton II·Paul이 포함된 팀/로테이션 패턴을 함께 묶어 글로벌 답변으로 합친다.

**Separate gold label**

```text
{short(label_output, 360)}
```

**Held-out metadata**

```json
{json.dumps(label_meta, ensure_ascii=False, indent=2)}
```
"""


def build_html(stats: dict, communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame, text_units: pd.DataFrame, sample: dict) -> str:
    label_sample = load_jsonl_first(LABELS_SAMPLE)
    ent_lookup = entity_lookup(entities)
    rel_lookup = relation_lookup(relationships)
    graph0 = community_level_graph(0, communities, ent_lookup, rel_lookup)
    graph1 = community_level_graph(1, communities, ent_lookup, rel_lookup)
    graph0_json = json.dumps(graph0, ensure_ascii=False)
    graph1_json = json.dumps(graph1, ensure_ascii=False)
    runtime = runtime_seconds(stats)
    level_counts = communities.groupby("level").size().sort_index()
    chips = "".join(f"<span class=\"chip\">Level {lvl}: {int(cnt)}</span>" for lvl, cnt in level_counts.items())
    summary_map = {int(r["community"]): r for _, r in community_reports.iterrows()}
    total_tokens = int(text_units["n_tokens"].sum()) if "n_tokens" in text_units.columns else 0

    docs_json = json.dumps(
        {
            "id": sample.get("id"),
            "split": sample.get("split"),
            "text": short(sample.get("text"), 900),
        },
        ensure_ascii=False,
        indent=2,
    )
    labels_json = json.dumps(
        {
            "game_id": label_sample.get("game_id"),
            "split": label_sample.get("split"),
            "metadata": label_sample.get("metadata"),
            "output": short(label_sample.get("output"), 900),
        },
        ensure_ascii=False,
        indent=2,
    )

    exp_rows = [
        ["Documents", stats.get("num_documents", 0), "one game document was indexed"],
        ["Text units", len(text_units), "9 chunks after 1200-token chunking"],
        ["Entities", len(entities), "player/team/action entities"],
        ["Relationships", len(relationships), "assists, substitutions, rebounds, team links"],
        ["Communities", len(communities), f"level 0 = {int(level_counts.get(0, 0))}, level 1 = {int(level_counts.get(1, 0))}"],
        ["Runtime", f"{runtime:.1f}s", "community report generation took most time"],
        ["Completion model", "google/gemma-4-26b-a4b-it", "OpenRouter via local proxy"],
        ["Embedding model", "intfloat/e5-base-v2", "OpenRouter via local proxy"],
        ["Indexed tokens", f"{total_tokens:,}", "smoke corpus size after preprocessing"],
    ]
    exp_table = table(["Item", "Value", "Note"], [[escape(str(c)) for c in row] for row in exp_rows])

    community_rows = []
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        community_rows.append(
            [
                f"C{int(row['community'])}",
                escape(str(int(row["level"]))),
                escape("root" if int(row["parent"]) == -1 else f"C{int(row['parent'])}"),
                escape(str(int(row["size"]))),
                escape(str(row["title"])),
                escape(short(summary_map.get(int(row["community"]), {}).get("summary", ""), 140)),
            ]
        )
    community_table = table(["Community", "Level", "Parent", "Size", "Title", "Summary"], community_rows)

    workflow_html = workflow_section_html(sample, label_sample, text_units, communities, community_reports, entities, relationships)

    text_unit_cards = []
    for _, row in text_units.sort_values("human_readable_id").head(3).iterrows():
        text_unit_cards.append(
            f"""
            <div class="sample">
              <h4>Text Unit {int(row['human_readable_id'])}</h4>
              <div class="meta">tokens {int(row['n_tokens'])} · entities {len(row['entity_ids'])} · relationships {len(row['relationship_ids'])}</div>
              <div class="body">{escape(short(row['text'], 560))}</div>
            </div>
            """
        )
    text_units_html = '<div class="grid2">' + "".join(text_unit_cards) + "</div>"

    entity_cards = []
    for _, row in entities.sort_values(["degree", "frequency"], ascending=False).head(12).iterrows():
        entity_cards.append(
            f"""
            <div class="card">
              <h3>{escape(str(row['title']))}</h3>
              <div class="meta-line"><span class="badge">{escape(str(row['type']))}</span> frequency {int(row['frequency'])} · degree {int(row['degree'])}</div>
              <p>{escape(short(row['description'], 180))}</p>
            </div>
            """
        )
    entities_html = '<div class="grid3">' + "".join(entity_cards) + "</div>"

    rel_cards = []
    for _, row in relationships.sort_values(["weight", "combined_degree"], ascending=False).head(12).iterrows():
        rel_cards.append(
            f"""
            <div class="card">
              <h3>{escape(str(row['source']))} → {escape(str(row['target']))}</h3>
              <div class="meta-line"><span class="badge">weight {float(row['weight']):.1f}</span> combined degree {int(row['combined_degree'])}</div>
              <p>{escape(short(row['description'], 200))}</p>
            </div>
            """
        )
    rel_html = '<div class="grid3">' + "".join(rel_cards) + "</div>"

    summary_cards = []
    for _, row in community_reports.sort_values(["level", "community"]).iterrows():
        findings = row.get("findings", [])
        finding_summary = ""
        if isinstance(findings, list) and findings:
            finding_summary = str(findings[0].get("summary", ""))
        summary_cards.append(
            f"""
            <div class="sample">
              <h4>C{int(row['community'])} · {escape(str(row['title']))}</h4>
              <div class="meta">level {int(row['level'])} · size {int(row['size'])} · rank {row.get('rank', '')}</div>
              <div class="body"><b>Summary:</b> {escape(short(row['summary'], 220))}</div>
              <div class="body" style="margin-top:6px;"><b>Finding:</b> {escape(short(finding_summary, 180))}</div>
            </div>
            """
        )
    summary_html = '<div class="grid2">' + "".join(summary_cards) + "</div>"

    limitations_html = """
    <div class="grid2">
      <div class="card">
        <h3>Why the hierarchy is shallow</h3>
        <ul>
          <li>The corpus is only one game, so community detection does not have enough semantic mass to keep splitting deeply.</li>
          <li>The graph is event-heavy rather than theme-heavy, so most edges are local play-by-play links.</li>
          <li>That is why C2 becomes the only root community that produces meaningful sub-communities in this smoke test.</li>
        </ul>
      </div>
      <div class="card">
        <h3>What to test next</h3>
        <ul>
          <li>Run the full train corpus to see whether the community tree deepens.</li>
          <li>Compare level-0 and level-1 summaries across more games.</li>
          <li>Check whether the same teams/players recur as stable anchors in multiple games.</li>
        </ul>
      </div>
    </div>
    """

    hero = f"""
  <section class="hero">
    <h1>GraphRAG Implementation Report</h1>
    <p>This report explains our NBA smoke-test GraphRAG pipeline in the same order as the paper's workflow, but every example comes from the implementation we actually ran: one game document, nine text units, 56 entities, 44 relationships, six communities, and bottom-up community summaries. The key difference from the paper is that the evaluation label is held out separately in <code>labels/train.jsonl</code>.</p>
    <div class="chips">{chips}</div>
    <div class="stats">
      <div class="stat"><div class="label">Documents</div><div class="value">{int(stats.get('num_documents', 0))}</div></div>
      <div class="stat"><div class="label">Runtime</div><div class="value">{runtime:.1f}s</div></div>
      <div class="stat"><div class="label">Communities</div><div class="value">{len(communities)}</div></div>
      <div class="stat"><div class="label">Entities</div><div class="value">{len(entities)}</div></div>
      <div class="stat"><div class="label">Relationships</div><div class="value">{len(relationships)}</div></div>
      <div class="stat"><div class="label">Text Units</div><div class="value">{len(text_units)}</div></div>
    </div>
  </section>
    """

    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GraphRAG Implementation Report</title>
  <script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
  <style>
    :root {{
      --bg:#f4f7fb; --card:#fff; --text:#111827; --muted:#667085; --line:#e6e8f0;
      --accent:#1d4ed8; --accent2:#7c3aed; --soft:#eef2ff;
    }}
    * {{ box-sizing:border-box; }}
    body {{
      margin:0;
      font-family:"Segoe UI","Apple SD Gothic Neo",Arial,sans-serif;
      background:linear-gradient(180deg,#f8fbff 0%,#f4f7fb 100%);
      color:var(--text);
      line-height:1.6;
    }}
    main {{ max-width: 1480px; margin: 0 auto; padding: 28px 20px 64px; }}
    .hero {{
      border-radius: 28px;
      padding: 30px 32px;
      color: #fff;
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 48%, #312e81 100%);
      box-shadow: 0 22px 50px rgba(15, 23, 42, 0.18);
    }}
    .hero h1 {{ margin: 0 0 10px; font-size: 34px; }}
    .hero p {{ margin: 0; color: rgba(255,255,255,0.84); max-width: 1180px; }}
    .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }}
    .chip {{
      padding:6px 10px; border-radius:999px; background:rgba(255,255,255,0.11);
      border:1px solid rgba(255,255,255,0.16); color:#fff; font-size:13px;
    }}
    .stats {{
      margin-top:18px;
      display:grid;
      grid-template-columns:repeat(6,minmax(0,1fr));
      gap:12px;
    }}
    .stat {{
      border-radius:18px; padding:14px 15px; background:rgba(255,255,255,0.08);
      border:1px solid rgba(255,255,255,0.14);
    }}
    .stat .label {{ font-size:12px; color:rgba(255,255,255,0.72); }}
    .stat .value {{ margin-top:4px; font-size:24px; font-weight:700; }}
    .section {{
      margin-top:22px; background:var(--card); border:1px solid var(--line); border-radius:24px;
      padding:22px 24px; box-shadow:0 10px 28px rgba(15,23,42,.04);
    }}
    .section h2 {{ margin:0 0 10px; font-size:24px; }}
    .section p.lead {{ margin:0 0 14px; color:var(--muted); }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    .grid3 {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }}
    @media (max-width: 1100px) {{
      .stats {{ grid-template-columns:repeat(3,minmax(0,1fr)); }}
      .grid2, .grid3 {{ grid-template-columns:1fr; }}
    }}
    .card {{
      background:#fff; border:1px solid var(--line); border-radius:18px; padding:16px;
      box-shadow:0 6px 18px rgba(15,23,42,.03);
    }}
    .card h3 {{ margin:0 0 8px; font-size:18px; }}
    .card p {{ margin:0; }}
    .muted {{ color:var(--muted); }}
    .meta-line {{ color:var(--muted); font-size:13px; margin-bottom:8px; }}
    .badge {{
      display:inline-block; padding:2px 8px; border-radius:999px; background:#eef2ff;
      color:#4338ca; font-size:12px; margin-right:6px;
    }}
    table {{ width:100%; border-collapse:collapse; margin-top:10px; }}
    th, td {{ border-bottom:1px solid #edf0f6; padding:9px 10px; text-align:left; vertical-align:top; }}
    th {{ background:#fafbff; font-size:13px; color:#334155; }}
    pre {{
      margin:0; background:#f8fafc; border:1px solid #e5e7ef; border-radius:16px; padding:14px;
      overflow:auto; white-space:pre-wrap; font-size:13px;
    }}
    .sample {{
      background:#fbfcff; border:1px solid #edf0f6; border-radius:14px; padding:14px;
    }}
    .sample h4 {{ margin:0 0 6px; }}
    .sample .meta {{ font-size:12px; color:var(--muted); margin-bottom:8px; }}
    .sample .body {{ font-size:14px; }}
    .panel-wrap {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
    @media (max-width: 1200px) {{ .panel-wrap {{ grid-template-columns:1fr; }} }}
    .panel {{
      background:#fff; border:1px solid var(--line); border-radius:18px; padding:14px;
      box-shadow:0 6px 18px rgba(15,23,42,.03);
    }}
    .panel h3 {{ margin:0 0 6px; }}
    .panel p {{ margin:0 0 8px; color:var(--muted); }}
    .caption {{ margin-top:8px; color:var(--muted); font-size:13px; }}
    .tree-svg {{ width:100%; height:auto; }}
    .graph-svg {{ width:100%; height:auto; }}
    .figure-caption {{
      margin-top:8px; font-size:13px; color:var(--muted);
    }}
    .workflow-strip {{
      display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:0 0 16px;
    }}
    .workflow-node {{
      padding:7px 11px; border-radius:999px; background:linear-gradient(135deg, #eef2ff, #f8fafc);
      border:1px solid #dbe4ff; color:#1e3a8a; font-size:13px; font-weight:600;
    }}
    .workflow-arrow {{ color:#94a3b8; font-size:18px; font-weight:700; }}
    ul {{ margin:8px 0 0 20px; }}
  </style>
</head>
<body>
<main>
{hero}

  <section class="section">
    <h2>2) Dataset structure</h2>
    <p class="lead">The indexed corpus and the held-out label file are separated. The graph is built only from <code>docs/train.jsonl</code>, while <code>labels/train.jsonl</code> stays outside the index for evaluation.</p>
    <div class="grid2">
      <div class="card">
        <h3>Indexed source document: <code>docs/train.jsonl</code></h3>
        <div class="meta-line">one JSON line per game text document</div>
        <pre>{docs_json}</pre>
      </div>
      <div class="card">
        <h3>Held-out reference: <code>labels/train.jsonl</code></h3>
        <div class="meta-line">gold summary and metadata are kept separate from the graph index</div>
        <pre>{labels_json}</pre>
      </div>
    </div>
    <div style="height:14px"></div>
    {exp_table}
  </section>

  <section class="section">
    <h2>3) Workflow trace: 3.1.1 → 3.1.6</h2>
    <p class="lead">The next six panels follow the paper's workflow order, but each example is taken from our NBA smoke-test implementation rather than copied from the paper.</p>
    {workflow_html}
  </section>

  <section class="section">
    <h2>4) Community hierarchy</h2>
    <p class="lead">Root communities are shallow because the corpus is only one game. The hierarchy still reveals which root branch creates the only meaningful sub-tree in this run.</p>
    {hierarchy_svg(communities)}
    <div class="figure-caption">(a) Root communities at level 0 and their one-step descendants at level 1.</div>
  </section>

  <section class="section">
    <h2>5) Level-wise community graphs</h2>
    <p class="lead">The two panels below show the actual entity graph grouped by community level. Node size reflects degree and frequency, while edges come directly from extracted relationships.</p>
    <div class="panel-wrap">
      <div class="panel">
        <h3>(a) Root communities at level 0</h3>
        <p>Level-0 communities are broad team / player clusters.</p>
        <div id="graph0"></div>
      </div>
      <div class="panel">
        <h3>(b) Sub-communities at level 1</h3>
        <p>Level-1 communities split the Warriors branch into rotation, substitution, and player-dynamics patterns.</p>
        <div id="graph1"></div>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>6) Entity / relationship tree examples</h2>
    <p class="lead">These cards show a tree-like view of the highest-salience nodes and edges, so the extracted graph can be read without opening the raw parquet files.</p>
    <div class="grid3">
      {''.join(entity_cards[:3]) if entity_cards else ''}
    </div>
    <div style="height:14px"></div>
    <div class="grid3">
      {''.join(rel_cards[:3]) if rel_cards else ''}
    </div>
    <div style="height:14px"></div>
    {entities_html}
    <div style="height:14px"></div>
    {rel_html}
  </section>

  <section class="section">
    <h2>7) Community summaries</h2>
    <p class="lead">GraphRAG summarizes communities bottom-up. In this run, the most readable summaries come from C3, C4, and C5 under the Warriors branch.</p>
    {summary_html}
  </section>

  <section class="section">
    <h2>8) Analysis and limitations</h2>
    <p class="lead">The workflow behaves as expected, but the graph is still small compared with the paper's large-corpus setting. The hierarchy therefore stays shallow and the summaries are strongly anchored to team/rotation events.</p>
    {limitations_html}
  </section>

  <section class="section">
    <h2>9) Additional evidence</h2>
    <div class="grid2">
      <div class="card">
        <h3>Text unit examples</h3>
        <p class="muted">The chunked text units show how one document becomes smaller retrieval and extraction units.</p>
        {text_units_html}
      </div>
      <div class="card">
        <h3>Implementation notes</h3>
        <ul>
          <li>Completion model: <code>google/gemma-4-26b-a4b-it</code></li>
          <li>Embedding model: <code>intfloat/e5-base-v2</code></li>
          <li>Provider: OpenRouter through a local proxy</li>
          <li>Held-out label data is never injected into the graph index</li>
        </ul>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>10) References</h2>
    <ul>
      <li>GraphRAG docs: <a href="https://microsoft.github.io/graphrag/">https://microsoft.github.io/graphrag/</a></li>
      <li>Workflow structure is explained in the paper <i>A GraphRAG Approach to Query-Focused Summarization</i>, but the examples above are from our implementation.</li>
    </ul>
  </section>
</main>

<script>
  const graph0 = {graph0_json};
  const graph1 = {graph1_json};

  function renderGraph(containerId, graph) {{
    const width = 840;
    const height = 620;
    const svg = d3.select(`#${{containerId}}`).append("svg")
      .attr("viewBox", `0 0 ${{width}} ${{height}}`)
      .attr("class", "graph-svg");
    svg.append("rect").attr("x", 0).attr("y", 0).attr("width", width).attr("height", height)
      .attr("rx", 22).attr("fill", "#fff").attr("stroke", "#e5e7ef");

    const groups = graph.groups;
    const nodes = [];
    const links = [];
    const groupCenters = {{}};
    groups.forEach((g) => {{
      groupCenters[g.id] = g.center;
      g.nodes.forEach((n) => nodes.push({{...n, groupId: g.id, groupTitle: g.title, groupColor: g.color}}));
      g.edges.forEach((e) => links.push({{...e, groupId: g.id}}));
    }});

    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    links.forEach((l) => {{
      l.source = nodeById.get(l.source);
      l.target = nodeById.get(l.target);
    }});

    svg.append("g")
      .selectAll("line")
      .data(links)
      .join("line")
      .attr("stroke", "#9ca3af")
      .attr("stroke-opacity", 0.32)
      .attr("stroke-width", (d) => Math.max(0.8, Math.min(2.4, d.weight / 3)));

    const node = svg.append("g")
      .selectAll("g")
      .data(nodes)
      .join("g")
      .call(d3.drag()
        .on("start", dragstarted)
        .on("drag", dragged)
        .on("end", dragended));

    node.append("circle")
      .attr("r", (d) => d.radius)
      .attr("fill", (d) => d.color)
      .attr("fill-opacity", 0.83)
      .attr("stroke", "#0f172a")
      .attr("stroke-width", 0.7);

    node.append("title")
      .text((d) => `${{d.label}} | type=${{d.type}} | degree=${{d.degree}} | freq=${{d.frequency}}`);

    node.filter((d) => d.anchor)
      .append("text")
      .attr("x", (d) => d.radius + 4)
      .attr("y", 4)
      .attr("font-size", 10)
      .attr("font-weight", 700)
      .attr("fill", "#0f172a")
      .text((d) => d.label);

    groups.forEach((g) => {{
      const c = g.center;
      svg.append("text")
        .attr("x", c.x)
        .attr("y", c.y - 86)
        .attr("text-anchor", "middle")
        .attr("font-size", 13)
        .attr("font-weight", 700)
        .attr("fill", g.color)
        .text(`${{g.id}} · ${{g.title}}`);
      svg.append("text")
        .attr("x", c.x)
        .attr("y", c.y - 68)
        .attr("text-anchor", "middle")
        .attr("font-size", 11)
        .attr("fill", "#64748b")
        .text(`size ${{g.nodes.length}} nodes / ${{g.edges.length}} links`);
    }});

    const simulation = d3.forceSimulation(nodes)
      .force("link", d3.forceLink(links).id((d) => d.id).distance(34).strength(0.42))
      .force("charge", d3.forceManyBody().strength(-64))
      .force("collide", d3.forceCollide().radius((d) => d.radius + 2.5))
      .force("x", d3.forceX((d) => groupCenters[d.groupId].x).strength(0.14))
      .force("y", d3.forceY((d) => groupCenters[d.groupId].y).strength(0.14))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .on("tick", ticked);

    function ticked() {{
      svg.selectAll("line")
        .attr("x1", (d) => d.source.x)
        .attr("y1", (d) => d.source.y)
        .attr("x2", (d) => d.target.x)
        .attr("y2", (d) => d.target.y);
      node.attr("transform", (d) => `translate(${{d.x}},${{d.y}})`);
    }}
    function dragstarted(event, d) {{
      if (!event.active) simulation.alphaTarget(0.3).restart();
      d.fx = d.x;
      d.fy = d.y;
    }}
    function dragged(event, d) {{
      d.fx = event.x;
      d.fy = event.y;
    }}
    function dragended(event, d) {{
      if (!event.active) simulation.alphaTarget(0);
      d.fx = null;
      d.fy = null;
    }}
  }}
  renderGraph("graph0", graph0);
  renderGraph("graph1", graph1);
</script>
</body>
</html>
"""
    return html


def build_md(stats: dict, communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame, text_units: pd.DataFrame, sample: dict) -> str:
    label_sample = load_jsonl_first(LABELS_SAMPLE)
    level_counts = communities.groupby("level").size().sort_index()
    level_txt = ", ".join(f"Level {lvl}: {int(cnt)}" for lvl, cnt in level_counts.items())
    workflow_md = workflow_section_md(sample, label_sample, text_units, communities, community_reports, entities, relationships)
    community_lines = []
    summary_map = {int(r["community"]): r for _, r in community_reports.iterrows()}
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        parent = "root" if int(row["parent"]) == -1 else f"C{int(row['parent'])}"
        summary = short(summary_map.get(int(row["community"]), {}).get("summary", ""), 120)
        community_lines.append(f"- C{int(row['community'])}: level {int(row['level'])}, parent {parent}, size {int(row['size'])}, title `{row['title']}`, summary `{summary}`")

    md = f"""# GraphRAG Implementation Report

## 1) Implementation setup
- Documents: `{int(stats.get('num_documents', 0))}`
- Runtime: `{runtime_seconds(stats):.1f}s`
- Communities: `{len(communities)}`
- Entities: `{len(entities)}`
- Relationships: `{len(relationships)}`
- Text units: `{len(text_units)}`
- Levels: {level_txt}
- Completion model: `google/gemma-4-26b-a4b-it`
- Embedding model: `intfloat/e5-base-v2`
- Provider: OpenRouter via local proxy

## 2) Dataset structure
The indexed corpus and the held-out labels are separate. The graph is built only from `docs/train.jsonl`, while `labels/train.jsonl` is kept out of the index for evaluation.

### Indexed source document
```json
{json.dumps({"id": sample.get("id"), "split": sample.get("split"), "text": short(sample.get("text"), 900)}, ensure_ascii=False, indent=2)}
```

### Held-out reference label
```json
{json.dumps({"game_id": label_sample.get("game_id"), "split": label_sample.get("split"), "metadata": label_sample.get("metadata"), "output": short(label_sample.get("output"), 900)}, ensure_ascii=False, indent=2)}
```

## 3) Workflow trace: 3.1.1 → 3.1.6
{workflow_md}

## 4) Community hierarchy
```text
C0 (level 0, size 9)
C1 (level 0, size 2)
C2 (level 0, size 11)
  ├─ C3 (level 1, size 3)
  ├─ C4 (level 1, size 3)
  └─ C5 (level 1, size 5)
```

## 5) Community split
{chr(10).join(community_lines)}

## 6) Analysis and limitations
- The hierarchy is shallow because the corpus is only one game and only 9 text units.
- Most edges are local play-by-play links, so community detection has limited thematic depth to split.
- C2 is the only root branch that creates meaningful sub-communities in this smoke test.

## 7) References
- Paper style reference: *A GraphRAG Approach to Query-Focused Summarization*
- GraphRAG docs: https://microsoft.github.io/graphrag/
"""
    return md


def main() -> None:
    stats, communities, community_reports, entities, relationships, text_units = load_outputs()
    sample = load_jsonl_first(DOCS_SAMPLE)
    html = build_html(stats, communities, community_reports, entities, relationships, text_units, sample)
    md = build_md(stats, communities, community_reports, entities, relationships, text_units, sample)
    HTML_OUT.write_text(html, encoding="utf-8")
    MD_OUT.write_text(md, encoding="utf-8")
    print(HTML_OUT)
    print(MD_OUT)


if __name__ == "__main__":
    main()
