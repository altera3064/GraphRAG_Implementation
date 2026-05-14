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

DATASET = ROOT / "preprocessed_qfs" / "docs" / "train.jsonl"
HTML_OUT = REPORTS / "graphrag_implementation_report_kor.html"
MD_OUT = REPORTS / "graphrag_implementation_report_kor.md"


def load_jsonl_first(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def short(text: object, limit: int = 220) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def runtime_seconds(stats: dict) -> float:
    total = float(stats.get("total_runtime") or 0)
    if total > 0:
        return total
    workflows = stats.get("workflows", {})
    return sum(float(v.get("overall", 0)) for v in workflows.values())


def td(value: object) -> str:
    return escape(str(value))


def table(headers: list[str], rows: list[list[object]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        body_rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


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
        row_dict = row.to_dict()
        lookup[str(row_dict["id"]).upper()] = row_dict
        lookup[str(row_dict["title"]).upper()] = row_dict
    return lookup


def relation_lookup(relationships: pd.DataFrame) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    for _, row in relationships.iterrows():
        row_dict = row.to_dict()
        lookup[str(row_dict["id"]).upper()] = row_dict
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

    nodes = list(node_keys.values())
    node_key_set = set(node_keys.keys())
    edges: list[dict] = []

    def find_node_key(value: object) -> str | None:
        if value is None:
            return None
        candidate = str(value).upper()
        if candidate in node_key_set:
            return candidate
        ent = ent_lookup.get(candidate)
        if ent is not None:
            k1 = str(ent.get("id", "")).upper()
            k2 = str(ent.get("title", "")).upper()
            if k1 in node_key_set:
                return k1
            if k2 in node_key_set:
                return k2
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
    groups = []
    palette = ["#ef4444", "#06b6d4", "#8b5cf6", "#f59e0b", "#22c55e", "#ec4899"]
    centers = [
        {"x": 250, "y": 190},
        {"x": 560, "y": 180},
        {"x": 405, "y": 455},
        {"x": 710, "y": 430},
    ]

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


def tree_svg(communities: pd.DataFrame) -> str:
    roots = communities[communities["level"] == 0].sort_values("human_readable_id")
    children = communities[communities["level"] == 1].sort_values("human_readable_id")
    root_positions = {int(r["community"]): x for r, x in zip(roots.to_dict("records"), [160, 420, 680])}
    child_positions = {int(r["community"]): x for r, x in zip(children.to_dict("records"), [330, 520, 710])}

    parts = [
        '<svg viewBox="0 0 840 290" class="tree-svg" aria-label="community hierarchy">',
        '<rect x="0" y="0" width="840" height="290" rx="22" fill="#fbfcff" stroke="#e5e7ef"/>',
        '<line x1="160" y1="88" x2="680" y2="88" stroke="#94a3b8" stroke-width="2"/>',
    ]

    for _, row in roots.iterrows():
        cid = int(row["community"])
        x = root_positions[cid]
        parts.append(f'<line x1="{x}" y1="88" x2="{x}" y2="128" stroke="#94a3b8" stroke-width="2"/>')
        parts.append(f'<circle cx="{x}" cy="72" r="18" fill="#1d4ed8"/>')
        parts.append(f'<text x="{x}" y="76" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">C{cid}</text>')
        parts.append(f'<text x="{x}" y="156" text-anchor="middle" fill="#0f172a" font-size="13" font-weight="600">L0 · {int(row["size"])} nodes</text>')
    for _, row in children.iterrows():
        cid = int(row["community"])
        x = child_positions[cid]
        parent_x = 680 if int(row["parent"]) == 2 else 420
        parts.append(f'<line x1="{parent_x}" y1="88" x2="{x}" y2="128" stroke="#94a3b8" stroke-width="2"/>')
        parts.append(f'<line x1="{x}" y1="128" x2="{x}" y2="168" stroke="#94a3b8" stroke-width="2"/>')
        parts.append(f'<circle cx="{x}" cy="128" r="16" fill="#22c55e"/>')
        parts.append(f'<text x="{x}" y="132" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">C{cid}</text>')
        parts.append(f'<text x="{x}" y="196" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="600">L1 · {int(row["size"])} nodes</text>')

    parts.append("</svg>")
    return "".join(parts)


def entity_relation_cards(communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame) -> str:
    ent_lookup = entity_lookup(entities)
    rel_lookup = relation_lookup(relationships)
    report_map = {int(r["community"]): r for _, r in community_reports.iterrows()}
    cards = []
    for cid in [3, 4, 5]:
        row = communities[communities["community"] == cid].iloc[0]
        rep = report_map.get(cid)
        nodes, edges = extract_graph_for_community(row, ent_lookup, rel_lookup)
        nodes = sorted(nodes, key=lambda d: (-d["degree"], -d["frequency"]))[:5]
        edges = sorted(edges, key=lambda d: -d["weight"])[:5]

        lines = [f"C{cid} · {rep['title'] if rep is not None else row['title']}"]
        for n in nodes:
            lines.append(f"├─ {n['label']} ({n['type']}, degree={n['degree']}, freq={n['frequency']})")
            for e in edges:
                if e["source"] == n["id"] or e["target"] == n["id"]:
                    src = ent_lookup.get(e["source"], {}).get("title", e["source"])
                    tgt = ent_lookup.get(e["target"], {}).get("title", e["target"])
                    lines.append(f"│  └─ relation: {short(src, 18)} → {short(tgt, 18)}")
        if len(lines) == 1:
            lines.append("├─ (표시할 엔티티/관계가 충분하지 않음)")
        cards.append(
            f"""
            <div class="card">
              <h3>C{cid} · {td(rep['title'] if rep is not None else row['title'])}</h3>
              <div class="meta-line">Level {int(row['level'])} · Size {int(row['size'])} · top entities and relations shown as a tree</div>
              <pre>{escape(chr(10).join(lines))}</pre>
            </div>
            """
        )
    return '<div class="grid3">' + "".join(cards) + "</div>"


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
      groups.forEach((g, i) => {{
        const c = g.center;
        groupCenters[g.id] = {{ x: c.x, y: c.y }};
        g.nodes.forEach((n) => nodes.push({{ ...n, groupTitle: g.title, groupId: g.id, groupColor: g.color }}));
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
        .attr("fill-opacity", 0.82)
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
          .attr("y", c.y - 92)
          .attr("text-anchor", "middle")
          .attr("font-size", 13)
          .attr("font-weight", 700)
          .attr("fill", g.color)
          .text(`${{g.id}} · ${{g.title}}`);
        svg.append("text")
          .attr("x", c.x)
          .attr("y", c.y - 72)
          .attr("text-anchor", "middle")
          .attr("font-size", 11)
          .attr("fill", "#64748b")
          .text(`size ${{g.nodes.length}} nodes / ${{g.edges.length}} links`);
      }});

      const simulation = d3.forceSimulation(nodes)
        .force("link", d3.forceLink(links).id((d) => d.id).distance(34).strength(0.4))
        .force("charge", d3.forceManyBody().strength(-62))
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


def graph_card(title: str, subtitle: str, panel_id: str, graph_var: str, caption: str) -> str:
    return f"""
    <div class="card">
      <h3>{escape(title)}</h3>
      <p class="muted">{escape(subtitle)}</p>
      <div id="{panel_id}"></div>
      <div class="caption">{escape(caption)}</div>
    </div>
    """


def build_html(stats: dict, communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame, text_units: pd.DataFrame, sample: dict) -> str:
    ent_lookup = entity_lookup(entities)
    rel_lookup = relation_lookup(relationships)
    graph0 = community_level_graph(0, communities, ent_lookup, rel_lookup)
    graph1 = community_level_graph(1, communities, ent_lookup, rel_lookup)
    graph0_json = json.dumps(graph0, ensure_ascii=False)
    graph1_json = json.dumps(graph1, ensure_ascii=False)
    level_counts = communities.groupby("level").size().sort_index()
    chips = "".join(f"<span class=\"chip\">Level {lvl}: {int(cnt)}</span>" for lvl, cnt in level_counts.items())
    runtime = runtime_seconds(stats)
    total_tokens = int(text_units["n_tokens"].sum()) if "n_tokens" in text_units.columns else 0
    summary_map = {int(r["community"]): r for _, r in community_reports.iterrows()}

    exp_rows = [
        ["Documents", stats.get("num_documents", 0), "train split의 단일 경기 문서"],
        ["Text units", len(text_units), "play-by-play를 1200 토큰 단위로 분할"],
        ["Entities", len(entities), "선수/팀/이벤트 중심 엔티티"],
        ["Relationships", len(relationships), "스코어, 어시스트, 리바운드, 교체, 파울 연결"],
        ["Communities", len(communities), "level 0 = 3, level 1 = 3"],
        ["Runtime", f"{runtime:.1f}s", "community report 생성이 가장 오래 걸림"],
        ["Completion model", "google/gemma-4-26b-a4b-it", "OpenRouter 경유"],
        ["Embedding model", "intfloat/e5-base-v2", "OpenRouter 경유"],
    ]
    exp_table = table(["항목", "값", "설명"], [[td(c) for c in row] for row in exp_rows])

    doc_schema = {
        "metadata": {
            "game_id": "gsw-vs-bos-0022300872",
            "split": "train",
            "home_team": "Boston Celtics",
            "away_team": "Golden State Warriors",
            "time": "2024-03-03T15:30:00Z",
            "home_players": ["Jayson Tatum", "Jaylen Brown", "Jrue Holiday"],
            "away_players": ["Stephen Curry", "Draymond Green", "Kevon Looney"],
        },
        "input": "play-by-play sequence of the entire game",
        "output": "human-written summary of the game",
    }

    community_rows = []
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        community_rows.append(
            [
                f"C{int(row['community'])}",
                td(int(row["level"])),
                td("root" if int(row["parent"]) == -1 else f"C{int(row['parent'])}"),
                td(int(row["size"])),
                td(row["title"]),
                td(short(summary_map.get(int(row["community"]), {}).get("summary", ""), 180)),
            ]
        )
    community_table = table(["Community", "Level", "Parent", "Size", "Title", "Summary"], community_rows)

    root_titles = ", ".join(f"C{int(r.community)}" for _, r in communities[communities["level"] == 0].sort_values("human_readable_id").iterrows())
    child_titles = ", ".join(f"C{int(r.community)}" for _, r in communities[communities["level"] == 1].sort_values("human_readable_id").iterrows())

    text_unit_cards = []
    for _, row in text_units.head(3).iterrows():
        text_unit_cards.append(
            f"""
            <div class="sample">
              <h4>Text Unit {int(row['human_readable_id'])}</h4>
              <div class="meta">tokens {int(row['n_tokens'])} · entities {len(row['entity_ids'])} · relationships {len(row['relationship_ids'])}</div>
              <div class="body">{escape(short(row['text'], 520))}</div>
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
        if isinstance(findings, list) and findings:
            finding = findings[0].get("summary", "")
        else:
            finding = ""
        summary_cards.append(
            f"""
            <div class="sample">
              <h4>C{int(row['community'])} · {escape(str(row['title']))}</h4>
              <div class="meta">level {int(row['level'])} · size {int(row['size'])} · rank {row.get('rank', '')}</div>
              <div class="body"><b>Summary:</b> {escape(short(row['summary'], 220))}</div>
              <div class="body" style="margin-top:6px;"><b>Finding:</b> {escape(short(finding, 180))}</div>
            </div>
            """
        )
    summary_html = '<div class="grid2">' + "".join(summary_cards) + "</div>"

    analysis = f"""
    <div class="grid2">
      <div class="card">
        <h3>이 결과가 이렇게 나온 이유</h3>
        <ul>
          <li>코퍼스가 단일 경기이기 때문에, dataset-wide topic 대신 team/player/action 중심 community가 형성됩니다.</li>
          <li>play-by-play는 서술형 문서가 아니라 사건 로그이므로, 관계는 주로 assist, rebound, foul, substitution, steal 같은 행동 연결로 나타납니다.</li>
          <li>상위 커뮤니티는 Celtics / Warriors 같은 팀 축으로 모이고, 하위 커뮤니티는 특정 선수 묶음과 교체 체인으로 쪼개집니다.</li>
          <li>특히 C2가 허브처럼 보이는 이유는 그 안에 교체/벤치/드라이브/패스 이벤트가 많이 연결되어 있기 때문입니다.</li>
        </ul>
      </div>
      <div class="card">
        <h3>논문 그림과 어떻게 대응되나</h3>
        <ul>
          <li>논문 appendix의 root communities / sub-communities 그림을, 우리는 실제 entity graph를 level별로 분리해 재현했습니다.</li>
          <li>왼쪽 패널은 level 0, 오른쪽 패널은 level 1로 두어 계층이 내려가며 cluster가 어떻게 좁혀지는지 보이게 했습니다.</li>
          <li>각 패널에서 node 색은 community, node 크기는 degree + frequency, edge는 실제 relationship을 의미합니다.</li>
          <li>community tree는 C0/C1/C2와 C3/C4/C5의 parent-child 관계를 한눈에 읽을 수 있게 배치했습니다.</li>
        </ul>
      </div>
    </div>
    """

    limitations = """
    <div class="grid2">
      <div class="card">
        <h3>한계점</h3>
        <ul>
          <li>현재는 10k 토큰 smoke corpus라 그래프가 작고, 깊은 계층 분해를 보기 어렵습니다.</li>
          <li>논문처럼 C0~C3까지 풍부하게 내려가는 구조가 아니라, 실험적으로 2레벨만 뚜렷합니다.</li>
          <li>시각화는 실제 관계를 기반으로 했지만, 데이터가 작아 패널 간 밀도 차이가 큽니다.</li>
          <li>full train 전체를 넣으면 훨씬 논문에 가까운 multi-level decomposition이 나올 가능성이 큽니다.</li>
        </ul>
      </div>
      <div class="card">
        <h3>다음에 해볼 것</h3>
        <ul>
          <li>train 전체를 넣고 level별 커뮤니티 수와 밀도 변화 비교</li>
          <li>validation/test를 분리해 query-focused summarization 평가 파이프라인 연결</li>
          <li>커뮤니티 summary를 질문 단위로 확인해서 실제 요약이 어떤 정보를 끌어오는지 점검</li>
          <li>community 간 overlap이 어떻게 생기는지 한 번 더 추적</li>
        </ul>
      </div>
    </div>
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
    ul {{ margin:8px 0 0 20px; }}
  </style>
</head>
<body>
<main>
  <section class="hero">
    <h1>GraphRAG Implementation Report</h1>
    <p>이 문서는 논문 내용을 옮기는 대신, 논문이 보여준 설명 방식과 그림 스타일을 참고해서 <b>우리가 직접 구현한 NBA GraphRAG smoke test</b>를 정리한 리포트입니다. 핵심은 one-game 코퍼스에서 community가 어떻게 나뉘었는지, level 0과 level 1에서 entity / relationship이 어떤 모양으로 묶였는지를 실제 결과 기준으로 보여주는 데 있습니다.</p>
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

  <section class="section">
    <h2>1) 구현 환경</h2>
    <p class="lead">현재 실험은 10k 토큰 내외의 smoke corpus로 돌린 결과입니다. GraphRAG는 play-by-play 문서를 text unit으로 나누고, entity / relationship을 뽑아 그래프를 만든 뒤, Leiden 계열 커뮤니티 분해를 통해 level별 그룹을 만듭니다.</p>
    {exp_table}
  </section>

  <section class="section">
    <h2>2) 데이터셋 구조</h2>
    <p class="lead">원본 레코드는 metadata, input, output으로 되어 있고, 이번 구현에서는 metadata + input만 인덱싱에 사용했습니다. output은 평가/비교용으로 따로 유지하는 편이 안전합니다.</p>
    <div class="grid2">
      <div class="card">
        <h3>원본 레코드 예시</h3>
        <pre>{escape(json.dumps(doc_schema, ensure_ascii=False, indent=2))}</pre>
      </div>
      <div class="card">
        <h3>전처리 포인트</h3>
        <ul>
          <li>metadata는 경기 ID, 팀, 시각, 선수 정보를 담습니다.</li>
          <li>input은 play-by-play 사건 로그입니다.</li>
          <li>output은 사람이 쓴 요약이므로 인덱싱 본문에 넣지 않습니다.</li>
          <li>이렇게 분리해야 query-focused summarization에서 정답 누수를 줄일 수 있습니다.</li>
        </ul>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>3) Community hierarchy</h2>
    <p class="lead">level 0에는 3개 커뮤니티, level 1에는 3개 sub-community가 있습니다. 작은 코퍼스라 깊이는 얕지만, parent-child 관계는 선명합니다.</p>
    {tree_svg(communities)}
    <div class="figure-caption">(a) Root communities at level 0 and their one-step descendants at level 1. 논문 그림처럼 계층은 유지하되, 실제 구현 결과에 맞게 단일 경기의 구조를 보여줍니다.</div>
  </section>

  <section class="section">
    <h2>4) Level-wise community graphs</h2>
    <p class="lead">아래 두 패널은 실제 entity graph를 level별로 분리해 재현한 것입니다. 왼쪽은 root communities(level 0), 오른쪽은 sub-communities(level 1)입니다. node 색은 community, node 크기는 degree와 frequency, edge는 실제 relationship을 의미합니다.</p>
    <div class="panel-wrap">
      <div class="panel">
        <h3>(a) Root communities at level 0</h3>
        <p>각 root community 안에서 선수, 팀, 이벤트 엔티티가 어떻게 묶이는지 보여줍니다.</p>
        <div id="graph0"></div>
      </div>
      <div class="panel">
        <h3>(b) Sub-communities at level 1</h3>
        <p>level 1에서는 특정 선수군과 교체/어시스트 체인이 더 선명하게 드러납니다.</p>
        <div id="graph1"></div>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>5) Entity / Relationship tree examples</h2>
    <p class="lead">아래는 각 하위 community에서 상위 entity와 relationship을 조금 더 읽기 쉽게 트리 형태로 정리한 예시입니다.</p>
    {entity_relation_cards(communities, community_reports, entities, relationships)}
  </section>

  <section class="section">
    <h2>6) Community summaries</h2>
    <p class="lead">community summary는 broad theme보다 구체적인 선수 묶음과 플레이 패턴을 요약하는 쪽으로 나옵니다.</p>
    <div class="grid2">
      {"".join(
        f"""
        <div class="sample">
          <h4>C{int(row['community'])} · {escape(str(row['title']))}</h4>
          <div class="meta">level {int(row['level'])} · size {int(row['size'])}</div>
          <div class="body"><b>Summary:</b> {escape(short(row['summary'], 220))}</div>
        </div>
        """
        for _, row in community_reports.sort_values(["level", "community"]).iterrows()
      )}
    </div>
  </section>

  <section class="section">
    <h2>7) Text units</h2>
    <p class="lead">텍스트 유닛은 실제 그래프 추출의 입력 단위입니다. 이번 smoke corpus에서는 한 경기의 play-by-play를 9개 text unit으로 분할했습니다.</p>
    <div class="grid2">
      {"".join(
        f"""
        <div class="sample">
          <h4>Text Unit {int(row['human_readable_id'])}</h4>
          <div class="meta">tokens {int(row['n_tokens'])} · entities {len(row['entity_ids'])} · relationships {len(row['relationship_ids'])}</div>
          <div class="body">{escape(short(row['text'], 500))}</div>
        </div>
        """
        for _, row in text_units.head(3).iterrows()
      )}
    </div>
  </section>

  <section class="section">
    <h2>8) 결과 해석</h2>
    {analysis}
  </section>

  <section class="section">
    <h2>9) 한계점과 다음 단계</h2>
    {limitations}
  </section>

  <section class="section">
    <h2>10) 대표 엔티티 / 관계</h2>
    <div class="grid3">
      {"".join(
        f"""
        <div class="card">
          <h3>{escape(str(row['title']))}</h3>
          <div class="meta-line"><span class="badge">{escape(str(row['type']))}</span> frequency {int(row['frequency'])} · degree {int(row['degree'])}</div>
          <p>{escape(short(row['description'], 160))}</p>
        </div>
        """
        for _, row in entities.sort_values(["degree", "frequency"], ascending=False).head(6).iterrows()
      )}
    </div>
    <div style="height:14px"></div>
    <div class="grid3">
      {"".join(
        f"""
        <div class="card">
          <h3>{escape(str(row['source']))} → {escape(str(row['target']))}</h3>
          <div class="meta-line"><span class="badge">weight {float(row['weight']):.1f}</span> combined degree {int(row['combined_degree'])}</div>
          <p>{escape(short(row['description'], 160))}</p>
        </div>
        """
        for _, row in relationships.sort_values(["weight", "combined_degree"], ascending=False).head(6).iterrows()
      )}
    </div>
  </section>

  <section class="section">
    <h2>11) References</h2>
    <ul>
      <li>Paper idea used for style reference: <i>A GraphRAG Approach to Query-Focused Summarization</i></li>
      <li>GraphRAG docs: https://microsoft.github.io/graphrag/</li>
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
</html>"""

    return html


def build_md(stats: dict, communities: pd.DataFrame, community_reports: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame, text_units: pd.DataFrame, sample: dict) -> str:
    level_counts = communities.groupby("level").size().sort_index()
    level_txt = ", ".join(f"Level {lvl}: {int(cnt)}" for lvl, cnt in level_counts.items())
    community_lines = []
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        parent = "root" if int(row["parent"]) == -1 else f"C{int(row['parent'])}"
        community_lines.append(f"- C{int(row['community'])}: level {int(row['level'])}, parent {parent}, size {int(row['size'])}, title `{row['title']}`")

    md = f"""# GraphRAG Implementation Report

## 핵심 수치
- Documents: `{int(stats.get('num_documents', 0))}`
- Runtime: `{runtime_seconds(stats):.1f}s`
- Communities: `{len(communities)}`
- Entities: `{len(entities)}`
- Relationships: `{len(relationships)}`
- Text units: `{len(text_units)}`
- Levels: {level_txt}

## 구현 환경
- one-game NBA smoke corpus
- chunk size: `1200`
- overlap: `100`
- completion: `google/gemma-4-26b-a4b-it`
- embedding: `intfloat/e5-base-v2`
- provider: OpenRouter via local proxy

## 데이터셋 구조
원본 레코드는 `metadata`, `input`, `output` 구조이고, 이번 인덱싱에는 `metadata + input`만 사용했다.

```json
{json.dumps(sample, ensure_ascii=False, indent=2)}
```

## Community split
{chr(10).join(community_lines)}

## Community hierarchy
```text
C0 (level 0, size 9)
C1 (level 0, size 2)
C2 (level 0, size 11)
  └─ C3 (level 1, size 3)
  └─ C4 (level 1, size 3)
  └─ C5 (level 1, size 5)
```

## 해석
- level 0는 팀/선수군 축이 강하게 남아 있다.
- level 1은 교체 체인, 어시스트 체인, 벤치 라인업 패턴이 더 선명하다.
- 커뮤니티 summary는 broad theme보다 구체적인 선수 묶음과 이벤트 패턴을 잘 담는다.
- 데이터가 단일 경기라서 논문처럼 깊은 C0-C3 구조가 아니라 얕은 2레벨 구조로 끝난다.

## References
- Paper style reference: *A GraphRAG Approach to Query-Focused Summarization*
"""
    return md


def main() -> None:
    stats, communities, community_reports, entities, relationships, text_units = load_outputs()
    sample = load_jsonl_first(DATASET)
    html = build_html(stats, communities, community_reports, entities, relationships, text_units, sample)
    md = build_md(stats, communities, community_reports, entities, relationships, text_units, sample)
    HTML_OUT.write_text(html, encoding="utf-8")
    MD_OUT.write_text(md, encoding="utf-8")
    print(HTML_OUT)
    print(MD_OUT)


if __name__ == "__main__":
    main()
