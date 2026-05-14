from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd


BASE = Path(r"C:\Users\Doohee Cho\Desktop\github\graphrag\workspace\output")
OUT = Path(r"C:\Users\Doohee Cho\Desktop\github\graphrag\workspace\reports")
OUT.mkdir(parents=True, exist_ok=True)


def one_line(value: object, limit: int = 220) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def card(title: str, body: str) -> str:
    return f"""
    <div class="card">
      <h3>{escape(title)}</h3>
      <div class="body">{body}</div>
    </div>
    """


def main() -> None:
    stats = json.loads((BASE / "stats.json").read_text(encoding="utf-8"))
    communities = pd.read_parquet(BASE / "communities.parquet")
    reports = pd.read_parquet(BASE / "community_reports.parquet")
    entities = pd.read_parquet(BASE / "entities.parquet")
    rels = pd.read_parquet(BASE / "relationships.parquet")
    texts = pd.read_parquet(BASE / "text_units.parquet")

    levels = communities.groupby("level").size().to_dict()
    root_comms = communities[communities["level"] == 0].sort_values("human_readable_id")
    child_comms = communities[communities["level"] == 1].sort_values("human_readable_id")
    report_map = {int(r.community): r for _, r in reports.iterrows()}

    comm_rows = []
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        cid = int(row["community"])
        rep = report_map.get(cid)
        comm_rows.append(
            {
                "community": f"C{cid}",
                "level": int(row["level"]),
                "parent": "root" if int(row["parent"]) == -1 else f"C{int(row['parent'])}",
                "size": int(row["size"]),
                "title": row["title"],
                "summary": one_line(rep["summary"]) if rep is not None else "",
            }
        )

    mermaid_lines = ["flowchart TB"]
    for _, row in root_comms.iterrows():
        cid = int(row["community"])
        mermaid_lines.append(f'  C{cid}["C{cid}<br/>Level 0<br/>Size {int(row["size"])}"]')
        for _, crow in child_comms[child_comms["parent"] == cid].iterrows():
            ccid = int(crow["community"])
            mermaid_lines.append(f'  C{cid} --> C{ccid}')
            mermaid_lines.append(f'  C{ccid}["C{ccid}<br/>Level 1<br/>Size {int(crow["size"])}"]')
    mermaid_text = "\n".join(mermaid_lines)

    top_entities = entities.sort_values(["degree", "frequency"], ascending=False).head(12)
    top_rels = rels.sort_values(["weight", "combined_degree"], ascending=False).head(12)
    report_examples = reports.sort_values(["level", "community"])

    community_rows_html = "\n".join(
        f"<tr><td><b>{r['community']}</b></td><td>{r['level']}</td><td>{r['parent']}</td><td>{r['size']}</td><td>{escape(str(r['title']))}</td><td>{escape(str(r['summary']))}</td></tr>"
        for r in comm_rows
    )
    entity_cards_html = "\n".join(
        f"<div class='card'><h3>{escape(str(row['title']))}</h3><div class='muted'><span class='badge'>{escape(str(row['type']))}</span>freq={int(row['frequency'])} · degree={int(row['degree'])}</div><p>{escape(one_line(row['description'],180))}</p></div>"
        for _, row in top_entities.iterrows()
    )
    rel_cards_html = "\n".join(
        f"<div class='card'><h3>{escape(str(row['source']))} → {escape(str(row['target']))}</h3><div class='muted'><span class='badge'>weight {float(row['weight']):.1f}</span>combined degree={int(row['combined_degree'])}</div><p>{escape(one_line(row['description'],220))}</p></div>"
        for _, row in top_rels.iterrows()
    )
    summary_cards_html = "\n".join(
        f"<div class='sample'><h4>C{int(row['community'])} · {escape(str(row['title']))}</h4><div class='meta'>level {int(row['level'])} · size {int(row['size'])} · rank {row['rank']}</div><div class='body'><b>요약:</b> {escape(one_line(row['summary'],210))}</div><div class='body' style='margin-top:6px;'><b>대표 finding:</b> {escape(one_line((row['findings'][0]['summary'] if len(row['findings']) else ''),170))}</div></div>"
        for _, row in report_examples.iterrows()
    )
    root_tree_lines = []
    for _, r in root_comms.iterrows():
        root_tree_lines.append(f"C{int(r.community)} (level 0, size {int(r.size)})")
        for _, crow in child_comms[child_comms["parent"] == int(r.community)].iterrows():
            root_tree_lines.append(f"  └─ C{int(crow.community)} (level 1, size {int(crow.size)})")
    tree_text = "\n".join(root_tree_lines)

    md = []
    md.append("# GraphRAG Smoke Test Report")
    md.append("")
    md.append(f"- Documents: `{stats['num_documents']}`")
    md.append(f"- Runtime: `{round(stats['total_runtime'], 1)}s`")
    md.append(f"- Communities: `{len(communities)}`")
    md.append(f"- Entities: `{len(entities)}`")
    md.append(f"- Relationships: `{len(rels)}`")
    md.append(f"- Text units: `{len(texts)}`")
    md.append("")
    md.append("## Community split")
    md.append("| Community | Level | Parent | Size | Title | Summary |")
    md.append("|---|---:|---|---:|---|---|")
    for r in comm_rows:
        md.append(
            f"| {r['community']} | {r['level']} | {r['parent']} | {r['size']} | {r['title']} | {r['summary']} |"
        )
    md.append("")
    md.append("## Hierarchy")
    for _, row in root_comms.iterrows():
        cid = int(row["community"])
        md.append(f"- `C{cid}` (level 0, size {int(row['size'])})")
        kids = child_comms[child_comms["parent"] == cid]
        for _, crow in kids.iterrows():
            md.append(f"  - `C{int(crow['community'])}` (level 1, size {int(crow['size'])})")
    md.append("")
    md.append("## Top entities")
    for _, row in top_entities.iterrows():
        md.append(
            f"- **{row['title']}** ({row['type']}): {one_line(row['description'], 120)} `freq={int(row['frequency'])} degree={int(row['degree'])}`"
        )
    md.append("")
    md.append("## Top relationships")
    for _, row in top_rels.iterrows():
        md.append(
            f"- **{row['source']} -> {row['target']}**: {one_line(row['description'], 140)} `weight={float(row['weight']):.1f}`"
        )
    md.append("")
    md.append("## Community summary examples")
    for _, row in report_examples.iterrows():
        findings = row["findings"]
        finding_summary = findings[0]["summary"] if len(findings) else ""
        md.append(f"### C{int(row['community'])} - {row['title']}")
        md.append(f"- Summary: {one_line(row['summary'], 220)}")
        md.append(f"- Finding: {one_line(finding_summary, 160)}")
        md.append("")
    md.append("## Analysis notes")
    md.append("- 이 smoke test는 한 경기 기반이라 계층이 깊지 않고, 팀/선수/교체 체인 중심으로 묶였습니다.")
    md.append("- entity는 주로 팀명과 선수명, relationship은 교체/어시스트/리바운드/스틸/파울/득점 이벤트입니다.")
    md.append("- 논문보다 훨씬 작은 코퍼스라 커뮤니티가 넓게 퍼지기보다 좁고 구체적으로 생깁니다.")
    md.append("- 아래 레벨의 unit 수가 크지 않은 것은 데이터 크기와 구조적 다양성이 작기 때문입니다.")
    md.append("")
    md.append("## Representative files")
    md.append("- `workspace/output/stats.json`")
    md.append("- `workspace/output/communities.parquet`")
    md.append("- `workspace/output/community_reports.parquet`")
    md.append("- `workspace/output/entities.parquet`")
    md.append("- `workspace/output/relationships.parquet`")
    md.append("- `workspace/output/text_units.parquet`")
    (OUT / "graphrag_smoke_report.md").write_text("\n".join(md), encoding="utf-8")

    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GraphRAG Smoke Report</title>
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
  <style>
    :root {{
      --bg:#f5f7fb; --card:#fff; --text:#1b1f2a; --muted:#667085; --line:#e5e7ef;
      --accent:#334155; --accent2:#4f46e5; --soft:#eef2ff;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--text); font-family:"Segoe UI","Apple SD Gothic Neo",Arial,sans-serif; line-height:1.55; }}
    main {{ max-width:1360px; margin:0 auto; padding:28px 20px 64px; }}
    .hero {{
      background:linear-gradient(135deg,#0f172a,#1e293b 48%,#312e81); color:#fff; border-radius:24px; padding:28px 30px;
      box-shadow:0 18px 42px rgba(15,23,42,.18);
    }}
    .hero h1 {{ margin:0 0 10px; font-size:34px; }}
    .hero p {{ margin:0; color:rgba(255,255,255,.82); max-width:1000px; }}
    .stats {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:12px; margin-top:18px; }}
    .stat {{ background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.14); border-radius:16px; padding:12px 14px; }}
    .stat .label {{ font-size:12px; color:rgba(255,255,255,.7); }}
    .stat .value {{ font-size:24px; font-weight:700; margin-top:2px; }}
    .section {{
      margin-top:22px; background:var(--card); border:1px solid var(--line); border-radius:22px; padding:20px 22px;
      box-shadow:0 10px 28px rgba(15,23,42,.04);
    }}
    .section h2 {{ margin:0 0 10px; font-size:24px; }}
    .section p.lead {{ margin:0 0 12px; color:var(--muted); }}
    .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }}
    .chip {{ background:var(--soft); color:var(--accent2); border:1px solid #d7ddff; border-radius:999px; padding:6px 10px; font-size:13px; }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    .grid3 {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }}
    @media (max-width: 1100px) {{ .stats {{ grid-template-columns:repeat(3,minmax(0,1fr)); }} .grid2, .grid3 {{ grid-template-columns:1fr; }} }}
    .card {{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:16px; box-shadow:0 6px 18px rgba(15,23,42,.03); }}
    .card h3 {{ margin:0 0 8px; font-size:18px; }}
    .card .body {{ color:var(--text); }}
    .muted {{ color:var(--muted); }}
    table {{ width:100%; border-collapse:collapse; margin-top:10px; }}
    th,td {{ border-bottom:1px solid #edf0f6; padding:8px 10px; text-align:left; vertical-align:top; }}
    th {{ background:#fafbff; font-size:13px; color:#334155; }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; background:#eef2ff; color:#4338ca; font-size:12px; margin-right:6px; }}
    .tree {{ font-family:Consolas,Menlo,monospace; white-space:pre-wrap; background:#0b1220; color:#dce6ff; border-radius:16px; padding:16px; overflow:auto; }}
    .sample {{ background:#fbfcff; border:1px solid #edf0f6; border-radius:14px; padding:14px; }}
    .sample h4 {{ margin:0 0 6px; }}
    .sample .meta {{ font-size:12px; color:var(--muted); margin-bottom:8px; }}
    .sample .body {{ font-size:14px; }}
    .mermaid {{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:12px; overflow-x:auto; }}
    .note {{ color:var(--muted); font-size:13px; }}
  </style>
</head>
<body>
<main>
  <section class="hero">
    <h1>GraphRAG Smoke Test Report</h1>
    <p>10k 토큰 규모의 NBA smoke corpus를 인덱싱한 뒤 community 분할, entity/relationship 추출, community summary 생성을 한눈에 볼 수 있게 정리했습니다.</p>
    <div class="stats">
      <div class="stat"><div class="label">문서 수</div><div class="value">{stats['num_documents']}</div></div>
      <div class="stat"><div class="label">총 런타임</div><div class="value">{round(stats['total_runtime'],1)}s</div></div>
      <div class="stat"><div class="label">Communities</div><div class="value">{len(communities)}</div></div>
      <div class="stat"><div class="label">Entities</div><div class="value">{len(entities)}</div></div>
      <div class="stat"><div class="label">Relationships</div><div class="value">{len(rels)}</div></div>
      <div class="stat"><div class="label">Text Units</div><div class="value">{len(texts)}</div></div>
    </div>
    <div class="chips">{''.join(f'<span class=\"chip\">Level {k}: {v}</span>' for k, v in sorted(levels.items()))}</div>
  </section>

  <section class="section">
    <h2>1) Community Tree Diagram</h2>
    <p class="lead">논문 appendix 스타일처럼 상위-하위 분해를 그림으로 먼저 보여줍니다.</p>
    <div class="mermaid">{escape(mermaid_text)}</div>
    <div class="note" style="margin-top:10px;">이 데이터는 작아서 깊은 트리는 아니지만, 팀/교체/어시스트 기반의 2레벨 구조가 확인됩니다.</div>
  </section>

  <section class="section">
    <h2>2) Community Split</h2>
    <p class="lead">C0-C5 커뮤니티를 level, parent, size, summary 기준으로 요약했습니다.</p>
    <table>
      <tr><th>Community</th><th>Level</th><th>Parent</th><th>Size</th><th>Title</th><th>한국어 해석</th></tr>
      {community_rows_html}
    </table>
  </section>

  <section class="section">
    <h2>3) Hierarchy Snapshot</h2>
    <p class="lead">텍스트로도 계층을 같이 보면 어떤 부모 아래 어떤 하위 커뮤니티가 붙는지 빠르게 읽을 수 있습니다.</p>
    <div class="tree">{escape(tree_text)}</div>
  </section>

  <section class="section">
    <h2>4) Entity Cards</h2>
    <p class="lead">주요 entity를 카드 형태로 정리했습니다. 팀명과 선수명이 어떻게 그래프를 잡아먹는지 한 눈에 보입니다.</p>
    <div class="grid3">
      {entity_cards_html}
    </div>
  </section>

  <section class="section">
    <h2>5) Relationship Cards</h2>
    <p class="lead">관계는 주로 substitution, assist, rebound, steal, foul, score 같은 경기 이벤트로 구성됩니다.</p>
    <div class="grid2">
      {rel_cards_html}
    </div>
  </section>

  <section class="section">
    <h2>6) Community Summary Examples</h2>
    <p class="lead">요약은 짧게, 하지만 각 커뮤니티가 무엇을 잡아냈는지는 분명하게 보이도록 예시를 뽑았습니다.</p>
    <div class="grid2">
      {summary_cards_html}
    </div>
  </section>

  <section class="section">
    <h2>7) Korean Analysis</h2>
    <div class="grid2">
      <div class="card"><h3>왜 이런 구조가 나왔나</h3><p>이 smoke test는 한 경기 중심 코퍼스라서 논문처럼 큰 주제 덩어리로 깊게 쪼개지지 않습니다. 대신 선수, 교체, 어시스트, 리바운드, 파울 같은 경기 이벤트가 직접적인 연결 고리가 되어 community를 만들었습니다.</p><p>그래서 상위 레벨은 팀 단위, 하위 레벨은 특정 선수 교체 체인이나 어시스트 체인처럼 꽤 구체적인 패턴으로 모였습니다.</p></div>\n      <div class=\"card\"><h3>왜 hierarchy가 얕은가</h3><p>데이터가 작고, 텍스트가 스포츠 이벤트처럼 구조화되어 있어서 분할 가능한 topic 폭이 넓지 않습니다. 커뮤니티가 나뉘긴 했지만, 서로 다른 도메인으로 갈라질 만큼 복잡하지 않아서 level 0과 level 1에서 구조가 끝납니다.</p><p>즉, 결과가 이상한 게 아니라 데이터 성격에 맞는 자연스러운 결과입니다.</p></div>\n      <div class=\"card\"><h3>Entity / Relationship 해석</h3><p>Entity는 주로 팀명과 선수명이고, Relationship은 교체와 경기 이벤트로 귀결됩니다. 이 조합 덕분에 GraphRAG는 “누가 누구에게 어시스트했는가”, “누가 교체되었는가”, “어떤 선수군이 한 덩어리로 움직였는가”를 잘 잡아냅니다.</p></div>\n      <div class=\"card\"><h3>논문과 비교했을 때의 한계</h3><p>논문은 훨씬 큰 코퍼스에서 요약을 만들기 때문에 다층 community가 더 풍부하고 추상화 수준도 더 높습니다. 반면 이번 결과는 단일 경기 기반이라 요약이 구체적이고 전술적이며, 네트워크의 폭보다 이벤트의 밀도에 가깝습니다.</p></div>\n    </div>\n  </section>

  <section class="section">
    <h2>8) Limitations & Next Checks</h2>
    <div class="grid2">
      <div class="card"><h3>한계점</h3><ul><li>스모크 테스트라 community 트리가 충분히 깊지 않습니다.</li><li>한 경기 기반이라 topic diversity가 작습니다.</li><li>free model의 rate limit 영향이 있고, 이번엔 유료 조합으로 안정화했지만 규모가 커지면 다시 비용/성능을 봐야 합니다.</li><li>논문 수준의 다층 분해를 보려면 더 큰 코퍼스가 필요합니다.</li></ul></div>
      <div class="card"><h3>다음에 볼 포인트</h3><ul><li>level 0 / level 1에서 text unit 수와 entity degree의 관계</li><li>community size 대비 summary의 정보 밀도</li><li>어시스트/교체 체인이 커뮤니티 형성에 미치는 영향</li><li>논문 appendix 스타일로 더 큰 코퍼스에서 tree가 어떻게 깊어지는지</li></ul></div>
    </div>
  </section>
</main>
<script>mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose' }});</script>
</body>
</html>
"""
    (OUT / "graphrag_smoke_report_kor.html").write_text(html, encoding="utf-8")
    print(OUT / "graphrag_smoke_report.md")
    print(OUT / "graphrag_smoke_report_kor.html")


if __name__ == "__main__":
    main()
