from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd


ROOT = Path(r"C:\Users\Doohee Cho\Desktop\github\graphrag")
OUT = ROOT / "workspace" / "reports"
OUT.mkdir(parents=True, exist_ok=True)

OUTPUT = ROOT / "workspace" / "output"
DATASET = ROOT / "preprocessed_qfs" / "docs" / "train.jsonl"


def one_line(value: object, limit: int = 220) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def load_jsonl_first(path: Path) -> dict:
    line = path.read_text(encoding="utf-8").splitlines()[0]
    return json.loads(line)


def mermaid_escape(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def build_paper_setup_table() -> str:
    rows = [
        ("실험 1 코퍼스", "Podcast transcripts", "1669 × 600-token chunks, 100-token overlap, 약 1M tokens"),
        ("실험 1 코퍼스", "News articles", "3197 × 600-token chunks, 100-token overlap, 약 1.7M tokens"),
        ("비교 조건", "C0 / C1 / C2 / C3", "그래프 커뮤니티 계층의 서로 다른 level summaries"),
        ("비교 조건", "TS", "source text를 map-reduce로 직접 요약"),
        ("비교 조건", "SS", "vector RAG semantic search baseline"),
        ("평가 문항", "125 questions/dataset", "persona 기반으로 생성된 global sensemaking questions"),
        ("반복", "5 repeats", "pairwise comparison을 5회 반복 후 평균"),
        ("컨텍스트 윈도우", "8k tokens", "community summaries / answers / global answers에 동일 적용"),
        ("모델", "GPT-4-turbo", "공개 OpenAI endpoint로 indexing 및 answer generation"),
        ("컴퓨팅", "16GB RAM VM", "Intel Xeon Platinum 8171M, 2M TPM / 10k RPM"),
    ]
    html = ["<table><tr><th>항목</th><th>값</th><th>설명</th></tr>"]
    for a, b, c in rows:
        html.append(f"<tr><td>{escape(a)}</td><td><b>{escape(b)}</b></td><td>{escape(c)}</td></tr>")
    html.append("</table>")
    return "\n".join(html)


def build_paper_result_table() -> str:
    rows = [
        ("Podcast / C0", "34 units", "26,657 tokens", "2.6%"),
        ("Podcast / C1", "367 units", "225,756 tokens", "22.2%"),
        ("Podcast / C2", "969 units", "565,720 tokens", "55.8%"),
        ("Podcast / C3", "1,310 units", "746,100 tokens", "73.5%"),
        ("Podcast / TS", "1,669 units", "1,014,611 tokens", "100%"),
        ("News / C0", "55 units", "39,770 tokens", "2.3%"),
        ("News / C1", "555 units", "352,641 tokens", "20.7%"),
        ("News / C2", "1,797 units", "980,898 tokens", "57.4%"),
        ("News / C3", "2,142 units", "1,140,266 tokens", "66.8%"),
        ("News / TS", "3,197 units", "1,707,694 tokens", "100%"),
    ]
    html = ["<table><tr><th>Dataset / Condition</th><th>Units</th><th>Tokens</th><th>% of TS</th></tr>"]
    for a, b, c, d in rows:
        html.append(f"<tr><td>{escape(a)}</td><td>{escape(b)}</td><td>{escape(c)}</td><td>{escape(d)}</td></tr>")
    html.append("</table>")
    return "\n".join(html)


def build_claim_metrics_table() -> str:
    rows = [
        ("Average claims / answer", "Experiment 2 uses Claimify to extract factual claims from model answers"),
        ("Comprehensiveness", "Average number of claims extracted from an answer"),
        ("Diversity", "Average number of clusters after agglomerative clustering with complete linkage"),
        ("Distance metric", "1 - ROUGE-L"),
        ("Thresholds", "0.5 / 0.6 / 0.7 / 0.8"),
        ("Unique claims", "47,075 unique claims; ~31 claims per answer on average"),
        ("Alignment", "LLM-vote labels matched claim metrics about 78% (comprehensiveness) and 69-70% (diversity) when non-tie"),
    ]
    html = ["<table><tr><th>Metric</th><th>Meaning</th></tr>"]
    for a, b in rows:
        html.append(f"<tr><td><b>{escape(a)}</b></td><td>{escape(b)}</td></tr>")
    html.append("</table>")
    return "\n".join(html)


def build_community_table(communities: pd.DataFrame, reports: pd.DataFrame) -> str:
    report_map = {int(r.community): r for _, r in reports.iterrows()}
    rows = []
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        cid = int(row["community"])
        rep = report_map.get(cid)
        rows.append(
            {
                "community": f"C{cid}",
                "level": int(row["level"]),
                "parent": "root" if int(row["parent"]) == -1 else f"C{int(row['parent'])}",
                "size": int(row["size"]),
                "title": row["title"],
                "summary": one_line(rep["summary"]) if rep is not None else "",
            }
        )
    html = ["<table><tr><th>Community</th><th>Level</th><th>Parent</th><th>Size</th><th>Title</th><th>Summary</th></tr>"]
    for r in rows:
        html.append(
            f"<tr><td><b>{r['community']}</b></td><td>{r['level']}</td><td>{r['parent']}</td><td>{r['size']}</td><td>{escape(str(r['title']))}</td><td>{escape(str(r['summary']))}</td></tr>"
        )
    html.append("</table>")
    return "\n".join(html)


def build_community_tree(communities: pd.DataFrame) -> tuple[str, str]:
    roots = communities[communities["level"] == 0].sort_values("human_readable_id")
    children = communities[communities["level"] == 1].sort_values("human_readable_id")
    mermaid_lines = ["flowchart TB"]
    text_lines = []
    for _, root in roots.iterrows():
        cid = int(root["community"])
        mermaid_lines.append(f'  C{cid}["C{cid}<br/>Level 0<br/>Size {int(root["size"])}"]')
        text_lines.append(f"C{cid} (level 0, size {int(root['size'])})")
        for _, child in children[children["parent"] == cid].iterrows():
            ccid = int(child["community"])
            mermaid_lines.append(f"  C{cid} --> C{ccid}")
            mermaid_lines.append(f'  C{ccid}["C{ccid}<br/>Level 1<br/>Size {int(child["size"])}"]')
            text_lines.append(f"  └─ C{ccid} (level 1, size {int(child['size'])})")
    return "\n".join(mermaid_lines), "\n".join(text_lines)


def build_entity_relation_trees(communities: pd.DataFrame, reports: pd.DataFrame, entities: pd.DataFrame, rels: pd.DataFrame) -> str:
    report_map = {int(r.community): r for _, r in reports.iterrows()}
    entity_map = {row["id"]: row for _, row in entities.iterrows()}
    rel_map = {row["id"]: row for _, row in rels.iterrows()}
    target_ids = [3, 4, 5]
    cards = []
    for cid in target_ids:
        crow = communities[communities["community"] == cid].iloc[0]
        rep = report_map[cid]
        eids = list(crow["entity_ids"])
        rids = list(crow["relationship_ids"])
        ents = [entity_map[i] for i in eids if i in entity_map]
        rel_rows = [rel_map[i] for i in rids if i in rel_map]
        ents = sorted(ents, key=lambda r: (-int(r["degree"]), -int(r["frequency"])))[:4]
        rel_rows = sorted(rel_rows, key=lambda r: (-float(r["weight"]), -int(r["combined_degree"])))[:4]

        lines = [f"flowchart TB", f'  C{cid}["C{cid}<br/>{mermaid_escape(rep["title"])}"]']
        for i, er in enumerate(ents, start=1):
            label = mermaid_escape(f"{er['title']}\\n{one_line(er['description'], 40)}")
            lines.append(f'  E{cid}_{i}["{label}"]')
            lines.append(f"  C{cid} --> E{cid}_{i}")
        for j, rr in enumerate(rel_rows, start=1):
            label = mermaid_escape(f"{rr['source']} -> {rr['target']}\\n{one_line(rr['description'], 48)}")
            lines.append(f'  R{cid}_{j}["{label}"]')
            # Attach relation to the most relevant entity nodes if possible
            src = str(rr["source"]).upper()
            tgt = str(rr["target"]).upper()
            for i, er in enumerate(ents, start=1):
                if str(er["title"]).upper() in {src, tgt}:
                    lines.append(f"  E{cid}_{i} --> R{cid}_{j}")
        cards.append(
            f"""
            <div class="card">
              <h3>{escape(rep['title'])}</h3>
              <p class="muted">C{cid} · level {int(crow['level'])} · size {int(crow['size'])} · top entities/relations shown as a tree-like flow.</p>
              <div class="mermaid">{chr(10).join(lines)}</div>
            </div>
            """
        )
    return "\n".join(cards)


def build_entity_cards(entities: pd.DataFrame) -> str:
    top = entities.sort_values(["degree", "frequency"], ascending=False).head(12)
    cards = []
    for _, row in top.iterrows():
        cards.append(
            f"""
            <div class="card">
              <h3>{escape(str(row['title']))}</h3>
              <div class="muted"><span class="badge">{escape(str(row['type']))}</span>freq={int(row['frequency'])} · degree={int(row['degree'])}</div>
              <p>{escape(one_line(row['description'], 180))}</p>
            </div>
            """
        )
    return "\n".join(cards)


def build_relation_cards(rels: pd.DataFrame) -> str:
    top = rels.sort_values(["weight", "combined_degree"], ascending=False).head(12)
    cards = []
    for _, row in top.iterrows():
        cards.append(
            f"""
            <div class="card">
              <h3>{escape(str(row['source']))} → {escape(str(row['target']))}</h3>
              <div class="muted"><span class="badge">weight {float(row['weight']):.1f}</span>combined degree={int(row['combined_degree'])}</div>
              <p>{escape(one_line(row['description'], 220))}</p>
            </div>
            """
        )
    return "\n".join(cards)


def build_summary_cards(reports: pd.DataFrame) -> str:
    cards = []
    for _, row in reports.sort_values(["level", "community"]).iterrows():
        finding_summary = row["findings"][0]["summary"] if len(row["findings"]) else ""
        cards.append(
            f"""
            <div class="sample">
              <h4>C{int(row['community'])} · {escape(str(row['title']))}</h4>
              <div class="meta">level {int(row['level'])} · size {int(row['size'])} · rank {row['rank']}</div>
              <div class="body"><b>요약:</b> {escape(one_line(row['summary'], 210))}</div>
              <div class="body" style="margin-top:6px;"><b>대표 finding:</b> {escape(one_line(finding_summary, 170))}</div>
            </div>
            """
        )
    return "\n".join(cards)


def build_sample_dataset_section(sample: dict) -> str:
    raw_preview = json.dumps(
        {
            "metadata": {
                "game_id": sample["id"],
                "split": sample["split"],
                "home_team": "Boston Celtics",
                "away_team": "Golden State Warriors",
                "time": "2024-03-03T15:30:00Z",
                "home_players": ["Jayson Tatum", "Jaylen Brown", "Jrue Holiday"],
                "away_players": ["Stephen Curry", "Draymond Green", "Kevon Looney"],
            },
            "input": "PLAY-BY-PLAY ... (long sequential event log)",
            "output": "Human-written summary of the game",
        },
        ensure_ascii=False,
        indent=2,
    )
    processed_preview = json.dumps(sample, ensure_ascii=False, indent=2)
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>원본 데이터셋 구조</h3>
        <p>우리가 받은 원본 JSONL은 한 경기당 <b>metadata</b>, <b>input</b>, <b>output</b>의 구조를 가집니다. GraphRAG 인덱싱에는 <b>metadata + input</b>만 넣고, <b>output</b>은 정답 요약/평가용으로 분리했습니다.</p>
        <pre>{escape(raw_preview)}</pre>
      </div>
      <div class="card">
        <h3>전처리 후 문서 구조</h3>
        <p>인덱싱용 문서는 아래처럼 단순화됩니다.</p>
        <pre>{escape(processed_preview)}</pre>
      </div>
    </div>
    """


def build_text_unit_samples(texts: pd.DataFrame) -> str:
    cards = []
    for _, row in texts.head(3).iterrows():
        txt = str(row["text"])[:1200]
        cards.append(
            f"""
            <div class="card">
              <h3>Text Unit {int(row['human_readable_id'])}</h3>
              <div class="muted">tokens={int(row['n_tokens'])} · entities={len(row['entity_ids'])} · relationships={len(row['relationship_ids'])}</div>
              <p>{escape(one_line(txt, 420))}</p>
            </div>
            """
        )
    return f"<div class='grid2'>{''.join(cards)}</div>"


def build_analysis_cards() -> str:
    return """
    <div class="grid2">
      <div class="card">
        <h3>왜 이런 구조가 나왔나</h3>
        <p>이번 smoke test는 한 경기 기반이어서 논문처럼 큰 주제 덩어리로 깊게 쪼개지지 않습니다. 대신 선수, 교체, 어시스트, 리바운드, 파울 같은 경기 이벤트가 직접적인 연결 고리가 되어 community를 만들었습니다.</p>
        <p>그래서 상위 레벨은 팀 단위, 하위 레벨은 특정 선수 교체 체인이나 어시스트 체인처럼 아주 구체적인 패턴으로 모였습니다.</p>
      </div>
      <div class="card">
        <h3>왜 hierarchy가 얕은가</h3>
        <p>데이터가 작고, 텍스트가 스포츠 이벤트처럼 구조화되어 있어서 분할 가능한 topic 폭이 넓지 않습니다. 커뮤니티가 나뉘긴 했지만, 서로 다른 도메인으로 갈라질 만큼 복잡하지 않아서 level 0과 level 1에서 구조가 끝납니다.</p>
      </div>
      <div class="card">
        <h3>Entity / Relationship 해석</h3>
        <p>Entity는 주로 팀명과 선수명이고, Relationship은 교체와 경기 이벤트로 귀결됩니다. 이 조합 덕분에 GraphRAG는 “누가 누구에게 어시스트했는가”, “누가 교체되었는가”, “어떤 선수군이 한 덩어리로 움직였는가”를 잘 잡아냅니다.</p>
      </div>
      <div class="card">
        <h3>논문과 비교했을 때의 한계</h3>
        <p>논문은 훨씬 큰 코퍼스에서 요약을 만들기 때문에 다층 community가 더 풍부하고 추상화 수준도 더 높습니다. 반면 이번 결과는 단일 경기 기반이라 요약이 구체적이고 전술적이며, 네트워크의 폭보다 이벤트의 밀도에 가깝습니다.</p>
      </div>
    </div>
    """


def build_limitations_section() -> str:
    return """
    <div class="grid2">
      <div class="card">
        <h3>한계점</h3>
        <ul>
          <li>스모크 테스트라 community 트리가 충분히 깊지 않습니다.</li>
          <li>한 경기 기반이라 topic diversity가 작습니다.</li>
          <li>free tier 제약을 피하기 위해 모델은 안정화했지만, 대규모 코퍼스에서는 비용/속도 재점검이 필요합니다.</li>
          <li>논문 수준의 다층 분해를 보려면 더 큰 코퍼스가 필요합니다.</li>
        </ul>
      </div>
      <div class="card">
        <h3>다음에 볼 포인트</h3>
        <ul>
          <li>level 0 / level 1에서 text unit 수와 entity degree의 관계</li>
          <li>community size 대비 summary의 정보 밀도</li>
          <li>어시스트/교체 체인이 커뮤니티 형성에 미치는 영향</li>
          <li>더 큰 코퍼스에서 appendix 스타일 계층이 어떻게 깊어지는지</li>
        </ul>
      </div>
    </div>
    """


def main() -> None:
    stats = json.loads((OUTPUT / "stats.json").read_text(encoding="utf-8"))
    communities = pd.read_parquet(OUTPUT / "communities.parquet")
    reports = pd.read_parquet(OUTPUT / "community_reports.parquet")
    entities = pd.read_parquet(OUTPUT / "entities.parquet")
    rels = pd.read_parquet(OUTPUT / "relationships.parquet")
    texts = pd.read_parquet(OUTPUT / "text_units.parquet")
    sample = load_jsonl_first(DATASET)

    level_counts = communities.groupby("level").size().to_dict()
    levels_badges = "".join(f"<span class='chip'>Level {lvl}: {cnt}</span>" for lvl, cnt in sorted(level_counts.items()))

    paper_setup = build_paper_setup_table()
    paper_results = build_paper_result_table()
    claim_metrics = build_claim_metrics_table()
    community_table = build_community_table(communities, reports)
    mermaid_community, tree_text = build_community_tree(communities)
    entity_tree_examples = build_entity_relation_trees(communities, reports, entities, rels)
    entity_cards = build_entity_cards(entities)
    relation_cards = build_relation_cards(rels)
    summary_cards = build_summary_cards(reports)
    dataset_section = build_sample_dataset_section(sample)
    text_unit_section = build_text_unit_samples(texts)
    analysis_section = build_analysis_cards()
    limitations_section = build_limitations_section()

    paper_method_flow = "\n".join(
        [
            "flowchart LR",
            "  A[Source Documents]",
            "  B[Text Units]",
            "  C[Entities & Relationships]",
            "  D[Knowledge Graph]",
            "  E[Hierarchical Communities]",
            "  F[Community Summaries]",
            "  G[Community Answers]",
            "  H[Global Answer]",
            "  A --> B --> C --> D --> E --> F --> G --> H",
        ]
    )

    md = f"""# GraphRAG Smoke Test Report

## 핵심 수치
- Documents: `{stats['num_documents']}`
- Runtime: `{round(stats['total_runtime'], 1)}s`
- Communities: `{len(communities)}`
- Entities: `{len(entities)}`
- Relationships: `{len(rels)}`
- Text units: `{len(texts)}`
- Levels: {', '.join(f'`Level {k}: {v}`' for k, v in sorted(level_counts.items()))}

## 논문 Method 한줄 요약
GraphRAG는 `Source Documents -> Text Units -> Entities/Relationships -> Knowledge Graph -> Hierarchical Communities -> Community Summaries -> Community Answers -> Global Answer` 순서로 진행됩니다.

## 논문 실험 환경
- 코퍼스: Podcast transcripts, News articles
- Chunk: 600 tokens, overlap 100
- Context window: 8k tokens
- 비교 조건: C0/C1/C2/C3, TS, SS
- 모델: GPT-4-turbo indexing + GPT-4 judge
- 평가: 125 questions per dataset, 5 repeats
- Experiment 2: Claimify 기반 claims + clustering with `1 - ROUGE-L`

## 이번 smoke test 환경
- 단일 게임 smoke corpus, 약 10k tokens
- Chunk size: 1200, overlap 100
- Completion: `google/gemma-4-26b-a4b-it`
- Embedding: `intfloat/e5-base-v2`
- OpenRouter proxy 경유

## 데이터셋 구조 예시
원본 레코드는 `metadata`, `input`, `output`의 구조를 가지며, 인덱싱에는 `metadata + input`만 사용합니다.

```json
{json.dumps(sample, ensure_ascii=False, indent=2)}
```

## Paper-style experiment summary
### 1) Paper dataset table
{paper_setup}

### 2) Paper result table
{paper_results}

### 3) Claim-based evaluation
{claim_metrics}

## Community split
{community_table}

## Community hierarchy
```text
{tree_text}
```

## GraphRAG method flow
```mermaid
{paper_method_flow}
```

## Community tree diagram
```mermaid
{mermaid_community}
```

## Entity / Relationship tree examples
{entity_tree_examples}

## Top entities
{entity_cards}

## Top relationships
{relation_cards}

## Community summary examples
{summary_cards}

## Text unit examples
{text_unit_section}

## 한국어 분석
{analysis_section}

## 한계점과 다음 점검 포인트
{limitations_section}

## References
- Paper: From Local to Global: A GraphRAG Approach to Query-Focused Summarization
- GraphRAG docs: https://microsoft.github.io/graphrag/
"""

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
    main {{ max-width:1380px; margin:0 auto; padding:28px 20px 64px; }}
    .hero {{
      background:linear-gradient(135deg,#0f172a,#1e293b 48%,#312e81); color:#fff; border-radius:24px; padding:28px 30px;
      box-shadow:0 18px 42px rgba(15,23,42,.18);
    }}
    .hero h1 {{ margin:0 0 10px; font-size:34px; }}
    .hero p {{ margin:0; color:rgba(255,255,255,.82); max-width:1100px; }}
    .stats {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:12px; margin-top:18px; }}
    .stat {{ background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.14); border-radius:16px; padding:12px 14px; }}
    .stat .label {{ font-size:12px; color:rgba(255,255,255,.7); }}
    .stat .value {{ font-size:24px; font-weight:700; margin-top:2px; }}
    .section {{
      margin-top:22px; background:var(--card); border:1px solid var(--line); border-radius:22px; padding:20px 22px;
      box-shadow:0 10px 28px rgba(15,23,42,.04);
    }}
    .section h2 {{ margin:0 0 10px; font-size:24px; }}
    .section h3 {{ margin:0 0 8px; font-size:18px; }}
    .section p.lead {{ margin:0 0 12px; color:var(--muted); }}
    .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }}
    .chip {{ background:var(--soft); color:var(--accent2); border:1px solid #d7ddff; border-radius:999px; padding:6px 10px; font-size:13px; }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    .grid3 {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }}
    @media (max-width: 1100px) {{ .stats {{ grid-template-columns:repeat(3,minmax(0,1fr)); }} .grid2, .grid3 {{ grid-template-columns:1fr; }} }}
    .card {{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:16px; box-shadow:0 6px 18px rgba(15,23,42,.03); }}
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
    pre {{ background:#f8fafc; border:1px solid #e5e7ef; border-radius:16px; padding:14px; overflow:auto; }}
    code {{ background:#eff3ff; border-radius:6px; padding:2px 5px; }}
  </style>
</head>
<body>
<main>
  <section class="hero">
    <h1>GraphRAG Smoke Test Report</h1>
    <p>이 보고서는 논문 <i>From Local to Global: A GraphRAG Approach to Query-Focused Summarization</i>의 Method와 실험 구조를 따라, 10k 토큰 규모의 NBA smoke corpus를 어떤 방식으로 그래프로 분해했는지 사람이 한 번에 이해할 수 있도록 정리한 문서입니다.</p>
    <div class="stats">
      <div class="stat"><div class="label">문서 수</div><div class="value">{stats['num_documents']}</div></div>
      <div class="stat"><div class="label">총 런타임</div><div class="value">{round(stats['total_runtime'],1)}s</div></div>
      <div class="stat"><div class="label">Communities</div><div class="value">{len(communities)}</div></div>
      <div class="stat"><div class="label">Entities</div><div class="value">{len(entities)}</div></div>
      <div class="stat"><div class="label">Relationships</div><div class="value">{len(rels)}</div></div>
      <div class="stat"><div class="label">Text Units</div><div class="value">{len(texts)}</div></div>
    </div>
    <div class="chips">{levels_badges}</div>
  </section>

  <section class="section">
    <h2>1) 논문 Method 흐름</h2>
    <p class="lead">논문은 source documents를 text unit으로 나눈 뒤, entity/relationship graph를 만들고, Leiden community detection으로 hierarchy를 만든 다음, 각 community를 summary로 요약하는 순서로 진행됩니다.</p>
    <div class="mermaid">{paper_method_flow}</div>
  </section>

  <section class="section">
    <h2>2) 논문 실험 환경</h2>
    <p class="lead">논문 실험은 1M token 전후의 대형 코퍼스에서 C0-C3, TS, SS를 비교했습니다.</p>
    {paper_setup}
  </section>

  <section class="section">
    <h2>3) 논문 결과 요약</h2>
    <p class="lead">Experiment 1에서는 GraphRAG가 vector RAG보다 comprehensiveness와 diversity에서 우세했고, Experiment 2에서는 claim 기반 지표로도 비슷한 방향성이 확인되었습니다.</p>
    {paper_results}
    <div style="height:10px"></div>
    {claim_metrics}
  </section>

  <section class="section">
    <h2>4) 이번 smoke test 환경</h2>
    <p class="lead">이번 실험은 논문 재현이 아니라, 파이프라인이 어떻게 graph를 만들고 community를 나누는지 확인하기 위한 10k 토큰 smoke test입니다.</p>
    {dataset_section}
    <div style="height:10px"></div>
    {text_unit_section}
  </section>

  <section class="section">
    <h2>5) Community split</h2>
    <p class="lead">C0-C5 커뮤니티가 어떤 계층으로 나뉘었는지 요약했습니다.</p>
    {community_table}
  </section>

  <section class="section">
    <h2>6) Community tree diagram</h2>
    <p class="lead">논문 appendix 스타일로 전체 community hierarchy를 시각화했습니다.</p>
    <div class="mermaid">{mermaid_community}</div>
  </section>

  <section class="section">
    <h2>7) Entity / Relationship tree examples</h2>
    <p class="lead">카드형 예시보다 더 직관적으로 보이도록, 대표 community 3개를 트리/흐름 구조로 시각화했습니다.</p>
    {entity_tree_examples}
  </section>

  <section class="section">
    <h2>8) Top entities</h2>
    <p class="lead">주요 entity를 카드로 정리하면, 어떤 선수/팀이 그래프를 잡아먹었는지 바로 보입니다.</p>
    <div class="grid3">{entity_cards}</div>
  </section>

  <section class="section">
    <h2>9) Top relationships</h2>
    <p class="lead">관계는 주로 substitution, assist, rebound, steal, foul, score 같은 경기 이벤트로 구성됩니다.</p>
    <div class="grid2">{relation_cards}</div>
  </section>

  <section class="section">
    <h2>10) Community summary examples</h2>
    <p class="lead">각 community가 어떤 내용을 잡아냈는지 요약 카드로 보여줍니다.</p>
    <div class="grid2">{summary_cards}</div>
  </section>

  <section class="section">
    <h2>11) 한국어 분석</h2>
    {analysis_section}
  </section>

  <section class="section">
    <h2>12) 한계점과 다음 점검 포인트</h2>
    {limitations_section}
  </section>

  <section class="section">
    <h2>13) 결론적으로 왜 이런 결과가 나왔나</h2>
    <div class="grid2">
      <div class="card">
        <h3>핵심 원인</h3>
        <p>이 데이터는 단일 경기 기반이고, 문장들이 이미 play-by-play 형태의 사건 시퀀스로 정리되어 있어서 주제 폭이 넓지 않습니다. 그래서 GraphRAG가 만든 그래프는 “많은 주제의 분기”보다 “비슷한 이벤트 체인”을 중심으로 묶입니다.</p>
      </div>
      <div class="card">
        <h3>해석</h3>
        <p>따라서 C0-C5는 논문처럼 거대한 지식 영역 분해라기보다, 같은 경기 내에서 team rotation과 play sequence를 더 세분화한 구조에 가깝습니다. 결과적으로 아래 레벨이라고 해서 항상 더 많은 text unit을 가지는 것은 아니고, 오히려 더 구체적인 이벤트 묶음만 남을 수 있습니다.</p>
      </div>
    </div>
  </section>

  <section class="section">
    <h2>14) References</h2>
    <ul>
      <li>Paper: From Local to Global: A GraphRAG Approach to Query-Focused Summarization</li>
      <li>GraphRAG docs: https://microsoft.github.io/graphrag/</li>
    </ul>
  </section>
</main>
<script>mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose' }});</script>
</body>
</html>
"""

    md_path = OUT / "graphrag_smoke_report.md"
    html_path = OUT / "graphrag_smoke_report_kor.html"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")
    print(md_path)
    print(html_path)


if __name__ == "__main__":
    main()
