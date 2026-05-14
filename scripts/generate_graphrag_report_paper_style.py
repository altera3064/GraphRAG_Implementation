from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd


ROOT = Path(r"C:\Users\Doohee Cho\Desktop\github\graphrag")
WORKSPACE = ROOT / "workspace"
OUTPUT = WORKSPACE / "output"
REPORTS = WORKSPACE / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

DOCS = ROOT / "preprocessed_qfs" / "docs"
DATASET = DOCS / "train.jsonl"


def clip(text: object, limit: int = 180) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def load_first_jsonl(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def format_table(headers: list[str], rows: list[list[object]]) -> str:
    parts = ["<table><thead><tr>"]
    parts.extend(f"<th>{escape(h)}</th>" for h in headers)
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        parts.extend(f"<td>{cell}</td>" for cell in row)
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def td(value: object) -> str:
    return escape(str(value))


def mermaid_block(text: str) -> str:
    return f"<div class=\"mermaid\">{text}</div>"


def read_outputs() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stats = json.loads((OUTPUT / "stats.json").read_text(encoding="utf-8"))
    communities = pd.read_parquet(OUTPUT / "communities.parquet")
    reports = pd.read_parquet(OUTPUT / "community_reports.parquet")
    entities = pd.read_parquet(OUTPUT / "entities.parquet")
    relationships = pd.read_parquet(OUTPUT / "relationships.parquet")
    text_units = pd.read_parquet(OUTPUT / "text_units.parquet")
    return stats, communities, reports, entities, relationships, text_units


def first_nonempty(series: pd.Series, default: str = "") -> str:
    for value in series:
        if pd.notna(value) and str(value).strip():
            return str(value)
    return default


def build_paper_setup_tables() -> tuple[str, str, str]:
    exp1_rows = [
        ["Podcast transcripts", "1,669", "600 / 100", "~1.0M", "C0 / C1 / C2 / C3 / TS"],
        ["News articles", "3,197", "600 / 100", "~1.7M", "C0 / C1 / C2 / C3 / TS"],
    ]
    exp1 = format_table(
        ["Dataset", "Chunks", "Chunking", "Tokens", "Compared conditions"],
        [[td(c) for c in row] for row in exp1_rows],
    )

    env_rows = [
        ["Context window", "8k tokens", "글로벌 요약 생성용 고정 컨텍스트"],
        ["Graph indexing chunk size", "600 tokens", "논문 기본 indexing 설정"],
        ["Model", "GPT-4-turbo", "공개 OpenAI endpoint"],
        ["Hardware", "16GB RAM VM, Intel Xeon Platinum 8171M", "논문 실험 환경"],
        ["Questions", "125 / dataset", "각 데이터셋당 125개 질문"],
        ["Repeats", "5", "pairwise 비교를 위한 반복 측정"],
    ]
    env = format_table(["항목", "설정", "설명"], [[td(c) for c in row] for row in env_rows])

    exp2_rows = [
        ["Unique claims", "47,075", "Claimify로 답변에서 추출한 고유 주장 수"],
        ["Average claims / answer", "~31", "답변 하나당 평균 주장 수"],
        ["Diversity metric", "Agglomerative clustering", "complete linkage, distance = 1 - ROUGE-L"],
        ["Thresholds", "0.5 / 0.6 / 0.7 / 0.8", "클러스터링 민감도 비교"],
        ["Agreement with LLM vote", "Comprehensiveness ~78%", "non-tie 기준"],
        ["Agreement with LLM vote", "Diversity ~69-70%", "non-tie 기준"],
    ]
    exp2 = format_table(["Metric", "Value", "Meaning"], [[td(c) for c in row] for row in exp2_rows])
    return exp1, env, exp2


def build_our_setup_tables(stats: dict, communities: pd.DataFrame, entities: pd.DataFrame, relationships: pd.DataFrame, text_units: pd.DataFrame) -> tuple[str, str]:
    smoke_rows = [
        ["Documents", stats.get("num_documents", 0), "1 경기 문서"],
        ["Text units", len(text_units), "9개 text unit"],
        ["Communities", len(communities), "2레벨 / 6개 커뮤니티"],
        ["Entities", len(entities), "추출된 player/team 중심 엔티티"],
        ["Relationships", len(relationships), "행동/플레이/교체 중심 관계"],
        ["Runtime", f"{stats.get('workflows', {}).get('create_community_reports', {}).get('overall', 0):.1f}s", "커뮤니티 리포트 생성에 가장 오래 걸림"],
        ["Completion", "google/gemma-4-26b-a4b-it", "OpenRouter 경유"],
        ["Embedding", "intfloat/e5-base-v2", "가성비 좋은 텍스트 임베딩"],
    ]
    smoke = format_table(["항목", "값", "의미"], [[td(c) for c in row] for row in smoke_rows])

    level_counts = communities.groupby("level").size().sort_index()
    level_rows = [[f"Level {lvl}", int(cnt), "현재 데이터셋은 2레벨까지만 분해"] for lvl, cnt in level_counts.items()]
    level_summary = format_table(["Level", "Count", "Note"], [[td(c) for c in row] for row in level_rows])
    return smoke, level_summary


def build_dataset_schema_section(sample: dict) -> str:
    raw_schema = {
        "metadata": {
            "game_id": "경기 식별자",
            "split": "train / validation / test",
            "home_team": "홈 팀",
            "away_team": "원정 팀",
            "time": "경기 시각",
            "home_players": ["홈 팀 선수 목록"],
            "away_players": ["원정 팀 선수 목록"],
        },
        "input": "play-by-play 시계열 이벤트",
        "output": "사람이 작성한 경기 요약",
    }
    processed_schema = {
        "id": sample["id"],
        "split": sample["split"],
        "text_preview": clip(sample["text"], 900),
    }
    return f"""
    <div class="grid2">
      <div class="card">
        <h3>원본 데이터셋 구조</h3>
        <p>논문 구현 관점에서 중요한 점은, <b>정답 요약(output)</b>을 인덱싱 본문에 섞지 않는 것입니다. GraphRAG에는 source evidence만 넣고, output은 평가용 정답으로 분리하는 편이 실험적으로 안전합니다.</p>
        <pre>{escape(json.dumps(raw_schema, ensure_ascii=False, indent=2))}</pre>
      </div>
      <div class="card">
        <h3>전처리 후 문서 예시</h3>
        <p>이 프로젝트에서는 <code>metadata + input</code>을 하나의 문서 본문으로 합쳐 인덱싱했고, output은 따로 남겼습니다.</p>
        <pre>{escape(json.dumps(processed_schema, ensure_ascii=False, indent=2))}</pre>
      </div>
    </div>
    """


def build_community_table(communities: pd.DataFrame, reports: pd.DataFrame) -> str:
    report_map = {int(row.community): row for _, row in reports.iterrows()}
    rows = []
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        rid = int(row.community)
        rep = report_map.get(rid)
        rows.append(
            [
                f"<b>C{rid}</b>",
                td(int(row.level)),
                td("root" if int(row.parent) == -1 else f"C{int(row.parent)}"),
                td(int(row.size)),
                td(row.title),
                td(clip(rep.summary if rep is not None else "", 160)),
            ]
        )
    return format_table(["Community", "Level", "Parent", "Size", "Title", "Summary"], rows)


def build_community_tree_mermaid(communities: pd.DataFrame) -> str:
    roots = communities[communities["level"] == 0].sort_values("human_readable_id")
    children = communities[communities["level"] == 1].sort_values("human_readable_id")
    lines = [
        "flowchart TB",
        '  classDef root fill:#dbeafe,stroke:#2563eb,stroke-width:2px;',
        '  classDef child fill:#ecfccb,stroke:#65a30d,stroke-width:1.5px;',
    ]
    for _, root in roots.iterrows():
        rid = int(root.community)
        lines.append(f'  C{rid}["C{rid}<br/>Level 0<br/>Size {int(root.size)}"]:::root')
        for _, child in children[children["parent"] == rid].iterrows():
            cid = int(child.community)
            lines.append(f'  C{rid} --> C{cid}')
            lines.append(f'  C{cid}["C{cid}<br/>Level 1<br/>Size {int(child.size)}"]:::child')
    return "\n".join(lines)


def build_entity_relation_tree_cards(
    communities: pd.DataFrame,
    reports: pd.DataFrame,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
) -> str:
    report_map = {int(row.community): row for _, row in reports.iterrows()}
    entity_map = {str(row.id): row for _, row in entities.iterrows()}
    relation_map = {str(row.id): row for _, row in relationships.iterrows()}

    html_parts = ['<div class="grid3">']
    for cid in [3, 4, 5]:
        c_row = communities[communities["community"] == cid].iloc[0]
        rep = report_map[cid]
        entity_ids = [str(x) for x in c_row["entity_ids"]]
        relation_ids = [str(x) for x in c_row["relationship_ids"]]

        entity_rows = [entity_map[eid] for eid in entity_ids if eid in entity_map]
        relation_rows = [relation_map[rid] for rid in relation_ids if rid in relation_map]
        entity_rows = sorted(entity_rows, key=lambda r: (-int(r.degree), -int(r.frequency)))[:4]
        relation_rows = sorted(relation_rows, key=lambda r: (-float(r.weight), -int(r.combined_degree)))[:4]

        lines = [f'flowchart TB', f'  C{cid}["C{cid}<br/>{escape(rep.title)}"]']
        for idx, row in enumerate(entity_rows, start=1):
            label = f"{clip(row.title, 34)}\\n{clip(row.description, 54)}"
            lines.append(f'  E{cid}_{idx}["{label}"]')
            lines.append(f"  C{cid} --> E{cid}_{idx}")
        for idx, row in enumerate(relation_rows, start=1):
            label = f"{clip(row.source, 18)} → {clip(row.target, 18)}\\n{clip(row.description, 58)}"
            lines.append(f'  R{cid}_{idx}["{label}"]')
            lines.append(f"  C{cid} --> R{cid}_{idx}")
        for idx, row in enumerate(relation_rows, start=1):
            src = str(row.source).upper()
            tgt = str(row.target).upper()
            for eidx, erow in enumerate(entity_rows, start=1):
                name = str(erow.title).upper()
                if name in {src, tgt}:
                    lines.append(f"  E{cid}_{eidx} --> R{cid}_{idx}")

        html_parts.append(
            f"""
            <div class="card">
              <h3>C{cid} · {escape(rep.title)}</h3>
              <p class="muted">Level {int(c_row.level)} · Size {int(c_row.size)} · 이 커뮤니티의 상위 엔티티와 관계를 트리처럼 펼친 예시</p>
              <div class="mermaid">{chr(10).join(lines)}</div>
              <div class="mini-note">상위 엔티티 4개와 관계 4개만 보여줘서, 큰 그래프를 한 번에 읽지 못하는 상황에서도 구조를 빠르게 파악할 수 있게 했습니다.</div>
            </div>
            """
        )
    html_parts.append("</div>")
    return "\n".join(html_parts)


def build_entity_cards(entities: pd.DataFrame) -> str:
    cards = []
    for _, row in entities.sort_values(["degree", "frequency"], ascending=False).head(12).iterrows():
        cards.append(
            f"""
            <div class="card">
              <h3>{escape(str(row.title))}</h3>
              <div class="muted"><span class="badge">{escape(str(row.type))}</span> freq {int(row.frequency)} · degree {int(row.degree)}</div>
              <p>{escape(clip(row.description, 190))}</p>
            </div>
            """
        )
    return '<div class="grid3">' + "".join(cards) + "</div>"


def build_relationship_cards(relationships: pd.DataFrame) -> str:
    cards = []
    for _, row in relationships.sort_values(["weight", "combined_degree"], ascending=False).head(12).iterrows():
        cards.append(
            f"""
            <div class="card">
              <h3>{escape(str(row.source))} → {escape(str(row.target))}</h3>
              <div class="muted"><span class="badge">weight {float(row.weight):.1f}</span> combined degree {int(row.combined_degree)}</div>
              <p>{escape(clip(row.description, 210))}</p>
            </div>
            """
        )
    return '<div class="grid3">' + "".join(cards) + "</div>"


def build_summary_cards(reports: pd.DataFrame) -> str:
    cards = []
    for _, row in reports.sort_values(["level", "community"]).iterrows():
        findings = row.get("findings", [])
        try:
            finding_count = len(findings)
        except TypeError:
            findings = []
            finding_count = 0
        finding_summary = findings[0].get("summary", "") if finding_count else ""
        cards.append(
            f"""
            <div class="sample">
              <h4>C{int(row.community)} · {escape(str(row.title))}</h4>
              <div class="meta">level {int(row.level)} · size {int(row.size)} · rank {row.rank}</div>
              <div class="body"><b>Summary:</b> {escape(clip(row.summary, 220))}</div>
              <div class="body" style="margin-top:6px;"><b>Finding:</b> {escape(clip(finding_summary, 180))}</div>
            </div>
            """
        )
    return '<div class="grid2">' + "".join(cards) + "</div>"


def build_text_unit_cards(text_units: pd.DataFrame) -> str:
    cards = []
    for _, row in text_units.head(3).iterrows():
        cards.append(
            f"""
            <div class="sample">
              <h4>Text Unit {int(row.human_readable_id)}</h4>
              <div class="meta">tokens {int(row.n_tokens)} · entities {len(row.entity_ids)} · relationships {len(row.relationship_ids)}</div>
              <div class="body">{escape(clip(row.text, 520))}</div>
            </div>
            """
        )
    return '<div class="grid2">' + "".join(cards) + "</div>"


def build_analysis_sections(stats: dict, communities: pd.DataFrame, reports: pd.DataFrame, text_units: pd.DataFrame) -> tuple[str, str]:
    level_counts = communities.groupby("level").size().sort_index()
    paper_vs_smoke = f"""
    <div class="grid2">
      <div class="card">
        <h3>왜 논문과 다르게 보이나</h3>
        <ul>
          <li>논문은 1M token급 코퍼스에서 C0~C3까지 비교했지만, 우리는 10k token smoke corpus라 hierarchy가 자연스럽게 얕습니다.</li>
          <li>논문 데이터는 pod cast / news처럼 주제 전환이 있고, 현재 데이터는 한 경기 play-by-play라 topic diversity가 좁습니다.</li>
          <li>play-by-play는 시계열이지만, 모델은 player / team / action / substitution / assist / rebound 같은 관계를 잘 잡아냅니다.</li>
          <li>그래서 상위 레벨은 팀 단위, 하위 레벨은 특정 선수 체인이나 교체 체인으로 모입니다.</li>
        </ul>
      </div>
      <div class="card">
        <h3>이번 결과를 해석하는 핵심</h3>
        <ul>
          <li>커뮤니티 수가 적은 것은 실패가 아니라 작은 코퍼스의 자연스러운 결과입니다.</li>
          <li>C2가 level 1의 부모가 된 것은, 그래프 상의 연결이 C2 주변에 가장 밀집되어 있기 때문입니다.</li>
          <li>Entity/Relationship 추출은 플레이 이벤트를 바탕으로 만들어져서, 인물-행동-팀 구조가 선명하게 보입니다.</li>
          <li>community summary는 broad theme보다 구체적 선수군 / 플레이 패턴을 잘 요약합니다.</li>
        </ul>
      </div>
    </div>
    """
    limitations = """
    <div class="grid2">
      <div class="card">
        <h3>한계점</h3>
        <ul>
          <li>현재 smoke test는 1개 게임만 포함해 다층 분해가 충분히 깊지 않습니다.</li>
          <li>논문처럼 C0~C3를 직접 비교하기에는 코퍼스 규모가 너무 작습니다.</li>
          <li>임베딩/생성 모델이 논문과 다르므로 정확한 수치 비교는 어렵습니다.</li>
          <li>GraphRAG의 강점인 글로벌 질의응답 성능은 더 큰 코퍼스에서 검증해야 합니다.</li>
        </ul>
      </div>
      <div class="card">
        <h3>다음 점검 포인트</h3>
        <ul>
          <li>train 전체를 넣어 community depth가 늘어나는지 확인</li>
          <li>validation/test를 별도 보관한 뒤 LLM-as-judge 평가 파이프라인 연결</li>
          <li>player 중심 커뮤니티와 substitution 중심 커뮤니티의 분리 정도 비교</li>
          <li>community summary가 실제 경기 요약과 얼마나 겹치는지 claim 단위로 검증</li>
        </ul>
      </div>
    </div>
    """
    return paper_vs_smoke, limitations


def build_method_mermaid() -> str:
    return "\n".join(
        [
            "flowchart LR",
            '  A["Source Documents"]',
            '  B["Text Units"]',
            '  C["Entities & Relationships"]',
            '  D["Knowledge Graph"]',
            '  E["Hierarchical Communities"]',
            '  F["Community Summaries"]',
            '  G["Community Answers"]',
            '  H["Global Answer"]',
            "  A --> B --> C --> D --> E --> F --> G --> H",
        ]
    )


def build_md(
    stats: dict,
    communities: pd.DataFrame,
    reports: pd.DataFrame,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    text_units: pd.DataFrame,
    sample: dict,
    paper_exp1: str,
    paper_env: str,
    paper_exp2: str,
    smoke_setup: str,
    smoke_levels: str,
) -> str:
    level_counts = communities.groupby("level").size().sort_index()
    level_list = ", ".join(f"Level {lvl}: {int(cnt)}" for lvl, cnt in level_counts.items())

    community_rows = []
    report_map = {int(row.community): row for _, row in reports.iterrows()}
    for _, row in communities.sort_values(["level", "human_readable_id"]).iterrows():
        cid = int(row.community)
        rep = report_map.get(cid)
        community_rows.append(
            f"- C{cid}: level {int(row.level)}, parent {'root' if int(row.parent) == -1 else f'C{int(row.parent)}'}, size {int(row.size)}, title `{row.title}`"
        )

    md = f"""# GraphRAG Smoke Test Report

## 핵심 수치
- Documents: `{stats.get('num_documents', 0)}`
- Runtime: `{stats.get('workflows', {}).get('create_community_reports', {}).get('overall', 0):.1f}s`
- Communities: `{len(communities)}`
- Entities: `{len(entities)}`
- Relationships: `{len(relationships)}`
- Text units: `{len(text_units)}`
- Levels: {level_list}

## 논문 Method 한줄 요약
GraphRAG는 `Source Documents → Text Units → Entities & Relationships → Knowledge Graph → Hierarchical Communities → Community Summaries → Community Answers → Global Answer` 순서로, 대규모 텍스트에서 글로벌 질문에 답할 수 있도록 설계된 QFS 계열 파이프라인입니다.

## 논문 실험 환경
{paper_env}

## 논문 실험 1 요약
{paper_exp1}

## 논문 실험 2 요약
{paper_exp2}

## 이번 smoke test 환경
{smoke_setup}

## 데이터셋 구조 예시
원본 데이터셋은 `metadata`, `input`, `output` 구조를 가지며, 전처리에서는 `metadata + input`만 인덱싱에 사용했습니다.

```json
{json.dumps(sample, ensure_ascii=False, indent=2)}
```

## Community split
{chr(10).join(community_rows)}

## Community hierarchy
```text
{chr(10).join([
    f"C{int(r.community)} (level {int(r.level)}, size {int(r.size)})" if int(r.level) == 0
    else f"  └─ C{int(r.community)} (level {int(r.level)}, size {int(r.size)})"
    for _, r in communities.sort_values(['level','human_readable_id']).iterrows()
])}
```

## GraphRAG method flow
```mermaid
{build_method_mermaid()}
```

## Community tree diagram
```mermaid
{build_community_tree_mermaid(communities)}
```

## Entity / Relationship tree examples
아래 트리는 각각 C3, C4, C5에서 상위 엔티티와 관계를 뽑아 간단히 펼친 예시입니다.

{build_entity_relation_tree_cards(communities, reports, entities, relationships)}

## Top entities
{build_entity_cards(entities)}

## Top relationships
{build_relationship_cards(relationships)}

## Community summary examples
{build_summary_cards(reports)}

## Text unit examples
{build_text_unit_cards(text_units)}

## 한국어 분석
{build_analysis_sections(stats, communities, reports, text_units)[0]}

## 한계점과 다음 점검 포인트
{build_analysis_sections(stats, communities, reports, text_units)[1]}

## References
- Paper: *From Local to Global: A GraphRAG Approach to Query-Focused Summarization*
- GraphRAG docs: https://microsoft.github.io/graphrag/
"""
    return md


def build_html(
    stats: dict,
    communities: pd.DataFrame,
    reports: pd.DataFrame,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    text_units: pd.DataFrame,
    sample: dict,
    paper_exp1: str,
    paper_env: str,
    paper_exp2: str,
    smoke_setup: str,
    smoke_levels: str,
) -> str:
    level_counts = communities.groupby("level").size().sort_index()
    chips = "".join(f"<span class=\"chip\">Level {lvl}: {int(cnt)}</span>" for lvl, cnt in level_counts.items())
    method_mermaid = build_method_mermaid()
    comm_tree = build_community_tree_mermaid(communities)
    entity_tree = build_entity_relation_tree_cards(communities, reports, entities, relationships)
    entity_cards = build_entity_cards(entities)
    rel_cards = build_relationship_cards(relationships)
    summary_cards = build_summary_cards(reports)
    text_cards = build_text_unit_cards(text_units)
    analysis, limitations = build_analysis_sections(stats, communities, reports, text_units)
    community_table = build_community_table(communities, reports)
    dataset_section = build_dataset_schema_section(sample)

    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GraphRAG Smoke Test Report</title>
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
  <style>
    :root {{
      --bg: #f4f7fb;
      --card: #ffffff;
      --text: #111827;
      --muted: #667085;
      --line: #e6e8f0;
      --accent: #1d4ed8;
      --accent2: #6d28d9;
      --soft: #eef2ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: linear-gradient(180deg, #f8fbff 0%, #f4f7fb 100%);
      color: var(--text);
      font-family: "Segoe UI", "Apple SD Gothic Neo", Arial, sans-serif;
      line-height: 1.6;
    }}
    main {{ max-width: 1450px; margin: 0 auto; padding: 28px 20px 64px; }}
    .hero {{
      border-radius: 28px;
      padding: 30px 32px;
      color: #fff;
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 48%, #312e81 100%);
      box-shadow: 0 22px 50px rgba(15, 23, 42, 0.18);
    }}
    .hero h1 {{ margin: 0 0 10px; font-size: 34px; }}
    .hero p {{ margin: 0; color: rgba(255,255,255,0.84); max-width: 1120px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
    .chip {{
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(255,255,255,0.11);
      border: 1px solid rgba(255,255,255,0.16);
      color: #fff;
      font-size: 13px;
    }}
    .stats {{
      margin-top: 18px;
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 12px;
    }}
    .stat {{
      border-radius: 18px;
      padding: 14px 15px;
      background: rgba(255,255,255,0.08);
      border: 1px solid rgba(255,255,255,0.14);
    }}
    .stat .label {{ font-size: 12px; color: rgba(255,255,255,0.7); }}
    .stat .value {{ margin-top: 4px; font-size: 24px; font-weight: 700; }}
    .section {{
      margin-top: 22px;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 22px 24px;
      box-shadow: 0 10px 28px rgba(15, 23, 42, 0.04);
    }}
    .section h2 {{ margin: 0 0 10px; font-size: 24px; }}
    .section p.lead {{ margin: 0 0 14px; color: var(--muted); }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
    .grid3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
    .card {{
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      box-shadow: 0 6px 18px rgba(15, 23, 42, 0.03);
    }}
    .sample {{
      background: #fbfcff;
      border: 1px solid #edf0f6;
      border-radius: 14px;
      padding: 14px;
    }}
    .sample h4 {{ margin: 0 0 6px; }}
    .sample .meta {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
    .muted {{ color: var(--muted); }}
    .mini-note {{ color: var(--muted); font-size: 13px; margin-top: 8px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
    th, td {{ border-bottom: 1px solid #edf0f6; padding: 9px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #fafbff; font-size: 13px; color: #334155; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      background: #eef2ff;
      color: #4338ca;
      font-size: 12px;
      margin-right: 6px;
    }}
    pre {{
      background: #f8fafc;
      border: 1px solid #e5e7ef;
      border-radius: 16px;
      padding: 14px;
      overflow: auto;
      font-size: 13px;
    }}
    code {{
      background: #eff3ff;
      border-radius: 6px;
      padding: 2px 5px;
    }}
    .mermaid {{
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 12px;
      overflow-x: auto;
    }}
    ul {{ margin: 8px 0 0 20px; }}
    @media (max-width: 1100px) {{
      .stats {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
      .grid2, .grid3 {{ grid-template-columns: 1fr; }}
    }}
  </style>
  <script>
    mermaid.initialize({{ startOnLoad: true, theme: "neutral", securityLevel: "loose" }});
  </script>
</head>
<body>
<main>
  <section class="hero">
    <h1>GraphRAG Smoke Test Report</h1>
    <p>이 보고서는 <i>From Local to Global: A GraphRAG Approach to Query-Focused Summarization</i>의 Method, Experiment, Result 서술 방식을 참고해, 현재 NBA smoke corpus의 그래프 구조를 논문 스타일로 해석한 문서입니다. 본문은 한국어로 설명하고, 제목과 다이어그램은 영어를 섞어 한눈에 읽히도록 구성했습니다.</p>
    <div class="chips">{chips}</div>
    <div class="stats">
      <div class="stat"><div class="label">Documents</div><div class="value">{stats.get('num_documents', 0)}</div></div>
      <div class="stat"><div class="label">Runtime</div><div class="value">{stats.get('workflows', {}).get('create_community_reports', {}).get('overall', 0):.1f}s</div></div>
      <div class="stat"><div class="label">Communities</div><div class="value">{len(communities)}</div></div>
      <div class="stat"><div class="label">Entities</div><div class="value">{len(entities)}</div></div>
      <div class="stat"><div class="label">Relationships</div><div class="value">{len(relationships)}</div></div>
      <div class="stat"><div class="label">Text Units</div><div class="value">{len(text_units)}</div></div>
    </div>
  </section>

  <section class="section">
    <h2>1) 논문 Method 요약</h2>
    <p class="lead">GraphRAG의 핵심은 source text를 바로 답변으로 쓰는 것이 아니라, 먼저 그래프를 만들고 그 그래프의 커뮤니티 요약을 통해 글로벌 질문에 답하는 데 있습니다.</p>
    <div class="mermaid">{method_mermaid}</div>
  </section>

  <section class="section">
    <h2>2) 논문 실험 환경</h2>
    <p class="lead">논문은 1M token 규모의 코퍼스에서 root-level community summary가 TS보다 훨씬 적은 토큰으로 글로벌 질문을 처리할 수 있음을 보였습니다.</p>
    <div class="grid2">
      <div class="card">
        <h3>Experiment 1 setup</h3>
        {paper_exp1}
      </div>
      <div class="card">
        <h3>Experiment environment</h3>
        {paper_env}
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Experiment 2 setup</h3>
      {paper_exp2}
    </div>
  </section>

  <section class="section">
    <h2>3) 이번 smoke test 환경</h2>
    <p class="lead">현재 실험은 단일 경기 기반 10k token smoke corpus로 수행했기 때문에, 논문처럼 깊은 C0–C3 구조가 아니라 얕은 2레벨 구조가 나오는 것이 자연스럽습니다.</p>
    <div class="grid2">
      <div class="card">
        <h3>Smoke test configuration</h3>
        {smoke_setup}
      </div>
      <div class="card">
        <h3>Hierarchy depth summary</h3>
        {smoke_levels}
      </div>
    </div>
  </section>

  <section class="section">
    <h2>4) 데이터셋 구조 예시</h2>
    <p class="lead">원본 레코드의 값은 metadata, input, output으로 나뉘고, GraphRAG에는 metadata + input만 넣는 것이 평가 누수를 막는 데 유리합니다.</p>
    {dataset_section}
  </section>

  <section class="section">
    <h2>5) Community split</h2>
    <p class="lead">현재 그래프는 level 0에 3개, level 1에 3개 커뮤니티가 존재합니다. 특히 C2가 하위 커뮤니티의 부모로 작동해, 나머지 하위 그룹을 거의 모두 흡수하고 있습니다.</p>
    {community_table}
  </section>

  <section class="section">
    <h2>6) Community tree diagram</h2>
    <p class="lead">논문 appendix 스타일처럼 계층 구조를 한눈에 보이도록 그렸습니다. 작은 코퍼스라 깊이는 얕지만, 부모-자식 관계는 매우 명확합니다.</p>
    <div class="mermaid">{comm_tree}</div>
  </section>

  <section class="section">
    <h2>7) Entity / Relationship tree examples</h2>
    <p class="lead">C3, C4, C5에 대해 상위 엔티티와 관계를 트리처럼 펼친 예시입니다. 카드형 요약보다 구조가 더 직관적으로 보이도록 설계했습니다.</p>
    {entity_tree}
  </section>

  <section class="section">
    <h2>8) Top entities</h2>
    <p class="lead">플레이어, 팀, 경기 이벤트 중심 엔티티가 상위에 위치합니다. play-by-play 데이터의 특성상 action-oriented relation이 강하게 형성됩니다.</p>
    {entity_cards}
  </section>

  <section class="section">
    <h2>9) Top relationships</h2>
    <p class="lead">관계는 pass, assist, rebound, substitution, steal, foul 같은 경기 이벤트 연결로 나타납니다. 이게 바로 시계열 데이터가 GraphRAG에서 관계 그래프로 변환되는 방식입니다.</p>
    {rel_cards}
  </section>

  <section class="section">
    <h2>10) Community summary examples</h2>
    <p class="lead">커뮤니티 summary는 broad topic보다 구체적인 선수군과 플레이 패턴을 더 잘 설명합니다.</p>
    {summary_cards}
  </section>

  <section class="section">
    <h2>11) Text unit examples</h2>
    <p class="lead">Text unit은 실제 indexing의 기본 단위입니다. 현재 smoke test에서는 한 경기의 play-by-play를 9개 단위로 나누었습니다.</p>
    {text_cards}
  </section>

  <section class="section">
    <h2>12) 한국어 분석</h2>
    {analysis}
  </section>

  <section class="section">
    <h2>13) 한계점과 다음 점검 포인트</h2>
    {limitations}
  </section>

  <section class="section">
    <h2>14) References</h2>
    <ul>
      <li>Paper: <i>From Local to Global: A GraphRAG Approach to Query-Focused Summarization</i></li>
      <li>GraphRAG docs: https://microsoft.github.io/graphrag/</li>
    </ul>
  </section>
</main>
</body>
</html>
"""


def main() -> None:
    stats, communities, reports, entities, relationships, text_units = read_outputs()
    sample = load_first_jsonl(DATASET)

    paper_exp1, paper_env, paper_exp2 = build_paper_setup_tables()
    smoke_setup, smoke_levels = build_our_setup_tables(stats, communities, entities, relationships, text_units)
    md = build_md(stats, communities, reports, entities, relationships, text_units, sample, paper_exp1, paper_env, paper_exp2, smoke_setup, smoke_levels)
    html = build_html(stats, communities, reports, entities, relationships, text_units, sample, paper_exp1, paper_env, paper_exp2, smoke_setup, smoke_levels)

    (REPORTS / "graphrag_smoke_report.md").write_text(md, encoding="utf-8")
    (REPORTS / "graphrag_smoke_report_kor.html").write_text(html, encoding="utf-8")
    print(REPORTS / "graphrag_smoke_report.md")
    print(REPORTS / "graphrag_smoke_report_kor.html")


if __name__ == "__main__":
    main()
