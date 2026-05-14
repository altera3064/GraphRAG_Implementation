from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def build_document(record: dict) -> str:
    metadata = record.get("metadata", {})
    input_text = record.get("input", "").strip()

    lines: list[str] = []
    lines.append(f"Game ID: {metadata.get('game_id', '')}")
    lines.append(f"Split: {metadata.get('split', '')}")
    lines.append(f"Home Team: {metadata.get('home_team', '')}")
    lines.append(f"Away Team: {metadata.get('away_team', '')}")
    lines.append(f"Time: {metadata.get('time', '')}")
    lines.append(f"Home Players: {metadata.get('home_team_players_names', '')}")
    lines.append(f"Away Players: {metadata.get('away_team_players_names', '')}")
    lines.append("")
    lines.append("[PLAY BY PLAY]")
    lines.append(input_text)
    return "\n".join(lines).strip() + "\n"


def extract_jsonl_from_zip(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path) as archive:
        jsonl_names = [name for name in archive.namelist() if name.endswith(".jsonl")]
        if not jsonl_names:
            raise ValueError(f"No JSONL found in {zip_path}")
        if len(jsonl_names) != 1:
            raise ValueError(f"Expected exactly one JSONL in {zip_path}, found {jsonl_names}")

        with archive.open(jsonl_names[0]) as handle:
            return [json.loads(line) for line in handle.read().decode("utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def approximate_token_count(text: str) -> int:
    return len(text.split())


def read_concatenated_json_objects(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    position = 0
    records: list[dict] = []
    length = len(text)
    while position < length:
        while position < length and text[position].isspace():
            position += 1
        if position >= length:
            break
        record, next_position = decoder.raw_decode(text, position)
        records.append(record)
        position = next_position
    return records


def build_output_only_corpus(
    *,
    labels_path: Path,
    output_dir: Path,
    manifest_path: Path,
    token_budget: int,
) -> dict[str, object]:
    if labels_path.suffix == ".zip":
        records = extract_jsonl_from_zip(labels_path)
    elif labels_path.is_dir():
        records = []
        for split in ("train", "validation", "test"):
            split_path = labels_path / f"{split}.jsonl"
            if split_path.exists():
                records.extend(read_concatenated_json_objects(split_path))
    else:
        records = read_concatenated_json_objects(labels_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    selected: list[dict] = []
    total_tokens = 0
    for idx, record in enumerate(records, start=1):
        output_text = str(record.get("output", "")).strip()
        if not output_text:
            continue
        approx_tokens = approximate_token_count(output_text)
        game_id = str(record.get("game_id", f"doc-{idx:05d}"))
        split = str(record.get("split", "train"))
        file_name = f"{idx:05d}_{game_id}.txt"
        (output_dir / file_name).write_text(output_text + "\n", encoding="utf-8")
        manifest_item = {
            "id": idx,
            "file_name": file_name,
            "game_id": game_id,
            "split": split,
            "approx_tokens": approx_tokens,
            "approx_total_tokens": total_tokens + approx_tokens,
        }
        selected.append(manifest_item)
        total_tokens += approx_tokens
        if total_tokens >= token_budget:
            break

    write_jsonl(manifest_path, selected)
    return {
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "selected_docs": len(selected),
        "approx_total_tokens": total_tokens,
        "token_budget": token_budget,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess QFS dataset for GraphRAG experiments.")
    parser.add_argument(
        "--train-zip",
        default=r"C:\Users\Doohee Cho\Downloads\train.zip",
        help="Path to train.zip",
    )
    parser.add_argument(
        "--validation-zip",
        default=r"C:\Users\Doohee Cho\Downloads\validation.zip",
        help="Path to validation.zip",
    )
    parser.add_argument(
        "--test-zip",
        default=r"C:\Users\Doohee Cho\Downloads\test.zip",
        help="Path to test.zip",
    )
    parser.add_argument(
        "--output-dir",
        default=r"C:\Users\Doohee Cho\Desktop\github\graphrag\preprocessed_qfs",
        help="Directory for processed files",
    )
    parser.add_argument(
        "--build-output-only-corpus",
        action="store_true",
        help="Build an output-only GraphRAG input corpus from the preprocessed labels.",
    )
    parser.add_argument(
        "--output-only-budget",
        type=int,
        default=50000,
        help="Approximate token budget for the output-only corpus.",
    )
    parser.add_argument(
        "--output-only-dir",
        default=r"C:\Users\Doohee Cho\Desktop\github\graphrag\workspace\input_output_50k",
        help="Destination directory for the output-only GraphRAG corpus.",
    )
    parser.add_argument(
        "--output-only-manifest",
        default=r"C:\Users\Doohee Cho\Desktop\github\graphrag\preprocessed_qfs\output_only_50k_manifest.jsonl",
        help="Manifest JSONL describing the selected output-only corpus.",
    )
    args = parser.parse_args()

    splits = {
        "train": Path(args.train_zip),
        "validation": Path(args.validation_zip),
        "test": Path(args.test_zip),
    }

    output_dir = Path(args.output_dir)
    docs_dir = output_dir / "docs"
    labels_dir = output_dir / "labels"

    summary = []
    for split, zip_path in splits.items():
        records = extract_jsonl_from_zip(zip_path)
        docs: list[dict] = []
        labels: list[dict] = []

        for record in records:
            metadata = dict(record.get("metadata", {}))
            metadata["split"] = split
            game_id = metadata.get("game_id")
            docs.append(
                {
                    "id": game_id,
                    "split": split,
                    "text": build_document({**record, "metadata": metadata}),
                }
            )
            labels.append(
                {
                    "game_id": game_id,
                    "split": split,
                    "output": record.get("output", ""),
                    "metadata": metadata,
                }
            )

        write_jsonl(docs_dir / f"{split}.jsonl", docs)
        write_jsonl(labels_dir / f"{split}.jsonl", labels)
        summary.append((split, len(records)))

    result: dict[str, object] = {"output_dir": str(output_dir), "splits": summary}
    if args.build_output_only_corpus:
        labels_root = output_dir / "labels"
        train_labels = labels_root / "train.jsonl"
        if not train_labels.exists():
            raise FileNotFoundError(f"Missing preprocessed labels file: {train_labels}")
        output_only_result = build_output_only_corpus(
            labels_path=train_labels,
            output_dir=Path(args.output_only_dir),
            manifest_path=Path(args.output_only_manifest),
            token_budget=args.output_only_budget,
        )
        result["output_only_corpus"] = output_only_result

    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
