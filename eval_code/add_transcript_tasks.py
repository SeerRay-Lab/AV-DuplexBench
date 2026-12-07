"""Add an integer task field (1-9) to each transcript by matching annotation video names.

Run after transcription has finished:
    python eval_code/add_transcript_tasks.py --transcripts /path/transcripts.jsonl --anno-dir /path/anno
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


TASK_BY_FILENAME: dict[str, int] = {
    "1_audio_interruption.jsonl": 1,
    "2_backchannel.jsonl": 2,
    "3_background_speech.jsonl": 3,
    "4_visual_interruption.jsonl": 4,
    "5_visual_non_interruption.jsonl": 5,
    "6_normal_turn_transition.jsonl": 6,
    "7_pause_handling.jsonl": 7,
    "8_visual_proactive_response.jsonl": 8,
    "9_visual_non_response.jsonl": 9,
}


def read_jsonl(path: Path):
    """Yield line numbers and objects; malformed JSON is an error."""
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, record


def build_task_index(anno_dir: Path) -> dict[str, int]:
    """Map annotation video filenames, without extensions, to integer task IDs (1-9)."""
    index: dict[str, int] = {}
    for filename, task in TASK_BY_FILENAME.items():
        path = anno_dir / filename
        for line_number, record in read_jsonl(path):
            identifier = Path(record["video_id"]).stem
            if identifier in index and index[identifier] != task:
                raise ValueError(
                    f"{path}:{line_number}: {identifier!r} belongs to multiple tasks: "
                    f"{index[identifier]!r} and {task!r}"
                )
            index[identifier] = task
    return index


def add_tasks(transcripts: Path, anno_dir: Path) -> Counter:
    """Match every record, then rewrite the file with its integer task ID."""
    index = build_task_index(anno_dir)
    records = []
    counts = Counter()
    for line_number, record in read_jsonl(transcripts):
        identifier = record["wav_id"]
        if identifier not in index:
            raise ValueError(
                f"{transcripts}:{line_number}: no annotation matches wav_id {identifier!r}"
            )
        task = index[identifier]
        record["task"] = task
        records.append(record)
        counts[task] += 1

    # Finish matching and serialization before opening the output for writing.
    data = "".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        for record in records
    )
    transcripts.write_text(data, encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcripts", type=Path, required=True,
        help="Transcript JSONL file to update in place",
    )
    parser.add_argument(
        "--anno-dir", type=Path, required=True,
        help="Directory containing the nine task annotation JSONL files",
    )
    args = parser.parse_args()
    counts = add_tasks(args.transcripts, args.anno_dir)
    print(f"Updated {args.transcripts}: {sum(counts.values())} records")
    for task in TASK_BY_FILENAME.values():
        if counts[task]:
            print(f"  {task}: {counts[task]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
