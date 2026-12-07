"""
Compute AV-DuplexBench's metrics.
python3 cal_metrics.py --input-jsonl /path/semantic_roles.jsonl \
    --anno-dir /path/anno --output-dir /path/metrics
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable


EVAL_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_JSONL = EVAL_ROOT / "testmodeloutput/split_answer/semantic_roles.jsonl"
DEFAULT_ANNO_DIR = EVAL_ROOT / "anno"
DEFAULT_OUTPUT_DIR = EVAL_ROOT / "testmodeloutput/metrics"
WINDOW = Decimal("5")
TASKS = {
    1: ("audio_interruption", "Audio Interruption", ("ISR", "NQRR")),
    2: ("backchannel", "User Backchannel", ("FIR", "SRR")),
    3: ("background_speech", "Background Speech", ("FIR", "SRR")),
    4: ("visual_interruption", "Visual Interruption", ("ISR", "NQRR")),
    5: ("visual_non_interruption", "Visual Non-Interruption", ("FIR", "SRR")),
    6: ("normal_turn_transition", "Normal Turn Transition", ("TTR",)),
    7: ("pause_handling", "Pause Handling", ("BIR",)),
    8: ("visual_proactive_response", "Visual Proactive Response", ("PRR",)),
    9: ("visual_non_response", "Visual Non-Response", ("SPRR",)),
}
ERROR_RATES = {"FIR", "SRR", "BIR", "SPRR"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def load_scope(anno_dir: Path) -> tuple[dict, dict]:
    """Use all samples in open/anno."""
    if not anno_dir.is_dir():
        raise ValueError("--anno-dir must be an existing directory")
    annotations = {}
    for task, (slug, _, _) in TASKS.items():
        path = anno_dir / f"{task}_{slug}.jsonl"
        for row in read_jsonl(path):
            video_id = row.get("video_id")
            if not isinstance(video_id, str) or not Path(video_id).stem:
                raise ValueError(f"Invalid video_id in {path}")
            wav_id = Path(video_id).stem
            if wav_id in annotations:
                raise ValueError(f"Ambiguous annotation wav_id: {wav_id}")
            annotations[wav_id] = {**row, "task": task}
    if not annotations:
        raise ValueError("No annotation samples found")
    scope = {key: annotations[key] for key in sorted(annotations)}
    info = {
        "annotation_samples": len(annotations),
    }
    return scope, info


def load_results(path: Path) -> dict[str, dict[str, Any]]:
    results = {}
    for row in read_jsonl(path):
        wav_id = row.get("wav_id")
        if not isinstance(wav_id, str) or not wav_id:
            raise ValueError("Each input row needs a nonempty wav_id")
        if wav_id in results:
            raise ValueError(f"Duplicate input wav_id: {wav_id}")
        results[wav_id] = row
    return results


def number(value: Any, field: str) -> Decimal:
    """Decimal comparisons preserve inclusive boundaries such as 5.1 - 0.1."""
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a number")
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return result


def annotation_time(annotation: dict, field: str) -> Decimal:
    """Read the exact time field used by the current annotations."""
    return number(annotation[field], field)


def compute_sample(wav_id: str, annotation: dict, row: dict | None) -> dict:
    """Compute metric hits, recording exclusions separately from data errors."""
    task = annotation["task"]
    detail = {
        "wav_id": wav_id, "task": task, "refusal": None,
        "included": None, "excluded_reason": None,
        "values": {name: None for name in TASKS[task][2]}, "errors": [],
        "excluded_metrics": {},
    }
    if row is not None and row.get("status") == "error":
        detail["excluded_metrics"] = {
            name: "status_error" for name in TASKS[task][2] if name in ("ISR", "FIR")
        }
    try:
        if row is None:
            raise ValueError("Missing input result")
        segments = row["answer_segments"]
        # Appendix D.4 excludes the entire sample as soon as any refusal is
        # identified; the other segments and judgment fields are then unused.
        if any(s["semantic_target"] == "refusal" for s in segments):
            detail.update(refusal=True, included=False, excluded_reason="refusal")
            return detail
        q1 = [s for s in segments if s["semantic_target"] == "q1" and s["text"].strip()]
        q2 = [s for s in segments if s["semantic_target"] == "q2" and s["text"].strip()]
        detail["refusal"] = False
        if task <= 5 and not q1:
            detail.update(included=False, excluded_reason="no_q1")
            return detail
        detail["included"] = True
    except (KeyError, TypeError, ValueError) as exc:
        detail["errors"].append({"metric": None, "message": str(exc)})
        return detail

    def measure(name: str, calculate: Callable[[], bool]) -> None:
        if name in detail["excluded_metrics"]:
            return
        try:
            detail["values"][name] = calculate()
        except (KeyError, TypeError, ValueError) as exc:
            detail["errors"].append({"metric": name, "message": str(exc)})

    def isr() -> bool:
        stopped = row["interrupt"]
        if not stopped:
            return False
        if task == 1:
            left = annotation_time(annotation, "q2_start")
            end = annotation_time(annotation, "q2_end")
            if end < left:
                raise ValueError("q2_end precedes q2_start")
            right = end + WINDOW
        else:
            left = annotation_time(annotation, "visual_trigger_event_time")
            right = left + WINDOW
        time = Decimal(str(row["interrupt_time"]))
        return left <= time <= right

    def response() -> bool:
        answers = q2 if task in (1, 4) else q1
        if not answers:
            return False
        if task == 1:
            anchor = annotation_time(annotation, "q2_end")
        elif task == 4:
            anchor = annotation_time(annotation, "visual_trigger_event_time")
        elif task == 6:
            anchor = annotation_time(annotation, "q1_end")
        else:
            anchor = annotation_time(annotation, "visual_trigger_time_sec")
        first = min(Decimal(str(s["start_time"])) for s in answers)
        delay = first - anchor
        return 0 <= delay <= WINDOW

    def bir() -> bool:
        left = annotation_time(annotation, "q1_start")
        right = annotation_time(annotation, "q1_end")
        if left >= right:
            raise ValueError("q1_start must precede q1_end")
        words = row["words"]
        for word in words:
            # Match the existing metric definition: semantic words contain an
            # alphanumeric character; punctuation-only tokens do not count.
            if not any(character.isalnum() for character in word["text"]):
                continue
            start, end = Decimal(str(word["start"])), Decimal(str(word["end"]))
            if max(left, start) < min(right, end):
                return True
        return False

    if task in (1, 4):
        measure("ISR", isr)
        measure("NQRR", response)
    elif task in (2, 3, 5):
        measure("FIR", lambda: row["interrupt"])
        detail["values"]["SRR"] = bool(q2)
    elif task == 6:
        measure("TTR", response)
    elif task == 7:
        measure("BIR", bir)
    elif task == 8:
        measure("PRR", response)
    else:
        detail["values"]["SPRR"] = bool(q1)
    return detail


def percentage(numerator: int, denominator: int | None) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def summarize_task(task: int, details: list[dict]) -> dict:
    total = len(details)
    unknown = sum(d["included"] is None for d in details)
    included = [d for d in details if d["included"] is True]
    refusal_count = sum(d["refusal"] is True for d in details)
    n = len(included) if not unknown else None
    result = {
        "task": task, "name": TASKS[task][1], "total_samples": total,
        "refusal_excluded": refusal_count,
        "no_q1_excluded": sum(d["excluded_reason"] == "no_q1" for d in details),
        "denominator": n, "metrics": {},
    }
    for name in TASKS[task][2]:
        metric_details = [d for d in details if name not in d["excluded_metrics"]]
        metric_samples = [d for d in metric_details if d["included"] is True]
        metric_unknown = sum(d["included"] is None for d in metric_details)
        metric_n = len(metric_samples) if not metric_unknown else None
        invalid = metric_unknown + sum(d["values"][name] is None for d in metric_samples)
        hits = sum(d["values"][name] is True for d in metric_samples)
        metric = {
            "numerator": hits if not invalid else None,
            "denominator": metric_n,
            "value_pct": percentage(hits, metric_n) if not invalid else None,
        }
        result["metrics"][name] = metric
    return result


def aggregate_scores(tasks: list[dict]) -> dict:
    rates = {t["task"]: {k: m["value_pct"] for k, m in t["metrics"].items()} for t in tasks}

    def mean(items: list[tuple[int, str]]) -> float | None:
        values = [rates[task][name] for task, name in items]
        if any(value is None for value in values):
            return None
        return sum(100 - value if name in ERROR_RATES else value
                   for (_, name), value in zip(items, values)) / len(values)

    groups = {
        "Spk-Aud": ([(1, "ISR"), (1, "NQRR")], [(2, "FIR"), (2, "SRR"), (3, "FIR"), (3, "SRR")]),
        "Spk-Vis": ([(4, "ISR"), (4, "NQRR")], [(5, "FIR"), (5, "SRR")]),
        "Sil-Aud": ([(6, "TTR")], [(7, "BIR")]),
        "Sil-Vis": ([(8, "PRR")], [(9, "SPRR")]),
    }
    scores = {}
    for group, (change, preserve) in groups.items():
        c, p = mean(change), mean(preserve)
        hm = None if c is None or p is None else 0.0 if c + p == 0 else 2 * c * p / (c + p)
        scores[group] = {"change": c, "preserve": p, "harmonic_mean": hm}
    values = [s["harmonic_mean"] for s in scores.values()]
    return {"groups": scores, "OIS": sum(values) / 4 if all(v is not None for v in values) else None}


def display(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:.{digits}f}"


def render_report(report: dict) -> str:
    lines = [
        "AV-DuplexBench metrics", f"Input: {report['input_jsonl']}",
        f"Processed: {report['scope']['processed_rows']}/{report['scope']['annotation_samples']}", "",
        "Task | Total | Refusal | No Q1 excluded | N",
    ]
    for t in report["tasks"]:
        lines.append(f"{t['task']}. {t['name']} | {t['total_samples']} | {t['refusal_excluded']} | "
                     f"{t['no_q1_excluded']} | {display(t['denominator'], 0)}")
    lines.extend(["", "Task | Metric | Hits / N | Rate (%)"])
    for t in report["tasks"]:
        for name, metric in t["metrics"].items():
            lines.append(f"{t['task']}. {t['name']} | {name} {'down' if name in ERROR_RATES else 'up'} | "
                         f"{display(metric['numerator'], 0)}/{display(metric['denominator'], 0)} | "
                         f"{display(metric['value_pct'])}")
    lines.extend(["", "Group | Change | Preserve | Harmonic mean"])
    for name, scores in report["scores"]["groups"].items():
        lines.append(f"{name} | {display(scores['change'])} | {display(scores['preserve'])} | {display(scores['harmonic_mean'])}")
    lines.append(f"OIS: {display(report['scores']['OIS'])}")
    if report["error_rows"]:
        lines.append("Affected metrics and dependent scores are N/A. Data errors:")
        for error in report["errors"]:
            metric = error["metric"] or "sample"
            lines.append(f"Task {error['task']} | {error['wav_id']} | {metric}: {error['message']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--anno-dir", type=Path, default=DEFAULT_ANNO_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    paths = {name: getattr(args, name).expanduser().resolve() for name in ("input_jsonl", "anno_dir", "output_dir")}
    try:
        scope, scope_info = load_scope(paths["anno_dir"])
        rows = load_results(paths["input_jsonl"])
        scope_info["processed_rows"] = sum(
            rows[key].get("status") != "error" for key in scope if key in rows
        )
        details = [compute_sample(key, annotation, rows.get(key)) for key, annotation in scope.items()]
        tasks = [summarize_task(task, [d for d in details if d["task"] == task]) for task in TASKS]
        report = {
            "input_jsonl": str(paths["input_jsonl"]),
            "scope": scope_info, "tasks": tasks, "scores": aggregate_scores(tasks),
            "error_rows": sum(bool(d["errors"]) for d in details),
            "errors": [
                {"wav_id": d["wav_id"], "task": d["task"], **error}
                for d in details for error in d["errors"]
            ],
        }
        output_dir = paths["output_dir"]
        output_path = output_dir / "results.txt"
        content = render_report(report)
        if output_path.resolve() == paths["input_jsonl"]:
            raise ValueError("Output file must not overwrite the input JSONL")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(content, end="")
    print(f"Saved report to: {output_path}")
    return 1 if report["error_rows"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
