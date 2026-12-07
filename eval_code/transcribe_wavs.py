"""
Transcribe WAVs with Parakeet, automatically reusing existing status=ok rows.
Match successful transcripts by wav_id; retry all other WAVs.
Pass the model checkpoint explicitly with --model (required; no default).
python eval_code/transcribe_wavs.py \
  --model parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo \
  --input-dir /path/outputaudio \
  --output-jsonl /path/transcripts.jsonl \
  --gpu 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import traceback

ASR_RATE = 16000


def write_jsonl(path: Path, records: list[dict], *, append: bool = False) -> None:
    """Write directly and make completed rows durable before continuing."""
    data = b"".join(json_bytes(record) for record in records)
    with path.open("ab" if append else "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def discover_wavs(root: Path) -> list[Path]:
    return sorted(
        (path for path in root.rglob("*")
         if path.is_file() and path.suffix.lower() == ".wav"),
        key=str,
    )


def wav_id(path: Path) -> str:
    return path.stem


def prepare_wav(path: Path, temp_dir: Path) -> dict:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    path = path.absolute()
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if not len(audio) or rate <= 0 or audio.shape[1] <= 0:
        raise ValueError("Empty or invalid WAV")
    if not np.isfinite(audio).all():
        raise ValueError("Nonfinite WAV samples")
    mono = audio.mean(axis=1)
    duration = len(mono) / rate
    active = np.flatnonzero(np.abs(mono) > 1e-7)
    start = max(0, int(active[0]) - round(0.35 * rate)) if len(active) else 0
    end = min(len(mono), int(active[-1]) + 1 + round(0.35 * rate)) if len(active) else len(mono)
    all_silent = not len(active)
    temp_path = None
    if not all_silent:
        cropped = mono[start:end]
        if rate != ASR_RATE:
            common = math.gcd(rate, ASR_RATE)
            cropped = resample_poly(cropped, ASR_RATE // common, rate // common)
        temp_path = temp_dir / (hashlib.sha256(str(path).encode()).hexdigest() + ".wav")
        sf.write(str(temp_path), cropped, ASR_RATE, subtype="FLOAT")
    return {
        "path": path, "wav_id": wav_id(path),
        "duration": duration,
        "crop_start_sec": start / rate,
        "all_silent": all_silent, "temp_path": temp_path,
    }


def normalize_words(text: str, words: list[dict]) -> list[dict]:
    words = [dict(word, text=word["text"].strip()) for word in words if word["text"].strip()]
    tokens = re.findall(r"\S+", text)
    if tokens == [word["text"] for word in words]:
        return words
    aligned = []
    offset = 0
    for token in tokens:
        parts = []
        combined = ""
        while combined != token:
            if offset >= len(words):
                raise ValueError(f"Cannot align word timestamps with text token {token!r}")
            part = words[offset]
            parts.append(part)
            combined += part["text"]
            offset += 1
            if not token.startswith(combined):
                raise ValueError(f"Cannot align word timestamps with text token {token!r}")
        aligned.append({
            "start": parts[0]["start"], "end": parts[-1]["end"], "text": token,
        })
    if offset != len(words):
        raise ValueError("Unused word timestamps after text alignment")
    return aligned


def make_record(
    prepared: dict,
    *,
    text: str,
    words: list[dict],
    status: str,
) -> dict:
    return {
        "wav_id": prepared["wav_id"],
        "path": str(prepared["path"]),
        "status": status,
        "duration": prepared["duration"],
        "text": text,
        "words": words,
    }


def valid_success_record(record: dict) -> bool:
    """Check duration, nondecreasing word starts and text alignment before writing."""
    try:
        duration = record["duration"]
        if (not isinstance(duration, (int, float)) or not math.isfinite(duration)
                or duration <= 0 or not isinstance(record["words"], list)):
            return False
        words = record["words"]
        previous = -1.0
        for word in words:
            start, end = word["start"], word["end"]
            if (not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                    or not math.isfinite(start) or not math.isfinite(end)
                    or not 0 <= start <= end <= duration + 1e-6
                    or start < previous
                    or not isinstance(word["text"], str) or not word["text"]):
                return False
            previous = start
        if re.findall(r"\S+", record["text"]) != [word["text"] for word in words]:
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def load_resume_records(path: Path, wav_ids: list[str]) -> dict[str, dict]:
    """Reuse ok rows by wav_id; saved paths do not affect matching."""
    expected = set(wav_ids)
    records = {}
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}")
            identifier = record.get("wav_id")
            if not isinstance(identifier, str):
                raise ValueError(f"Invalid wav_id in {path}:{line_number}: {identifier!r}")
            if identifier not in expected or record.get("status") != "ok":
                continue
            # A later ok row replaces an earlier ok row for the same wav_id.
            records[identifier] = record
    return records


def result_from_hypothesis(hyp: object, prepared: dict) -> dict:
    text = hyp.text.strip()
    timestamps = hyp.timestamp
    if not isinstance(timestamps, dict):
        raise ValueError("Parakeet did not return a timestamp dictionary")
    raw_words = timestamps["word"]
    duration = prepared["duration"]
    offset = prepared["crop_start_sec"]
    words = []
    previous = -1.0
    for item in raw_words:
        start = float(item["start"]) + offset
        end = float(item["end"]) + offset
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Nonfinite word timestamp")
        if start < 0 or end < start or start < previous:
            raise ValueError(f"Invalid word timestamp: {item}")
        if end > duration + 0.25 + 1e-6:
            raise ValueError(f"Word timestamp beyond WAV: {end} > {duration}")
        words.append({
            "start": round(min(start, duration), 6),
            "end": round(min(end, duration), 6),
            "text": item["word"],
        })
        previous = start
    if text and not words:
        raise ValueError("Nonempty text without word timestamps")
    if words and not text:
        text = " ".join(word["text"] for word in words).strip()
    try:
        words = normalize_words(text, words)
    except ValueError:
        # Rare decoder tokenization mismatches should not discard a usable
        # word-timed transcript. Keep the timed tokens and reconstruct text.
        text = " ".join(word["text"].strip() for word in words if word["text"].strip())
        words = normalize_words(text, words)
        print(f"Using word-timestamp text for {prepared['wav_id']}", flush=True)
    return make_record(
        prepared, text=text, words=words,
        status="ok" if text else "empty_text",
    )


def load_model(model_path: Path, gpu: str, memory_fraction: float):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    model = nemo_asr.models.ASRModel.restore_from(
        restore_path=str(model_path), map_location="cpu"
    )
    model = model.cuda().eval()
    decoding = model.cfg.decoding
    with open_dict(decoding):
        decoding.strategy = "greedy_batch"
        decoding.compute_timestamps = True
        decoding.greedy.use_cuda_graph_decoder = True
    model.change_decoding_strategy(decoding, verbose=False)
    model.decoding.decoding.decoding_computer.force_cuda_graphs_mode("no_while_loops")
    return model, torch


def infer(model, torch, prepared: list[dict]) -> list[dict]:
    with torch.inference_mode():
        hypotheses = model.transcribe(
            [str(item["temp_path"]) for item in prepared],
            timestamps=True, batch_size=len(prepared), num_workers=0, verbose=False,
        )
    if len(hypotheses) != len(prepared):
        raise ValueError("Mismatched number of hypotheses")
    return [
        result_from_hypothesis(hypothesis, item)
        for hypothesis, item in zip(hypotheses, prepared)
    ]


def transcribe_all(args: argparse.Namespace) -> int:
    root = args.input_dir.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Input is not a directory: {root}")
    paths = discover_wavs(root)
    if not paths:
        raise ValueError(f"No WAV files found under {root}")
    path_keys = [str(path) for path in paths]
    output = args.output_jsonl.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    errors_path = output.parent / f"{output.stem}.errors.jsonl"
    records: dict[str, dict] = {}
    errors: list[dict] = []
    if output.exists():
        resume_records = load_resume_records(output, [wav_id(path) for path in paths])
        records = {
            str(path): resume_records[wav_id(path)]
            for path in paths if wav_id(path) in resume_records
        }
        pending = [
            path for path in paths if str(path) not in records
        ]
        print(
            f"resume: reused={len(records)} pending={len(pending)}",
            flush=True,
        )
        if not pending:
            write_jsonl(output, [records[key] for key in path_keys])
            errors_path.unlink(missing_ok=True)
            print(f"Total: {len(paths)}; Completed: {len(records)}; Errors: 0.", flush=True)
            return 0
    else:
        pending = paths
    temp_root = Path.cwd() / "tmp"
    temp_root.mkdir(exist_ok=True)
    print(
        f"found={len(paths)} ready={len(pending)} "
        f"errors={len(errors)} gpu={args.gpu}",
        flush=True,
    )
    write_jsonl(output, [records[key] for key in path_keys if key in records])
    errors_path.unlink(missing_ok=True)
    model = torch = None
    position = 0
    while position < len(pending):
        batch_items = pending[position:position + args.batch_size]
        batch_error_start = len(errors)
        with tempfile.TemporaryDirectory(prefix="open_parakeet_", dir=temp_root) as temp_name:
            prepared_batch = []
            for path in batch_items:
                try:
                    prepared = prepare_wav(path, Path(temp_name))
                    if prepared["all_silent"]:
                        record = make_record(
                            prepared, text="", words=[], status="empty_text"
                        )
                        records[str(path)] = record
                    else:
                        prepared_batch.append(prepared)
                except Exception as exc:
                    records[str(path)] = {"status": "error"}
                    errors.append({
                        "wav_id": wav_id(path), "path": str(path),
                        "stage": "prepare", "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    })
            if prepared_batch:
                if model is None:
                    model, torch = load_model(
                        args.model, args.gpu, args.gpu_memory_fraction
                    )
                try:
                    results = infer(model, torch, prepared_batch)
                    pairs = list(zip(prepared_batch, results))
                except Exception as exc:
                    print(f"Batch failed: {exc!r}", flush=True)
                    batch_traceback = traceback.format_exc()
                    pairs = []
                    for prepared in prepared_batch:
                        records[str(prepared["path"])] = {"status": "error"}
                        errors.append({
                            "wav_id": prepared["wav_id"],
                            "path": str(prepared["path"]),
                            "stage": "infer", "error": repr(exc),
                            "traceback": batch_traceback,
                        })
                for prepared, record in pairs:
                    records[str(prepared["path"])] = record
        for path in batch_items:
            record = records[str(path)]
            if record["status"] != "error":
                if not valid_success_record(record):
                    raise RuntimeError(f"Invalid transcript before output: {path}")
        # Error placeholders are only for accounting; persist successful rows here.
        write_jsonl(
            output,
            [
                records[str(path)] for path in batch_items
                if records[str(path)]["status"] != "error"
            ],
            append=True,
        )
        if len(errors) > batch_error_start:
            write_jsonl(errors_path, errors[batch_error_start:], append=True)
        position += len(batch_items)
        print(
            f"processed={position}/{len(pending)} "
            f"completed={sum(r['status'] != 'error' for r in records.values())} "
            f"errors={len(errors)}",
            flush=True,
        )
    remaining_errors = sum(record["status"] == "error" for record in records.values())
    print(
        f"Total: {len(paths)}; Completed: {len(records) - remaining_errors}; Errors: {remaining_errors}.",
        flush=True,
    )
    return int(bool(remaining_errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="WAV root; scans subdirectories")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="NeMo .nemo model file for transcription")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.6)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 < args.gpu_memory_fraction <= 1:
        parser.error("--gpu-memory-fraction must be in (0, 1]")
    return transcribe_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
