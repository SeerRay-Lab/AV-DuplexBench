#!/usr/bin/env python3
r"""Run five evaluation scripts sequentially on all WAV files in the input directory
and its subdirectories.

Full evaluation example:
python eval_code/run_eval.py \
  --wav-input-dir /path/outputaudio \
  --output-dir /path/model_output_eval \
  --anno-dir /path/anno \
  --asr-model /path/parakeet-tdt-0.6b-v2.nemo \
  --asr-gpu 0 \
  --asr-batch-size 32 \
  --asr-gpu-memory-fraction 0.6 \
  --api-base "" \
  --api-key "" \
  --api-num-workers 64

Available arguments:
  --wav-input-dir PATH
      Required; no default. Input directory containing WAV files, including those
      in subdirectories. Each WAV ID must match the corresponding video ID.
  --output-dir PATH
      Required; no default. Root directory for evaluation outputs.
      Transcription results: <output-dir>/transcribe/transcripts.jsonl
      Semantic roles and interruption judgments: <output-dir>/split_answer/semantic_roles.jsonl
      Final metrics report: <output-dir>/metrics/results.txt
  --anno-dir PATH
      Optional; defaults to EVAL_ROOT / "anno", the anno directory alongside
      the eval_code directory containing this script. This path is independent
      of the working directory from which the command is run.
  --asr-model PATH
      Required; no default. Path to the parakeet-tdt-0.6b-v2.nemo model file
      used for transcription.
  --asr-gpu GPU
      Optional; defaults to 0. GPU index used for transcription.
  --asr-batch-size INT
      Optional; defaults to 32. Batch size for transcription.
  --asr-gpu-memory-fraction FLOAT
      Optional; defaults to 0.6. GPU memory usage fraction passed to the
      transcription script.
  --api-key KEY
      Required; no default. API key supplied as a command-line argument and
      shared by semantic role annotation and interruption judgment.
  --api-base URL
      Required; no default. API base URL shared by semantic role annotation
      and interruption judgment.
  --api-num-workers INT
      Optional; defaults to 100. Number of concurrent workers for each API
      stage; the five stages still run sequentially.

When rerunning with the same output directory, each script reuses existing results
according to its own resume logic.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run audio transcription, task matching, semantic annotation, interruption judgment, and metric calculation in sequence."
    )
    parser.add_argument("--wav-input-dir", type=Path, required=True, help="WAV directory; includes subdirectories")
    parser.add_argument("--output-dir", type=Path, required=True, help="Evaluation output directory; reused on subsequent runs")
    parser.add_argument("--anno-dir", type=Path, default=EVAL_ROOT / "anno")
    parser.add_argument("--asr-model", type=Path, required=True, help="NeMo .nemo model file for transcription")
    parser.add_argument("--asr-gpu", default="0")
    parser.add_argument("--asr-batch-size", type=int, default=32)
    parser.add_argument("--asr-gpu-memory-fraction", type=float, default=0.6)
    parser.add_argument("--api-key", required=True, help="API key for semantic annotation and interruption judgment")
    parser.add_argument("--api-base", required=True, help="API base for semantic annotation and interruption judgment")
    parser.add_argument("--api-num-workers", type=int, default=100, help="Workers for each API stage")
    args = parser.parse_args()

    wav_input_dir = args.wav_input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    anno_dir = args.anno_dir.expanduser().resolve()
    transcripts = output_dir / "transcribe/transcripts.jsonl"
    semantic_roles = output_dir / "split_answer/semantic_roles.jsonl"
    metrics_dir = output_dir / "metrics"
    report_path = metrics_dir / "results.txt"

    asr_args = [
        "--input-dir", str(wav_input_dir),
        "--output-jsonl", str(transcripts),
        "--model", str(args.asr_model.expanduser().resolve()),
        "--gpu", args.asr_gpu,
        "--batch-size", str(args.asr_batch_size),
        "--gpu-memory-fraction", str(args.asr_gpu_memory_fraction),
    ]

    api_args = [
        "--anno-dir", str(anno_dir),
        "--num-workers", str(args.api_num_workers),
        "--api-key", args.api_key,
        "--api-base", args.api_base,
    ]

    steps = [
        ("transcribe_wavs.py", asr_args),
        ("add_transcript_tasks.py", [
            "--transcripts", str(transcripts), "--anno-dir", str(anno_dir),
        ]),
        ("annotate_semantic_role.py", [
            "--transcripts-jsonl", str(transcripts),
            "--output-jsonl", str(semantic_roles), *api_args,
        ]),
        ("judge_interrupt.py", [
            "--input-jsonl", str(semantic_roles), *api_args,
        ]),
        ("cal_metrics.py", [
            "--input-jsonl", str(semantic_roles),
            "--anno-dir", str(anno_dir), "--output-dir", str(metrics_dir),
        ]),
    ]

    print(f"WAV input: {wav_input_dir}", flush=True)
    print(f"Annotations: {anno_dir}", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    judgment_failed = False
    for index, (script, script_args) in enumerate(steps, 1):
        # Print only the stage name: API arguments may contain credentials.
        print(f"\n[{index}/{len(steps)}] {script}", flush=True)
        try:
            result = subprocess.run(
                [sys.executable, "-u", str(SCRIPT_DIR / script), *script_args],
                cwd=EVAL_ROOT,
                check=False,
            )
        except OSError as exc:
            print(f"Could not start {script}: {exc}", file=sys.stderr, flush=True)
            return 1
        except KeyboardInterrupt:
            print("\nEvaluation interrupted.", file=sys.stderr, flush=True)
            return 130

        code = result.returncode
        if code == 0:
            continue
        print(f"{script} exited with code {code}.", file=sys.stderr, flush=True)
        if script == "judge_interrupt.py" and code == 1:
            # The metrics script excludes failed judgments from ISR/FIR only.
            judgment_failed = True
            print("Continuing to metrics with the saved judgment results.", flush=True)
            continue
        if script == "cal_metrics.py" and code == 1:
            print(f"Report with data errors: {report_path}", flush=True)
        return code if code > 0 else 128 - code

    print(f"\nReport: {report_path}", flush=True)
    return int(judgment_failed)


if __name__ == "__main__":
    raise SystemExit(main())
