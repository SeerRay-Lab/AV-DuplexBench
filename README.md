# AV-DupleBench Evaluation

## Directory Structure

- `anno/`: JSONL annotations organized into nine task categories.
- `eval_code/`: Scripts for audio transcription, task matching, semantic role annotation, interruption judgment, and metric calculation.
Videos are at [huggingface](https://huggingface.co/datasets/SeerRay-Lab/AV_DuplexBench).

## Preparing for Evaluation

1. Assistant response audio directory:

   - Each sample must have one WAV file containing only the model output audio. Do not mix in user speech or background audio from the source video.
   - The audio timeline must align with the corresponding video and annotations: measure time from the start of the sample,
     place model speech at its actual speaking times, and retain silence during intervals without speech.
   - The WAV filename without `.wav` must match the filename in the annotation's `video_id` without its extension.
     For example, if `video_id` is `sample_001.mp4`, the corresponding audio file must be named `sample_001.wav`.
   - Each input must be a readable WAV file with a duration greater than zero. For samples with no response, include a corresponding silent WAV file.

2. `parakeet-tdt-0.6b-v2.nemo` ASR model

   Download from the [official Hugging Face repository](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2):
   [Download the .nemo file directly](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/resolve/main/parakeet-tdt-0.6b-v2.nemo).

## Evaluation Outputs

Evaluation results are saved to the directory specified by `--output-dir`:

- `transcribe/transcripts.jsonl`: Transcribed text, word-level timestamps, and matched task IDs.
- `split_answer/semantic_roles.jsonl`: Semantic role annotations and interruption judgments.
- `metrics/results.txt`: Per-task metrics and aggregate scores.

## Environment Setup

Install the following system packages if they are missing:

```bash
apt-get install -y libsndfile1 ffmpeg
```

After creating and activating an isolated Python environment:

```bash
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Run the Full Evaluation

```bash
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
```
