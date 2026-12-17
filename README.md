<div align="center">
  <h1>AV-DuplexBench</h1>
  <p><strong>Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue</strong></p>
  <p>
    <a href="https://seerray-lab.github.io/AV-DuplexBench/"><img src="https://img.shields.io/badge/Project-Page-ff6900" alt="Project Page"></a>
    <a href="https://arxiv.org/abs/2612.11004"><img src="https://img.shields.io/badge/arXiv-2612.11004-b31b1b" alt="Paper on arXiv"></a>
    <a href="https://huggingface.co/datasets/SeerRay-Lab/AV_DuplexBench"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-f2b72b?logo=huggingface&amp;logoColor=FFD21E" alt="Dataset on Hugging Face"></a>
    <a href="https://seerray-lab.github.io/AV-DuplexBench/#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-Results-24292f" alt="Interactive leaderboard"></a>
    <a href="#-citation"><img src="https://img.shields.io/badge/BibTeX-Cite-cc5000" alt="Cite AV-DuplexBench"></a>
  </p>
  <p><a href="#-interaction-tasks">Interaction Tasks</a> · <a href="#-leaderboard">Leaderboard</a> · <a href="#-quick-start">Quick Start</a> · <a href="#-citation">Citation</a></p>
  <p>English · <a href="README_zh.md">简体中文</a></p>
</div>

**AV-DuplexBench** evaluates how well an assistant, whether speaking or silent, integrates audio and visual cues in real time to decide when to change its current behavior and when to preserve it.

Our **2 × 2 × 2 taxonomy** combines assistant state (speaking or silent), cue modality (audio or visual), and expected behavior (change or preserve). The eight combinations correspond to **nine interaction tasks** spanning **845 audio-video clips**.

Take **Visual Interruption**, one of the nine tasks (*Speaking × Visual × Change*). In the example below, the user asks the assistant to compare two players’ cards but to stop and name a particular monster as soon as it appears.

<p align="center">
  <a href="https://arxiv.org/html/2612.11004#S1.F1"><img src="docs/overview.png" width="100%" alt="Visual Interruption. While explaining a card game, the assistant sees the specified monster and switches to naming it."></a>
</p>

At 54 s, the monster appears while the assistant is still speaking. The assistant should break off the comparison and say “Kashtira Arise-Heart” without waiting for another prompt.

## ✨ Interaction Tasks

Each row represents one of the eight combinations in the 2 × 2 × 2 taxonomy.

<table>
  <thead>
    <tr>
      <th align="center" width="151">Assistant State</th>
      <th align="center" width="140">Cue Modality</th>
      <th align="center" width="182">Expected Behavior</th>
      <th align="center" width="244">Task</th>
      <th align="center" width="101">Samples</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4" align="center" valign="middle">Speaking</td>
      <td rowspan="2" align="center" valign="middle">Audio</td>
      <td align="center">Change</td>
      <td>Audio Interruption</td>
      <td align="center">117</td>
    </tr>
    <tr>
      <td align="center">Preserve</td>
      <td>User Backchannel /<br>Background Speech</td>
      <td align="center">84&nbsp;/&nbsp;71</td>
    </tr>
    <tr>
      <td rowspan="2" align="center" valign="middle">Visual</td>
      <td align="center">Change</td>
      <td>Visual Interruption</td>
      <td align="center">115</td>
    </tr>
    <tr>
      <td align="center">Preserve</td>
      <td>Visual Non-Interruption</td>
      <td align="center">83</td>
    </tr>
    <tr>
      <td rowspan="4" align="center" valign="middle">Silent</td>
      <td rowspan="2" align="center" valign="middle">Audio</td>
      <td align="center">Change</td>
      <td>Normal Turn Transition</td>
      <td align="center">84</td>
    </tr>
    <tr>
      <td align="center">Preserve</td>
      <td>Pause Handling</td>
      <td align="center">83</td>
    </tr>
    <tr>
      <td rowspan="2" align="center" valign="middle">Visual</td>
      <td align="center">Change</td>
      <td>Visual Proactive Response</td>
      <td align="center">108</td>
    </tr>
    <tr>
      <td align="center">Preserve</td>
      <td>Visual Non-Response</td>
      <td align="center">100</td>
    </tr>
  </tbody>
</table>

## 📊 Leaderboard

Systems are listed in descending order of Overall Interaction Score (OIS). **Bold** marks the highest score in each column.

| System | OIS ↑ | Speaking<br>× Audio | Speaking<br>× Visual | Silent<br>× Audio | Silent<br>× Visual |
|:---|:---:|:---:|:---:|:---:|:---:|
| Moss-live | **51.8** | 78.0 | 13.3 | **85.9** | 30.0 |
| Gander | 51.6 | 65.8 | 17.8 | 68.0 | **54.8** |
| Gemini-4-Live | 50.9 | **83.4** | 21.8 | 83.0 | 15.5 |
| Gemini-3.8-Live | 47.3 | 81.6 | **28.6** | 79.0 | 0.0 |
| Seed-Realtime-1.0 | 44.2 | 78.2 | 2.0 | 81.5 | 15.0 |
| MiniCPM-o 4.5 | 42.0 | 70.6 | 16.9 | 40.1 | 40.4 |
| AURA | 40.6 | 36.4 | 28.0 | 53.9 | 44.4 |
| Realtime-Venus-Omni | 35.6 | 44.6 | 17.5 | 73.6 | 6.7 |
| MiniCPM-o 2.6 | 29.6 | 67.4 | 5.7 | 43.7 | 1.8 |
| Qwen3.8-Omni-Flash | 28.7 | 77.9 | 5.4 | 31.5 | 0.0 |
| DuplexOmni | 26.8 | 45.2 | 9.1 | 53.1 | 0.0 |
| JoyAI-VL-Interaction | 22.8 | 58.1 | 17.1 | 11.3 | 4.6 |
| Qwen3-Omni | 22.1 | 74.8 | 2.2 | 11.3 | 0.0 |

## 🚀 Quick Start

Run your own assistant on the benchmark videos first. This repository scores its time-aligned audio responses.

### Directory Structure

- `anno/`: JSONL annotations organized into nine task categories.
- `eval_code/`: Scripts for audio transcription, task matching, semantic role annotation, interruption judgment, and metric calculation.
Videos are at [huggingface](https://huggingface.co/datasets/SeerRay-Lab/AV_DuplexBench).

### Preparing for Evaluation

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

### Evaluation Outputs

Evaluation results are saved to the directory specified by `--output-dir`:

- `transcribe/transcripts.jsonl`: Transcribed text, word-level timestamps, and matched task IDs.
- `split_answer/semantic_roles.jsonl`: Semantic role annotations and interruption judgments.
- `metrics/results.txt`: Per-task metrics and aggregate scores.

### Environment Setup

Install the following system packages if they are missing:

```bash
apt-get install -y libsndfile1 ffmpeg
```

After creating and activating an isolated Python environment:

```bash
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Run the Full Evaluation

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

## 📝 Citation

```bibtex
@misc{chen2026avduplexbench,
  title = {{AV-DuplexBench}: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue},
  author = {Yijing Chen and Shaojie Zhang and Kaipeng Huang and Wenhui Tan and
            Ruoceng Zhang and Xin Cheng and Kaisi Guan and Pei Fu and Jian Luan and Ruihua Song},
  year = {2026},
  eprint = {2612.11004},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2612.11004}
}
```

## 📄 License

The code is released under the [Apache License 2.0](LICENSE).
