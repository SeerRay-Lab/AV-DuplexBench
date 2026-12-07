# AV-DupleBench评测

## 主要目录

- `anno/`：按 9 类任务组织的 JSONL 标注。
- `eval_code/`：语音转写、任务匹配、语义角色标注、打断判断和指标计算脚本。

## 评测准备

1. 助手回复音频目录：

   - 每个样本对应一个 WAV；仅保存模型输出音轨，不混入用户语音或原视频背景声音。
   - 音频时间轴应与对应视频/标注一致：从样本起点计时，按实际发声时间放置模型语音，
     未发声区间保留静音。
   - WAV 文件名去掉 .wav 后，必须等于标注 `video_id` 的文件名去掉扩展名。
     例如 `video_id` 为 `sample_001.mp4`，则对应音频为 `sample_001.wav`。
   - 输入应为可正常读取、时长大于 0 的 WAV；无回答的样本也应保留对应的静音 WAV。

2. `parakeet-tdt-0.6b-v2.nemo` 转写模型

   从 [Hugging Face 官方仓库](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)下载：
   [直接下载 .nemo 文件](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/resolve/main/parakeet-tdt-0.6b-v2.nemo)。


## 评测输出

运行生成的评测结果保存在 `--output-dir` 指定的目录：

- `transcribe/transcripts.jsonl`：转写文本、词级时间戳及匹配的任务。
- `split_answer/semantic_roles.jsonl`：语义角色标注及打断判断结果。
- `metrics/results.txt`：各任务指标和综合得分。

## 环境准备

系统软件缺失时安装：

```bash
apt-get install -y libsndfile1 ffmpeg
```

创建独立环境并进入环境之后：

```bash
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## 完整评测运行命令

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
