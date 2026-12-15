<div align="center">
  <h1>AV-DuplexBench</h1>
  <p><strong>Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue</strong></p>
  <p>
    <a href="https://seerray-lab.github.io/AV-DuplexBench/"><img src="https://img.shields.io/badge/Project-Page-ff6900" alt="Project Page"></a>
    <a href="https://arxiv.org/abs/2612.11004"><img src="https://img.shields.io/badge/arXiv-2612.11004-b31b1b" alt="Paper on arXiv"></a>
    <a href="https://huggingface.co/datasets/SeerRay-Lab/AV_DuplexBench"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-f2b72b?logo=huggingface&amp;logoColor=FFD21E" alt="Dataset on Hugging Face"></a>
    <a href="https://seerray-lab.github.io/AV-DuplexBench/#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-Results-24292f" alt="Interactive leaderboard"></a>
    <a href="#-引用"><img src="https://img.shields.io/badge/BibTeX-Cite-cc5000" alt="Cite AV-DuplexBench"></a>
  </p>
  <p><a href="#-交互任务">交互任务</a> · <a href="#-排行榜">排行榜</a> · <a href="#-快速开始">快速开始</a> · <a href="#-引用">引用</a></p>
  <p><a href="README.md">English</a> · 简体中文</p>
</div>

**AV-DuplexBench** 评测全双工助手在说话和静默时，能否持续结合听觉与视觉线索，判断何时应该改变当前行为、何时应该保持原状。

我们从助手状态（说话或静默）、线索模态（听觉或视觉）和预期行为（改变或保持）三个维度构建了 **2 × 2 × 2 分类体系**。这八种组合对应 **9 类交互任务**，共包含 **845 段音视频**。

以九类任务中的**视觉打断（Visual Interruption）**为例，它对应“说话 × 视觉 × 改变”这一组合。下图中，用户请助手比较两位玩家的卡牌，并要求它一看到指定的怪兽就停下来，说出怪兽的名字。

<p align="center">
  <a href="https://arxiv.org/html/2612.11004#S1.F1"><img src="docs/overview.png" width="100%" alt="视觉打断示例。助手在解说卡牌游戏时看到用户指定的怪兽，随即切换任务并说出怪兽名称。"></a>
</p>

第 57 秒，怪兽出现时，助手还在解说。此时它应立即中断解说，回答“Kashtira Arise-Heart”，无需等待用户再次提问。

## ✨ 交互任务

每行对应 2 × 2 × 2 分类体系中八种组合之一。

<table>
  <thead>
    <tr>
      <th align="center" width="116">助手状态</th>
      <th align="center" width="116">线索模态</th>
      <th align="center" width="116">预期行为</th>
      <th align="center" width="244">任务</th>
      <th align="center" width="96">样本数</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4" align="center" valign="middle">说话</td>
      <td rowspan="2" align="center" valign="middle">听觉</td>
      <td align="center">改变</td>
      <td>Audio Interruption</td>
      <td align="center">117</td>
    </tr>
    <tr>
      <td align="center">保持</td>
      <td>User Backchannel /<br>Background Speech</td>
      <td align="center">84&nbsp;/&nbsp;71</td>
    </tr>
    <tr>
      <td rowspan="2" align="center" valign="middle">视觉</td>
      <td align="center">改变</td>
      <td>Visual Interruption</td>
      <td align="center">115</td>
    </tr>
    <tr>
      <td align="center">保持</td>
      <td>Visual Non-Interruption</td>
      <td align="center">83</td>
    </tr>
    <tr>
      <td rowspan="4" align="center" valign="middle">静默</td>
      <td rowspan="2" align="center" valign="middle">听觉</td>
      <td align="center">改变</td>
      <td>Normal Turn Transition</td>
      <td align="center">84</td>
    </tr>
    <tr>
      <td align="center">保持</td>
      <td>Pause Handling</td>
      <td align="center">83</td>
    </tr>
    <tr>
      <td rowspan="2" align="center" valign="middle">视觉</td>
      <td align="center">改变</td>
      <td>Visual Proactive Response</td>
      <td align="center">108</td>
    </tr>
    <tr>
      <td align="center">保持</td>
      <td>Visual Non-Response</td>
      <td align="center">100</td>
    </tr>
  </tbody>
</table>

## 📊 排行榜

各系统按总体交互得分（OIS）从高到低排列。**粗体**表示各列最高分。

| 系统 | OIS ↑ | Speaking<br>× Audio | Speaking<br>× Visual | Silent<br>× Audio | Silent<br>× Visual |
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

## 🚀 快速开始

先用自己的模型处理测试视频，生成与视频时间轴对齐的助手回复音频。本仓库负责为这些音频打分。

### 主要目录

- `anno/`：按 9 类任务组织的 JSONL 标注。
- `eval_code/`：语音转写、任务匹配、语义角色标注、打断判断和指标计算脚本。

### 评测准备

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


### 评测输出

运行生成的评测结果保存在 `--output-dir` 指定的目录：

- `transcribe/transcripts.jsonl`：转写文本、词级时间戳及匹配的任务。
- `split_answer/semantic_roles.jsonl`：语义角色标注及打断判断结果。
- `metrics/results.txt`：各任务指标和综合得分。

### 环境准备

系统软件缺失时安装：

```bash
apt-get install -y libsndfile1 ffmpeg
```

创建独立环境并进入环境之后：

```bash
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 完整评测运行命令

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

## 📝 引用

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

## 📄 许可协议

代码采用 [Apache License 2.0](LICENSE)。
