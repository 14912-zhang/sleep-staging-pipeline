# 小鼠睡眠分期流水线

[English](README.md) | 中文

端到端流水线：从原始 Intan 文件出发，用**三种开源睡眠分期方法**对小鼠
EEG/EMG 记录自动评分，一次性产出对比统计和出版级图表。

```
Intan DAT（int16，30 kHz，每通道一个文件）
   →  0.195 µV/bit 换算  →  分块抗混叠降采样到 1 kHz
   →  50/100 Hz 陷波  →  EDF
   →  REST · somnotate · sDREAMER   （4 s epoch；sDREAMER 按 1 s 打分后
     多数票归并到 4 s，Wake / NREM / REM）
   →  对齐、统计、图表
```

## 三种分期方法

| # | 方法 | 原理 | 输入 | 输出 |
|---|------|------|------|------|
| 1 | [**REST**](https://github.com/SukiyakiP/REST) | 预训练 Transformer（免训练，GPU 推理） | EDF（EEG 通道名含 `RF` + 一个 `EMG` 通道） | `.mat`，每 4 s epoch 一个评分（1=Wake 2=NREM 3=REM 4=伪迹） |
| 2 | [**somnotate**](https://github.com/paulbrodersen/somnotate) | LDA + HMM，用 12 h 人工标注 pilot 数据训练一次（[Zenodo doi:10.5281/zenodo.10200482](https://doi.org/10.5281/zenodo.10200482)），跨动物应用 | EDF（2×EEG + EMG） | `.hyp` 状态区间 |
| 3 | [**sDREAMER**](https://github.com/yzhaoinuw/sleep_scoring) | 预训练自蒸馏多模态专家混合 Transformer（免训练，CPU） | EDF（`RF_EEG` + `EMG`，推理前带通到 EEG 1–80 Hz / EMG 20–200 Hz） | `.npy`，每 1 s 一个 int8 评分（0=Wake 1=NREM 2=REM） |

在我们现有的录音上，各方法成对一致性在 88–94 % 量级，可作为交叉校验；
没有人工评分之前，任何单一方法都不是"金标准"。

## 输出示例

各方法 hypnogram（共识行中灰色 = 方法间不一致），2.7 h 录音
（示例图来自更早的三方法时期）：

![睡眠分期对比：各方法 hypnogram + 共识行](docs/images/methods_comparison.png)

每次运行还为每种方法产出一张细节图——hypnogram、EEG 频谱图、按状态着色的
EEG/EMG 波形（示例：REST，Wake 38.9 % / NREM 58.9 % / REM 2.2 %）：

![REST 分期细节：hypnogram、EEG 频谱、EEG 与 EMG 波形](docs/images/staging_REST.png)

图式约定：状态配色在所有面板间一致——粉 = Wake、蓝 = NREM、琥珀 = REM——
用于 hypnogram 行、EEG/EMG 面板的背景阴影以及按状态着色的行标签；
EEG 面板以 µV 表示、EMG 面板以 mV 表示；全部文字为 Arial/Helvetica。
仅显示端的伪迹处理：EEG 波形经 Hampel 去脉冲（滑动中位数离群替换，约 0.02 %
采样点）且 Y 轴自适应（p95×1.2），稀疏电极伪迹不再把波形压扁；EMG 波形保持
原始信号不处理。分期输入永不去做脉冲。

## 快检 GUI

PySide6 桌面 GUI（`gui/pipeline_gui.py`）是 notebook 旁的快速通道：查看四通道
波形与 §2.1 质量指标、挑选 EEG/EMG、跑 REST、可选做 iFLiP3/神经递质分析、把
结果登记进 `rest_ft` 训练集，并在同一窗口内嵌标注台人工复核。启动：

```bash
python -I gui/pipeline_gui.py
```

五个页签：① 四通道与选择 → ② 分析 → ③ 神经递质 (iFLiP3) → ④ 入训练集 →
⑤ 标注。界面与操作指南为英文：[`gui/README.md`](gui/README.md)、
[`gui/USAGE.md`](gui/USAGE.md)。

![GUI 页签①：通道选择与质量指标](gui/images/tab1_channels.png)

## Notebook 用法

[`sleep_staging_pipeline.ipynb`](sleep_staging_pipeline.ipynb) 一键跑完整条
流水线：DAT 导入 → REST + somnotate + sDREAMER → 统计 → 图表。它由
[`build_notebook.py`](build_notebook.py) 生成（notebook 正文为英文）——要改
就改生成器再重新生成，**不要手改 `.ipynb`**。

### 分步操作

1. **一次性准备**——建好三个 conda 环境（见[环境](#环境)），把 REST 权重放到
   `tools/REST/checkpoints/Deeper_and_wider/best_acc.pth`，把 somnotate
   克隆到 `tools/somnotate`，并把
   [yzhaoinuw/sleep_scoring](https://github.com/yzhaoinuw/sleep_scoring)
   克隆到 `tools/sleep_scoring`，同时从其 release v0.17.1 提取 sDREAMER
   权重到 `tools/sleep_scoring/models/sdreamer/checkpoints/`。所有被
   `.gitignore` 排除的内容（原始数据、`tools/`、运行输出）列在本文件末尾。
2. **打开 notebook**——Jupyter / VS Code，kernel 选 **`eegemg`**。
3. **只改第一个代码单元格的 *Recording info* 块**——这是你唯一需要碰的地方：
   ```python
   REC_DIR   = r"D:\code\eeg-emg\sample\1_261011_110852"  # Intan one-file-per-channel 文件夹
   REC_NAME  = "1"                                 # 输出文件前缀
   START     = datetime(2026, 10, 11, 11, 8, 52)   # 录音开始时间；不知道填 None
   TIME_CLIP = None                                # 例：(0, 1800) = 只分析前 30 分钟
   EEG_CH, EMG_CH = "EEG1", "EMG1"                 # 分期用通道；EEG_CH 会作为 REST 的 RF_EEG 输入
   ```
   通道文件（`amp-A-00X.dat`）按 `REC_DIR` **自动探测**，2-4 通道任意子集都能
   跑：分期需要 ≥1 个 EEG（A-003/A-004）+ ≥1 个 EMG（A-001/A-002）；somnotate
   还需要 EEG2（A-004），缺了会自动跳过。

   **分期通道可以任选**——把 `EEG_CH` / `EMG_CH` 设成任意一个检测到的标签即可，
   例如 `EEG_CH, EMG_CH = "EEG2", "EMG2"`。组合必须是 1 个 EEG + 1 个 EMG
   （填错类型或该通道缺失时，自动回退到该类型的第一个通道并打印 `[warn]`）。
   各部分分别吃什么：
   - **REST**——严格用所选的这一对：`EEG_CH` 写成 EDF 里的 `RF_EEG` 通道、
     `EMG_CH` 写成 `EMG`（REST 读名字含 `RF` 的通道）。
   - **somnotate**——固定读 `RF_EEG` + `EEG2` + `EMG`，即所选 EEG（额叶角色）
     **外加另一个 EEG** + 所选 EMG；录音只有一个 EEG 时跳过。注意它的跨动物
     模型对额叶/枕叶角色分配很敏感——换 `EEG_CH` 会交换这两个角色，可能显著
     改变 somnotate 的输出。
   - **sDREAMER**——严格用所选的这一对：读 EDF 里的 `RF_EEG` + `EMG`
     （与 REST 相同的通道）；`sdreamer` 环境或预训练权重缺失时跳过。
   - **图表与统计标签**——用所选的这一对。
4. **从上到下运行全部单元格。** 每次执行都会新建
   `results/<录音名><TAG>_<时间戳>/`，内含分期文件
   （`<录音><TAG>_REST_V2.0.mat`、`<录音><TAG>_automated.hyp`、
   `<录音><TAG>_sdreamer_1s.npy`）、
   `sleep_stats_summary.csv` 和全部图表（PNG + PDF 各一份）。历史运行
   永不覆盖。

### 跑完之后

- **换下一条录音**——再改一次配置块、重跑即可。1 kHz 降采样缓存（按源文件 +
  大小校验）与 somnotate 预处理/训练模型自动复用。
- **`START`** 只影响图顶部的钟表轴和 EDF 头元数据，**不影响分期结果**；
  填 `None` 则显示相对时间。
- **`TIME_CLIP = (start_s, end_s)`** 把分期、统计和图表限制在子区间
  （例如前 30 分钟 → `(0, 1800)`）。注意：somnotate 按整段录音做稳健标准化
  并对整个序列解码，短 clip 对同一时间窗的评分可能与全长运行不同
  （REST 不受影响）——跨运行对比请使用全长运行。
- **`RERUN = ["dat"]`** 强制从 DAT 重新降采样（一般用不着；新增或变动的文件
  会被缓存自动发现）。

### 按时间段重新出图（不重跑分期）

notebook 的分期末节（**8. Optional: re-plot a time window**）可以对任意时间段
重出第 7 节同款的图，完全不需要重跑分期：

1. 编辑该节的配置单元格：
   ```python
   FIG_CLIPS = [(0, 1800), (7200, None)]   # (起始秒, 结束秒)，录音内时间；None = 到结尾
   REPLOT_RUN_DIR = None                   # None = 本次运行的文件夹；旧结果填 RESULTS / "<文件夹名>"
   ```
2. 运行该节的单元格。每个窗口产出整套图——
   `fig_staging_<方法>_clip<起>-<止>.png/.pdf` 和
   `fig_methods_comparison_clip<起>-<止>.png/.pdf`——与该次运行自身的图放在
   同一个结果文件夹。
3. 分期结果从 `REPLOT_RUN_DIR` 读取、信号从 1 kHz 缓存读取，所以**关掉
   notebook 重开后也能用**。窗口自动对齐 4 s epoch 网格；x 轴保持绝对录音
   时间（窗口出现在全程图的正确位置，钟表轴一致）；全段图永不覆盖。

## 独立脚本

| 脚本 | 用途 |
|------|------|
| `convert_intan_to_edf.py` | Intan one-file-per-channel → EDF（分块 30 kHz → 1 kHz 降采样、50/100 Hz 陷波）；也是 `hampel_despike`（绘图阶段专用的显示端去脉冲原语）所在模块 |
| `gui/pipeline_gui.py` | 快检 GUI（见[快检 GUI](#快检-gui)）；用 `eegemg` 环境启动 |
| `rest_infer.py` | REST 单次推理——notebook 与 GUI 共用的同一代码路径 |
| `staging_plot.py` | 分期图渲染（notebook 与 GUI 共用）；`python -m staging_plot --self-test` |
| `pka_infer.py` | iFLiP3 荧光寿命分析（notebook §9 与 GUI 页签③） |
| `rest_decode.py` | 把 REST `.mat` 分数解码为逐 epoch 状态/标签 |
| `sdreamer_infer.py` | sDREAMER 适配器：推理前应用训练带宽（EEG 1–80 Hz、EMG 20–200 Hz） |

## 环境

- **`eegemg`**（conda，Python 3.11）——notebook kernel，依赖锁定在
  [`requirements.txt`](requirements.txt)：
  ```bash
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130  # GPU（CUDA 13）
  ```
  纯 CPU 机器先把两处 `+cu130` 本地版本标签删掉——REST 检测到 GPU 自动使用，
  否则自动回退 CPU。
- **`somnotate39`**（Python 3.9）——锁定在
  [`requirements-somnotate.txt`](requirements-somnotate.txt)。somnotate 依赖
  `pomegranate<1.0`，它只有 Python ≤ 3.9 的 wheel，所以 somnotate 以 notebook
  **子进程**方式运行（路径在配置单元设置；已设 `MPLBACKEND=Agg` 保证无头运行
  不崩）。
- **`sdreamer`**（Python 3.11）——仅供 sDREAMER 子进程使用：CPU torch + timm +
  einops + mne（不需要 CUDA；4.8 h 录音 CPU 推理约 5 s）。使用
  yzhaoinuw/sleep_scoring 附带的预训练权重；仓库根目录的适配器
  [`sdreamer_infer.py`](sdreamer_infer.py) 在推理前把信号带通到训练数据的采集
  带宽（EEG 1–80 Hz、EMG 20–200 Hz）——喂宽带信号会让预训练模型完全失效。

原始数据、第三方工具仓库和运行输出**有意不入库**（见 `.gitignore`）——
`results/` 里的一切都能从 DAT 文件经 notebook 完整复现。

## 通道映射——每条录音都要验证

放大器到 headstage 的接线很容易把通道角色接错。本流水线使用
**A-001/A-002 = EMG，A-003/A-004 = EEG**（分期用 EEG1/EMG1），由三项无假设
检验确认：

1. **同通道 delta–HF 相关**——EMG 通道高（约 0.45–0.48：低频与高频功率共变，
   肌肉来源）；EEG 通道低（0.10–0.17）。
2. **delta 功率 NREM/Wake 比值**——EEG 通道约 1.2–1.3，EMG 通道约 0.94。
3. **跨通道相关结构**——EMG 行全为正，EEG 行接近零。

低信噪比下靠肉眼看原始波形（"有尖峰 = EMG"）**不可靠**——请直接跑上述检验。
