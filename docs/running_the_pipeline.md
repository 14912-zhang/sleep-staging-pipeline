# 运行睡眠分期管线（有 PKA / 无 PKA）

面向"我有一条新录音，怎么把它跑出来"的场景。本文只讲操作；通道映射的
验证过程与 somnotate/sDREAMER 的适配细节见 `README.md` 与 notebook 内说明。

```
Intan DAT (30 kHz)
  → 1 kHz 缓存 → EDF
  → REST · somnotate · sDREAMER 三种分期
  → 对齐、统计、图
  →（可选）PKA iFLiP3 叠加（第 9 段，需要 2P 门控文件）
```

**不要手改 `sleep_staging_pipeline.ipynb`**：它是 `build_notebook.py` 生成的。
要改行为就改 `.py`，再重新生成。

---

## 1. 环境

| 用途 | 解释器 | 说明 |
|------|--------|------|
| notebook 内核、REST、画图 | `eegemg`（Python 3.11） | 主环境 |
| somnotate 子进程 | `D:\anaconda\envs\somnotate39\python.exe` | 路径已写死在配置里 |
| sDREAMER 子进程 | `D:\anaconda\envs\sdreamer\python.exe` | 路径已写死在配置里 |

JupyterLab 装在 base 环境（4.3.4），而 `eegemg` 内核注册在用户级
（`%APPDATA%\jupyter\kernels\eegemg`），所以 **base 的 jupyter-lab 能直接用
eegemg 内核**，不需要在 eegemg 里另装。`eegemg` 里没有 nbconvert/jupyterlab，
无头执行用 `jupyter-execute`（见第 3 节）。

首次使用前确认这些 gitignored 的第三方件在位（缺失会对应跳过或报错）：

- `tools/REST/checkpoints/Deeper_and_wider/best_acc.pth`
- `tools/somnotate/`（somnotate39 是 editable 安装，指向这里）
- `tools/sleep_scoring/models/sdreamer/checkpoints/`（release v0.17.1 的权重）

---

## 2. 配置：只改"Recording info"块

第 1 个代码单元（`build_notebook.py` 里标着 `Recording info (edit this block)`）：

```python
REC_DIR  = r"D:\spike-test\eeg\20261025\Animal7004_261025_102528"
REC_NAME = "7004"                              # 输出前缀 + 缓存名前缀
START    = datetime(2026, 10, 25, 10, 25, 28)  # 保存开始的墙钟时间
TIME_CLIP = None                               # 或 (起始秒, 结束秒)
RERUN = []                                     # 或 ["dat"]
```

- `REC_DIR`：Intan one-file-per-channel 文件夹，**必须含 `time.dat`**。
- `REC_NAME`：决定 `results/<REC_NAME>_<时间戳>/`、缓存
  `edf/cache/<REC_NAME>_amp-A-00X_1000.npy`、somnotate 中间文件
  `somnotate_run/data/processed/<REC_NAME>.npy`。同一只动物不同会话建议
  用不同名字（如 `7004b`），避免中间件互相覆盖。
- `START`：**不要直接信文件夹名**。RHX 用 GUI 会话开始时间命名，可能比真正
  开始保存早几分钟。用 `文件 mtime − 时长` 反推：

  ```bash
  D:/anaconda/envs/eegemg/python.exe -c "import os; s=os.path.getsize(r'D:\...\amp-A-003.dat'); print(s/2/30000, 's =', s/2/30000/3600, 'h')"
  ```

  再用 mtime 减去它。本例：mtime 17:20:26 − 6 h 54 m 56 s ≈ 10:25:30，
  与文件夹名 10:25:28 只差 2 s。不知道就写 `None`，图的上轴会变成"经过时间"。
- `TIME_CLIP`：只分析其中一段（秒，相对录音起点）。输出目录名会带
  `_clipA-B`，方便区分。

**无 PKA 的录音**：把第 9.1 段的三个 PKA 路径指向这条录音目录（文件不存在即可）：

```python
PKA_DIR    = Path(REC_DIR)
PKA_FILE   = PKA_DIR / "Animal7004-BG2.0.iFLiP3"
PKA_BGFILE = PKA_DIR / "BG+EEG" / "BG2.0.iFLiP3"
```

这一步不是为了"跳过"（跳过是自动的），而是**防止误用**：如果 `REC_DIR` 里
恰好有 `board-ANALOG-IN-1.dat`，而 PKA 路径还留着上一条录音的文件，第 9 段
会把别的小鼠的成像叠加到这条录音上。

通道映射不需要改：`A-001/A-002 = EMG`、`A-003/A-004 = EEG`，程序自动检测
文件存在情况，`EEG_CH=EEG1`、`EMG_CH=EMG1`（即 A-003 / A-001 进分期）。
同一个"类型"里选哪一路，见下一节。

### 2.1 怎么选通道

**硬约束**（不满足就直接报错或跳过）：

- 至少 1 路 EEG（A-003/A-004）+ 1 路 EMG（A-001/A-002）；
- `somnotate` 额外要求两路 EEG 都在（它固定读 `RF_EEG + EEG2 + EMG`），
  只有 2 通道的录音会跳过 somnotate；
- `REST` 只用 `EEG_CH` 这一路（在 EDF 里命名为 `RF_EEG`），sDREAMER 用
  `RF_EEG + EMG`。所以 `EEG_CH` 是真正决定分期结果的那一个开关，
  `EMG_CH` 影响 REST/sDREAMER 的 EMG 输入。

**选法**：不看波形"像不像"，用四个可算的指标在同一条录音上比（用任意一次
已完成 run 的分期做标签，只在 1 kHz 缓存上算，不重跑管线）：

| 指标 | 怎么算 | EEG 期望 | EMG 期望 |
|---|---|---|---|
| 状态对比度 | δ(1–4 Hz) 功率的中位数：NREM / Wake | 越大越好（≥2×） | 不适用 |
| 高频占比 | 120–200 Hz 功率 / 总功率 | 小（EMG 串扰会让它变大） | 大是正常的（它就是肌电） |
| 工频污染 | 49–51 Hz / 40–60 Hz | 小 | 小 |
| 伪迹比例 | `|x| > 6×1.4826×MAD` 的样本占比 | 小 | 小 |
| 肌电分离度 | Wake / NREM 的 RMS 之比、以及其 AUC | 不适用 | 越大越好（≥2×） |
| 同类型互相关 | 两路原始信号的 Pearson r | 中等正相关正常 | 强反相或强相关都说明串扰 |

```python
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import loadmat

FS, EP = 1000, 4
RUN = Path("results/7004_20261026_111823")          # 任意一次已完成的 run
REC = "7004"                                        # 你的 REC_NAME 前缀
score = loadmat(RUN / f"{REC}_REST_V2.0.mat")["score"].ravel().astype(int)
for f in sorted(Path("edf/cache").glob(f"{REC}_amp-A-00?_1000.npy")):
    x = np.load(f).astype(float)
    n = min(score.size, len(x) // (EP * FS))
    ep = x[:n * EP * FS].reshape(n, EP * FS)
    fr, P = signal.welch(ep, fs=FS, nperseg=2 * FS, axis=1)
    band = lambda lo, hi: P[:, (fr >= lo) & (fr <= hi)].sum(1)
    delta, hf, line = band(1, 4), band(120, 200), band(49, 51)
    w, nr = score[:n] == 1, score[:n] == 2
    rms = np.sqrt((ep ** 2).mean(1))
    print(f"{f.stem:26s} δN/δW {np.median(delta[nr])/np.median(delta[w]):5.2f}x  "
          f"HF {100*np.median(hf/P.sum(1)):5.2f}%  "
          f"50Hz {100*np.median(line/band(40, 60)):5.1f}%  "
          f"RMS W/N {np.median(rms[w])/np.median(rms[nr]):5.2f}x")
```

**7004 实测**（6.92 h，标签用 A-003 那次的分期）：

| 通道 | RMS | δ NREM/Wake | 120–200 Hz | 伪迹 | 50 Hz | 结论 |
|---|---|---|---|---|---|---|
| A-003 EEG1 | 86 µV | **3.4×** | 1.3% | 0.51% | 46% | 首选 EEG |
| A-004 EEG2 | 56 µV | 1.6× | 4.3% | 0.97% | 49% | 状态对比弱、高频串扰多 |
| A-001 EMG1 | 41 µV | — | 13.5% | 2.1% | 9% | 首选 EMG：Wake/NREM RMS 2.7×、AUC 0.94 |
| A-002 EMG2 | 79 µV | — | 8.9% | 0.62% | **88%** | 工频污染重、Wake/NREM 仅 1.3×、与 A-001 r=−0.35 |

两路 EEG 之间 r=+0.67（体积传导/共参考，正常），但 A-004 的 θ(6–9 Hz)
NREM/Wake 是 0.93×（A-003 是 2.0×），说明它基本没有可用的状态信息。

**换通道的实际影响**（同一条 7004，只把 `EEG_CH` 从 EEG1 改成 EEG2）：

| | A-003 | A-004 |
|---|---|---|
| REST Wake/NREM/REM | 42.7 / 57.3 / 0.0% | 46.6 / 49.7 / 3.7% |
| somnotate | 37.1 / 56.6 / 6.2% | 38.8 / 57.5 / 3.7% |
| sDREAMER | 46.9 / 51.2 / 1.9% | 58.3 / 37.0 / 4.7% |
| 三方法一致 | 82.4% | 70.8% |

两种配置之间逐 epoch 一致率：REST 89.8%、somnotate 96.3%、sDREAMER 85.4%。
换成 A-004 后三方法一致性明显下降、sDREAMER 的 Wake 从 47% 涨到 58%，
所以这条录音应该用 A-003。

**做通道对比时的注意**：换通道就把 `REC_NAME` 一起改（如 `7004eeg2`），
否则两次运行的中间件（`somnotate_run/data/processed/<REC_NAME>.npy`）会互相
覆盖，只剩时间戳不同的 results 目录可以区分。缓存是按通道文件存的，换角色
不会重算。

---

## 3. 运行

### 方式 A：交互（推荐）

```bash
cd "D:/code/脑电分析/eeg-emg"
D:/anaconda/Scripts/jupyter-lab.exe
```

打开 `sleep_staging_pipeline.ipynb`，右上角内核选 **Python (eegemg)**，
Run All。跑完的 notebook 自带输出，方便逐段看日志。

### 方式 B：无头

```bash
cd "D:/code/脑电分析/eeg-emg"
D:/anaconda/envs/eegemg/python.exe build_notebook.py          # 生成 notebook
D:/anaconda/envs/eegemg/Scripts/jupyter-execute.exe --inplace sleep_staging_pipeline.ipynb
```

`--inplace` 会把输出写回 notebook；不想污染生成文件就去掉它（只执行、不保存）。

**两条硬性注意**：

1. **工作目录必须是 `eeg-emg/`**。第 7 段 `from convert_intan_to_edf import
   hampel_despike` 依赖当前目录，从别处执行（或把 notebook 拷到别的目录跑）
   会报 `ModuleNotFoundError: No module named 'convert_intan_to_edf'`。
2. 每次运行都会新建 `results/<REC_NAME>_<时间戳>/`，**失败的运行也会建目录**
   并留下半成品（可能只有 `_REST_V2.0.mat`）。发现目录不完整就是中途断了，
   看日志重跑即可，旧目录可删。

一次完整运行大致耗时（6.9 h 录音、已有缓存、GPU）：整条约 1–2 min；
首次运行还要把 4 通道从 30 kHz 降到 1 kHz，实测合计约 1 min（机械盘会更慢）。
somnotate 的 `01_preprocess_signals.py apply.csv` 每次都会重算特征，不缓存，
但只用 1–2 min。

---

## 4. 无 PKA（最常见）

不需要改第 9 段以外的任何东西，只需要：

1. `REC_DIR` 里**没有** `board-ANALOG-IN-1.dat`（没有 2P 门控就是这种录音）；
2. PKA 路径指向不存在的文件（见第 2 节）。

日志会打印：

```
Section 9 skipped — no iFLiP3 series configured for this recording
PKA_READY is False — overlay figure skipped
PKA_READY is False — QA figure skipped
```

（旧版这里写的是 "Section 8"，2026-10 已改为 "Section 9"。）

产物 = 三种方法的分期结果 + 统计 + 4 张图，见第 6 节；没有 `fig_pka_*`。

---

## 5. 有 PKA

### 5.1 文件长什么样

以 Animal7001 为例：

```
EEG EMG+PKA/Animal7001/
├─ 7001_261019_140239/              ← Intan 会话（RecDir）
│  ├─ amp-A-001.dat … amp-A-004.dat
│  ├─ board-ANALOG-IN-1.dat         ← 2P "正在采集"门控接到 Intan 的 ANALOG-IN-1
│  ├─ time.dat / info.rhs / settings.xml
└─ 20261019/
   ├─ Animal7001-BG2.0.iFLiP3       ← 主 lifetime 记录（10 Hz，MPET 来源）
   └─ BG+EEG/BG2.0.iFLiP3           ← 短背景采集（背景扣除；缺了会用零背景并告警）
```

`REC_DIR` 指 Intan 会话文件夹；三个 PKA 路径分别指上面三个文件。

**一条录音带多路荧光信号**（如 Animal7019：两台 TimeHarp 同时采集 PKA 与
5-HT，各占一路门控）：

```
EEG EMG+PKA/Animal7019/2/
├─ 7019_261030_144444/              ← Intan 会话（RecDir）
│  ├─ board-ANALOG-IN-1.dat         ← PKA 的门控
│  ├─ board-ANALOG-IN-2.dat         ← 5-HT 的门控
├─ PKA/Aniaml7019_…_PKA003.iFLiP3   ← 注意原始文件名把 Animal 拼成了 Aniaml
└─ 5HT/Animal7019_…_5HT003.iFLiP3
```

两个文件与文件夹通常是**会话目录的兄弟节点**；本树已把路径写成绝对
字面量，换录音时逐条修改 `PKA_SERIES` 里的 file / bgfile / gate 即可。

### 5.2 配置第 9.1 段

单路录音（旧写法，仍然有效）：`PKA_SERIES = []`，然后填 `PKA_FILE /
PKA_BGFILE / GATE_FILE / PKA_ALIGN`，脚本会自动合成一条序列。

多路录音：直接写列表，一条采集一项，各自带门控与对齐方式：

```python
PKA_BASE = Path(REC_DIR).parent
PKA_SERIES = [
    dict(label="PKA", color="#B02163", align="gate_window",
         file=PKA_BASE / "PKA" / "Aniaml7019_BG2.3_PKA003.iFLiP3",
         bgfile=None,                                   # 没有背景采集 -> 零背景
         gate=Path(REC_DIR) / "board-ANALOG-IN-1.dat"),
    dict(label="5HT", color="#1B7F5A", align="gate_window",
         file=PKA_BASE / "5HT" / "Animal7019_BG2.3_5HT003.iFLiP3",
         bgfile=None,
         gate=Path(REC_DIR) / "board-ANALOG-IN-2.dat"),
]

PKA_SPC   = (0.4, 12.3)    # ns，MPET 积分窗
PKA_T0    = None           # None = 用 header 的 state.t0.Value
PKA_APR   = 0.03           # 默认后脉冲比；序列里写 apr=... 可单独覆盖
```

`label` 决定输出文件名（`fig_pka_qa_<label>`、`pka_mpet_<label>.csv`），
用 `PKA` / `5HT` 这类短名。

本树 7004 会话的当前写法（绝对路径 + 真实 10 s 暗背景）：

```python
PKA_SERIES = [
    dict(label="PKA", color="#B02163", align="gate_window", apr=0.03,
         file=Path(r"D:\脑电分析\EEG EMG+PKA\Animal7004\PKA\Aniaml7004_BG2.1_PKA001.iFLiP3"),
         bgfile=Path(r"D:\脑电分析\EEG EMG+PKA\Animal7004\PKA\BG2.1_PKA001.iFLiP3"),
         gate=Path(r"D:\脑电分析\EEG EMG+PKA\Animal7004\7004_261030_180632\board-ANALOG-IN-1.dat")),
    dict(label="5HT", color="#1B7F5A", align="gate_window", apr=0.078,
         file=Path(r"D:\脑电分析\EEG EMG+PKA\Animal7004\5HT\Animal7004_BG2.3_5HT001.iFLiP3"),
         bgfile=Path(r"D:\脑电分析\EEG EMG+PKA\Animal7004\5HT\BG2.3_5HT001.iFLiP3"),
         gate=Path(r"D:\脑电分析\EEG EMG+PKA\Animal7004\7004_261030_180632\board-ANALOG-IN-2.dat")),
]
```

- 文件名里的 `Aniaml7004` 是原始拼写，不要“纠正”。
- **后脉冲比逐条设置**：`apr` 缺省时回退到 `PKA_APR`（0.03）。7004 的 PKA
  文件头没有 `state.afterpulseRatio.Value`，用 0.03；5HT 文件头是 0.078，
  因此 `apr=0.078`。两条序列不再强制共用同一个值。
- `bgfile` 的 bins / 分辨率 / 采样率 / 死时间必须与主文件一致，否则直接
  报错；路径配了但文件缺失时会打印带完整路径的警告并退回零背景。

### 5.3 对齐方式怎么选

每一路可以单独设 `align`：

| `align` | 适用情况 | 依赖 |
|---|---|---|
| `"gate_window"` | 门控在 Intan 还在录的时候落下（门控窗口**包住**成像时段） | 门控必须是两电平、有上升和下降沿 |
| `"start_time"` | 门控一直不落（Intan 停了 2P 还在扫）、或手动开停成像 | iFLiP header 的 `startTime` + `START`，且两台机器时钟大致同步 |

`gate_window` 会把 iFLiP 首末样本线性映射到门控窗口，顺带打印时钟漂移
（ppm）；`start_time` 会打印 iFLiP 起点相对录音起点的偏移以及落在录音内的
样本比例。门控检测先丢掉 <0.05 s 的噪声高电平，再把间隔 ≤0.1 s 的高电平段
合并，最后取最长的一段；中段一个采样点的掉点不会把整段平台切成两半
（7006 PKA 的门控就是这样从 9494.71 s 恢复到 18944.23 s 的）。

### 5.4 硬性前提（容易踩坑）

第 9 段逐路检查：某一路的文件或门控缺失时只跳过那一路并打印 `[skip]`，
不影响其它路；全部失败才算 `PKA_READY = False`，三张图都不出。
`align="start_time"` 虽然不靠门控定时，但门控文件仍必须存在。

门控信号必须是"两电平"（探测块均值有明显高低差），否则报
`no two-level gate`；一次完整运行 2×660 MB 的门控扫描约 2 s。

### 5.5 跑完先看这几行

每一路各打印一组（前缀是 `[label]`）：

```
[label] 110,463 samples @ 10 Hz = 11046.2 s, 126 bins @ 0.1 ns, ...
[label] MPET (ns): finite ...%, median ..., p0.5-p99.5 ...
[label] gate a - b s (span, N run(s), thr) vs iFLiP span  -> 差几毫秒
[label] gate_window anchor, clock drift ... ppm
[label] wall-clock cross-check: startTime vs gate rise -> ±几秒
[label] mapped to ... h, ...% inside the recording        # 应接近 100%
Aligned series: PKA, 5HT
```

`MPET` 是荧光寿命，按传感器定标后在 ~1–2 ns 量级（7019 **未扣背景**：
PKA 1.80、5-HT 1.35 ns；7004b 扣除 10 s 暗背景、PKA apr=0.03 / 5HT apr=0.078
后：PKA 1.75、5-HT 1.06 ns）。扣背景和逐条 apr 都会让数值整体移动，跨录音
比较前先确认两边的背景与 apr 设置一致。
若中位数明显偏离、`finite` 比例低、`inside` 比例低，或跨度差到秒级，
说明配置或文件配错，别先看图的结论。

### 5.6 额外产物

- `fig_pka_overlay_<method>.png/.pdf`：**每种分期方法一张**（REST/somnotate/
  sDREAMER，最多 3 张）。每张 6 行：a 该方法的分期条、b EEG 谱图、c EEG 包络、
  d EMG 包络、**e 第一路 MPET（PKA）、f 第二路 MPET（5HT）**，两个 MPET 面板
  各有独立 y 轴。某方法没跑（如只有 2 通道、somnotate 跳过）时对应图自动不出。
- `fig_pka_qa_<label>.png/.pdf`：单路的背景曲线、原始 vs 扣除背景的衰减、
  各睡眠状态的 MPET（箱线图固定按 **REST** 分期，检验的是传感器/背景，
  不是分期方法）
- `pka_mpet_<label>.csv`：逐样本 `time_s / datetime / mpet_ns / state`，
  其中 `state` = REST，另有三列 `state_REST / state_somnotate /
  state_sDREAMER`（方法未运行时整列 0）

---

## 6. 输出

`eeg-emg/results/<REC_NAME><TAG>_<YYYYMMDD_HHMMSS>/`

| 文件 | 内容 |
|------|------|
| `<REC_NAME>_REST_V2.0.mat` | REST 分期（1=Wake 2=NREM 3=REM 4=artifact，4 s/epoch） |
| `<REC_NAME>_automated.hyp` | somnotate 状态区间 |
| `<REC_NAME>_sdreamer_1s.npy` | sDREAMER 1 s 分辨率原始分数（0=Wake 1=NREM 2=REM） |
| `sleep_stats_summary.csv` | 各方法占比 + 两两一致性 |
| `fig_staging_REST/somnotate/sDREAMER.png/.pdf` | 每方法一张：hypnogram + 谱图 + EEG/EMG 包络 |
| `fig_methods_comparison.png/.pdf` | 三种方法对比 + 一致性条带 |
| `fig_pka_overlay_<method>.png/.pdf` | 仅 PKA 录音；每种分期方法一张，e/f 各一路 MPET |
| `fig_pka_qa_<label>.png/.pdf` | 仅 PKA 录音；每路一张 QA |
| `pka_mpet_<label>.csv` | 仅 PKA 录音；逐样本 MPET + 三种分期状态 |

中间件（可删、会被复用）：

- `edf/cache/<REC_NAME>_amp-A-00X_1000.npy` + `.json`：1 kHz µV 缓存，
  **按源文件路径 + 大小做 key**，换数据路径会重新降采样（同样大但换盘也会重算）。
- `edf/rest/<REC_NAME>.edf`：REST/sDREAMER 的 EDF 输入；
  `somnotate_run/data/raw/<REC_NAME>.edf` 是它的副本。
- `somnotate_run/data/processed/<REC_NAME>.npy`：somnotate 特征。

---

## 7. 常见问题对照

| 现象 | 原因 / 处理 |
|---|---|
| `ModuleNotFoundError: convert_intan_to_edf` | notebook 不在 `eeg-emg/` 下执行。`cd` 到仓库根再跑 |
| `REC_DIR is not an Intan one-file-per-channel folder` | 目录里没有 `time.dat`，路径指错层了 |
| `Staging needs at least one EEG ... and one EMG` | 缺 `amp-A-00X.dat`，或文件名不是 Intan 原始命名 |
| `!! Timeline is not contiguous` | `time.dat` 有断点（暂停/续采）；用 `TIME_CLIP` 只取连续段 |
| somnotate 整段没跑 | 需要 `EEG1+EEG2+EMG1` 三通道，只有 2 通道时自动跳过（REST 仍跑） |
| `somnotate step failed` | `somnotate39` 环境/pomegranate 问题；确认 `SOMNOTATE_PY`，注意 `MPLBACKEND=Agg` |
| `sDREAMER SKIPPED` | `sdreamer` 环境或权重缺失，不会中断，只是少一个方法 |
| `no two-level gate` / `no gate run found` | 门控不是两电平、或整段没有高电平平台；确认该 `board-ANALOG-IN-N.dat` 确实是 2P 门控 |
| 有 PKA 文件但没有 PKA 图 | 该路的文件或门控缺失（日志有 `[skip] <label>`），全部失败时 `PKA_READY` 为假，整段跳过 |
| 两路 MPET 混在同一面板但量级差很多 | 不同 TimeHarp 的标定不同（7019 未扣背景：PKA 1.8 ns、5-HT 1.35 ns；7004b 扣背景 + 各自 apr 后 1.75 / 1.06 ns）；看各自时序，别跨传感器比绝对值 |
| 结果目录只有 REST `.mat` | 运行在 somnotate 阶段中断；重跑（缓存在，很快） |
| 换了数据位置后跑很久 | 缓存 key 含源路径，重新降采样属正常 |
| 想强制重算 | `RERUN = ["dat"]`（只重降采样）；`_validate_pipeline.ipynb` 会强制全部重算 |
| 想看某个时间窗的图 | 第 8 段设 `FIG_CLIPS = [(0, 1800)]`（录音秒）后只跑该单元，复用已存结果 |
| epoch 数对不上 | 分期粒度 4 s：epoch 数 ≈ 时长/4（6.92 h → 6224） |

---

## 8. 实例：7004（无 PKA）

```python
REC_DIR  = r"D:\spike-test\eeg\20261025\Animal7004_261025_102528"
REC_NAME = "7004"
START    = datetime(2026, 10, 25, 10, 25, 28)
```

实际结果（`results/7004_20261026_111823/`）：

- 6.92 h，746,871,552 样本 @30 kHz，`time.dat` 连续，区间 10:25:28 → 17:20:23
- 6224 epoch：REST Wake 42.7 / NREM 57.3 / REM 0%；somnotate 37.1 / 56.6 / 6.2%；
  sDREAMER 46.9 / 51.2 / 1.9%
- 两两一致 85.5–92.2%，三方一致 82.4%
- 第 9 段跳过（无 PKA、无门控文件），无 `fig_pka_*`

注意这次 REST 给出 0% REM，而另两种方法都判出了 REM —— 如果 REM 是关键指标，
这条数据需要单独核查，别默认 REST 是对的。
