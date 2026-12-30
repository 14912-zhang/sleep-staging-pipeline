# 支持 2×EEG + 2×EMG 的小鼠睡眠分期工具调研

> 调研日期：2026-10-07。方法：GitHub 搜索（`gh search repos`，关键词含 sleep scoring/staging、mouse/rodent、AccuSleep、somnotate、Intan 等 + topic 检索）+ 浏览器打开仓库核实。
> 现有对比集（REST / somnotate / AccuSleePy；FASTER2 已移除、UTSN 已弃）之外的新工具。
> 本文不涉及 `docs/gui_plan.md`。

## 我们的格式

| 编号 | 格式 | 说明 |
|------|------|------|
| F1 | Intan one-file-per-channel DAT | `amp-A-001..004.dat`，int16 @30 kHz，0.195 µV/bit（A-001/002=EMG，A-003/004=EEG） |
| F2 | 1 kHz EDF | 通道 `RF_EEG / EEG2 / EMG / EMG2`（现有管线导出） |
| F3 | parquet | 列名 `eeg/emg` @1 kHz（AccuSleePy 输入） |

## 值得试的新工具（按推荐度排序）

### 1. yzhaoinuw/sleep_scoring ⭐ 最值得接入
- **是什么**：桌面 app（Plotly Dash 打包），查看 EEG/EMG（可选去甲肾上腺素通道 + 对齐视频），**内置 sDREAMER 神经网络自动打分** + 键盘手工校正（1=Wake 2=NREM 3=REM 4=MA，正是小鼠分期方案）+ 睡眠统计导出。MIT，持续活跃（420 commits，v0.17.x，2026-10 仍在更新），Windows 有免安装 exe。
- **sDREAMER 出处**：Chen et al., *sDREAMER: Self-distilled Mixture-of-Modality-Experts Transformer for Automatic Sleep Staging*, IEEE ICDH 2023（Nedergaard 组相关工作），作者改版实现随库分发（`models/sdreamer/`）。
- **输入格式**：MATLAB `.mat`，必需字段 `eeg` (1×N single)、`eeg_frequency`、`emg` (1×N)；模型内部重采样到 512 Hz。配套转换器只覆盖 Pinnacle Sirenia / TDT / Viewpoint。
- **通道**：1×EEG + 1×EMG（我们的 2+2 取一对即可）。
- **接入成本**：**低**——从现有 1 kHz 缓存（F3 的 numpy 数组）用 `scipy.io.savemat` 十几行脚本即可产出其 `.mat`；无新环境（模型已在 app 内）。
- **对我们的价值**：第 4 种分期方法（与现有三方法交叉验证）+ 现成的人工校正/质检界面（GUI plan 之外不必自研 annotation 层）。

### 2. Gfernandezv/ePhys_SleepMiogram — 原生 Intan，但格式不同
- **是什么**：小鼠 Wake/NREM/REM 分类管线（EEG+EMG+加速度+DeepLabCut 视频速度），随稿代码，含训练好的分类器 `classify_sleep_states_v7` 与 LOAO 验证。
- **输入格式**：**Intan RHD 单文件**（`load_intan_rhd_format.py`）→ HDF5；不是我们的 one-file-per-channel DAT（F1），需自写 DAT→HDF5 适配。
- **通道**：1×EEG + 1×EMG（+可选视频/加速度）。
- **成本/风险**：中——Python 3.9、分类器在 THEIR 数据上训练，跨实验室泛化未知；对我们价值主要是"Intan 原生参考实现"。

### 3. SRI-analysis-tools/iscore — 轻量啮齿类 EDF 自动打分
- **是什么**：啮齿类睡眠打分程序，"load EDF → autoscore 按钮"（要求各状态最低占比：NREM/Wake ≥20%，REM ≥4%，Wake-artifact ≥2%），另带手动打分 GUI 与评分导入导出（pkl/.mat/.txt）。2021 年建，2026-07 仍有 push；0★、"under construction"。
- **通道**：EDF 里的 EEG/EMG（1+1）；Python 3.8/3.9。
- **成本**：低-中；成熟度低，需试跑验证。

### 4. IVeuromancer/SleepScoring — 可重训的 4 通道 CNN
- **是什么**：轻量 1D CNN（Wake/NREM/REM），**4 通道输入**（TDT 双鼠各 EEG+EMG），支持 EDF 离线推理（MNE）与 TDT 实时闭环光遗传触发；带预训练 `.pth` 和逐通道 scaler。
- **对我们**：预训练模型跨实验室大概率要重训（4 通道语义与我们 2EEG+2EMG 不一定一致，见 `neuralnet_2mice.py`）；架构简单，重训门槛不高。

### 5. hengenlab/Sleep_Wake_Scoring — 强大但深度绑定自家流水线
- **是什么**：Hengen 实验室多变量 ML 打分（4 s bin，自适应引入用户标注，可打数月连续数据）。
- **输入**：自家 `.npy` LFP 目录结构 + DLC 视频运动流；EMG 可选（`"emg": 0`）。改造到 F1/F2 成本高，仅作方法参考。

### 6. x64-bit/sleep-scoring — visbrain Sleep 的现代移植（人工打分兜底）
- **是什么**：原 visbrain Sleep GUI（PyQt）独立移植版，pip 可装（Python ≥3.9，3.12 开发），修复 + 新功能（按 hypnogram 着色的信号背景、打分实时更新 hypnogram 等）。
- **定位**：人源分期方案（N1-N3）的**手动**打分 GUI；小鼠三态需绕过其默认配置。原版 visbrain 已停更，此移植解决了安装问题。

### 7. 其余提及
- **zekebarger/AccuSleep_X**（MATLAB）：AccuSleep 支持自定义 >3 个脑状态的变体（同组，47★ MATLAB 原版）。
- **jellen44/AutomaticSleepScoringTool**（R）：啮齿类自动打分，格式说明在 Word 文档里，R 语言、4★，未深入验证。
- **商业软件**：Pinnacle Sirenia SleepPro、DSI NeuroScore、Viewpoint SleepScore 原生吃 2EEG+2EMG，但闭源收费，与开源管线定位不符。

## 明确排除的搜索结果

| 仓库 | 排除原因 |
|------|----------|
| elyiorgos/sleeppy (68★) | 手腕加速度计 actigraphy，Python 2.7，无 EEG |
| gilestrolab/pyrem (29★) | 2014 年后未再动，Python 2 时代，README 为空 |
| SigmundZaki/mouse-eeg-sleep-staging | 空仓库（只有 README/LICENSE，无代码） |
| preraulab/MTSleepScoring | MATLAB、人源 30 s PSG 分期 GUI |
| comp-imaging-sci/MVG-CNN 等 | 宽场钙成像模态不同 |
| SeqSleepNet / dreem / YASA / Stanford-STAGES 等 | 人源 PSG 深度学习（单通道/标准 PSG 假设） |
| alexander-malafeev/sleep-scoring 等 | 人源 |

## 与三种格式的兼容性速查

| 工具 | F1 DAT | F2 EDF | F3 parquet | 自动分期 | 新增依赖/环境 |
|------|--------|--------|------------|----------|----------------|
| yzhaoinuw/sleep_scoring | 经 10 行 .mat 适配 | 经 EDF→.mat | ✅ 直接 | ✅ sDREAMER | 无（自带模型，exe 免装） |
| ePhys_SleepMiogram | ✗（RHD≠DAT，需适配） | 需适配 | 需适配 | ✅（自家训练） | Python 3.9 |
| SRI iscore | — | ✅ | — | ✅（占比约束） | Python 3.8/3.9 |
| IVeuromancer/SleepScoring | — | ✅（推理） | — | ✅（需重训） | conda env |
| hengenlab | 需大改 | — | — | ✅ | 自家流水线 |
| x64-bit/sleep-scoring | — | ✅ | — | ✗（手动） | pip |
| （现有）somnotate | — | ✅（用满 2EEG+1EMG） | — | ✅ | somnotate39 |
| （现有）REST | — | ✅（1EEG+1EMG） | — | ✅ | 无 |
| （现有）AccuSleePy | — | — | ✅（1EEG+1EMG） | ✅ | 无 |

## 建议下一步

1. **先试 yzhaoinuw/sleep_scoring**：写 `dat→.mat` 小适配脚本（复用 1 kHz 缓存），在 `sample/20260930-test` 上跑 sDREAMER，与现有三方法比一致性——零新环境成本，且自带人工校正界面。✅ **已完成，见下节**
2. 若需要 Intan 原生第 5 种方法再评估 ePhys_SleepMiogram / iscore。
3. 手动校正场景二选一：直接用 yzhaoinuw app（小鼠分期键位原生）或 ScoringHero（界面更精细但人源分期方案）。

## 试跑结果（2026-10-08，sample/20260930-test，2.69 h）

**部署**：仓库浅克隆到 `tools/sleep_scoring`（gitignored）；sDREAMER 权重从 release `v0.17.1` 的 `sleep_scoring_app_v0.17_full.zip`（195 MB）提取到 `models/sdreamer/checkpoints/`；独立 conda 环境 `sdreamer`（py3.11 + CPU torch 2.9.1 + timm + einops，清华镜像装）。headless 直接调用 `app_src.run_inference_sdreamer.infer(mat, ckpt)`，不启动 GUI；CPU 上 2.69 h 记录推理约 6 s。

**关键发现——输入必须限制在采集带宽内**：直接喂宽带 1 kHz 缓存（0.1–500 Hz）模型完全崩坏（~99% Wake、REM=0，与参考一致性仅 8–21%）。sDREAMER 的训练数据来自 Sirenia 采集端（带宽受限），其 MATLAB 转换器不做滤波。在 REM 丰富的 30 min 窗扫描带通组合后选定 **EEG 1–80 Hz + EMG 20–200 Hz**（四阶 butter 零相位，`sdreamer_trial/diagnose_sdreamer.py`）：EMG 上限放到 300 Hz 仍崩，上限 ≤200 Hz 稳定（77–86% 一致性平台期）。

**全程对比（4 s epoch，% / 成对一致性 %）**：

| method | Wake | NREM | REM | vs REST | vs somnotate | vs AccuSleePy |
|--------|------|------|-----|---------|--------------|----------------|
| REST | 38.93 | 58.88 | 2.19 | – | 94.5 | 92.2 |
| somnotate | 39.14 | 57.10 | 3.76 | 94.5 | – | 92.5 |
| AccuSleePy | 42.98 | 54.91 | 2.11 | 92.2 | 92.5 | – |
| **sDREAMER** | 46.86 | 49.46 | 3.67 | 90.1 | 90.5 | 90.8 |

sDREAMER 与三方法的一致性（90–91%）略低于三方法彼此（92–95%），REM 占比 3.7% 落在参考区间（2.1–3.8%）内；Wake 偏多 ~4–8 个百分点，是四方法中最"醒"的。**跨实验室免训练能到这个水平，值得纳入第 4 种方法**。

**产物**（全部新增，未动任何现有代码）：`sdreamer_trial/`（`make_sdreamer_mat.py` 缓存→.mat、`run_sdreamer.py` headless 推理、`diagnose_sdreamer.py` 带通诊断、`compare_trial.py` 四方法对比、`test_sdreamer.mat` 76 MB 可再生、`sdreamer_scores_1s.npy`）。

**注意事项**：带通参数是在本记录上以"与参考方法一致性"为目标经验选出的，换实验室/换记录建议先用 `diagnose_sdreamer.py` 复查；app 的 GUI 本身（含 sDREAMER 自动打分按钮 + 手工校正）未在本轮验证，接入 GUI 时用 Windows exe 或 Dash 端口浏览器驱动皆可。
