# CWRU 轴承故障诊断（1D-CNN / 跨负载评估）

基于 [凯斯西储大学轴承数据中心（CWRU Bearing Data Center）](https://engineering.case.edu/bearingdatacenter) 公开的 12 kHz 驱动端振动数据，使用 WDCNN 风格一维卷积神经网络完成 **10 类** 故障分类，并采用严格的 **跨负载（Cross-Load）** 协议评估泛化能力。

**English summary.** This portfolio project diagnoses CWRU bearing faults with a WDCNN-style 1D-CNN. Models are trained and selected on **0 HP only**, then tested on **1 / 2 / 3 HP** with non-overlapping windows. We contrast a leaky same-recording segment split (v1) against honest cross-load evaluation (v2), then compare time-domain, dual-branch (time + envelope spectrum), AdaBN, and DANN variants (v3)—clearly disclosing which methods use unlabeled target-domain data.

> Kaggle notebook link will be added when the notebook is made public.

---

## 为什么跨负载更严格？

若把**同一段录音**切成重叠窗后再随机划分训练/测试，相邻窗高度相关，准确率容易**虚高**（本仓库 v1：测试准确率 **98.97%**，macro-F1 **0.9889**）。  
跨负载要求训练与测试来自不同负载/转速的录音文件，测试窗**不重叠**，更接近工程中「换工况还能不能认」的问题。

**选模诚实性（v2 / v3）**：checkpoint **只按 0 HP 验证集准确率**保存；1 / 2 / 3 HP 的标签不参与调参或 Early Stopping。

---

## 数据

| 项目 | 内容 |
|------|------|
| 来源 | [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter) |
| 采样 | 12 kHz Drive-End |
| 负载 | 0 / 1 / 2 / 3 HP（约 1797 / 1772 / 1750 / 1730 rpm） |
| 类别 | Normal；内圈 / 滚动体 / 外圈(@6点钟) × 0.007 / 0.014 / 0.021 inch → **10 类** |
| 文件 | Notebook / `src/train.py` 自动从官网下载 `.mat`（共 40 个，含四负载） |

---

## 方法概览

| 版本 | 协议 | 模型要点 |
|------|------|----------|
| **v1** | 同负载（0 HP）重叠窗随机切分 | 时域 WDCNN |
| **v2** | 训练 0 HP → 测试 1/2/3 HP | 时域 WDCNN + 轻量增强 |
| **v3** | 同上（严格跨负载） | 对比 `time` / `dual` / `dual_adabn` / `dann` |

**包络谱（v3 `dual*`）**：对振动做 Hilbert 包络后再 FFT。滚动轴承局部缺陷常在包络谱中显现 **BPFO / BPFI / BSF**（外圈 / 内圈通过频率、滚动体自旋频率）及其谐波，对冲击调制比纯时域更敏感。

**AdaBN（`dual_adabn`）**：测试时用**无标签**目标域批次重估 BatchNorm 统计量（不读标签）。  
**DANN（`dann`）**：训练时用**无标签**目标域窗做域对抗。  

二者均属于「可访问无标签目标域」的设定，作品集中须与纯源域方法分开报告。

---

## 结果

以下数字均来自本仓库 `results/` 中的报告 / JSON（Kaggle GPU 实测）。

### v1 — 同负载随机切分（易泄漏，仅作对照）

| 指标 | 数值 |
|------|------|
| Test Accuracy | **98.97%** |
| Macro-F1 | **0.9889** |
| Epochs | 30 |

![v1 confusion matrix](results/v1_confusion_matrix.png)

![v1 training curves](results/v1_training_curves.png)

### v2 — 跨负载（单方法时域 WDCNN，T4×2，30 epoch）

| 测试负载 | Accuracy | Macro-F1 |
|----------|----------|----------|
| 1 HP | 95.31% | 0.9336 |
| 2 HP | 96.22% | 0.9486 |
| 3 HP | 84.79% | 0.8291 |
| **Mean** | **92.10%** | **0.9037** |

![v2 cross-load accuracy](results/v2_crossload_accuracy_bar.png)

![v2 confusion matrices](results/v2_confusion_matrices.png)

### v3 — 跨负载方法对比（T4×2，25 epoch × 3 seeds，约 3.8 min）

均值 ± 标准差（跨 seed）：

| Method | Val@0HP | 1HP Acc | 2HP Acc | 3HP Acc | Mean Acc | Unlabeled target? |
|--------|---------|---------|---------|---------|----------|-------------------|
| `time` | 1.0000±0.0000 | 0.9309±0.0241 | 0.9318±0.0208 | 0.9042±0.0371 | 0.9223±0.0166 | no |
| `dual` | 1.0000±0.0000 | 0.9518±0.0140 | 0.9478±0.0224 | 0.8916±0.0356 | 0.9304±0.0115 | no |
| **`dual_adabn`** | 0.9974±0.0036 | **0.9713±0.0046** | **0.9691±0.0214** | **0.9463±0.0261** | **0.9622±0.0173** | yes (AdaBN) |
| `dann` | 1.0000±0.0000 | 0.8614±0.1474 | 0.8709±0.1549 | 0.8440±0.1628 | 0.8587±0.1550 | yes (DANN) |

最优方法（按 mean cross-load acc）：**`dual_adabn`**（mean Acc **0.9622**，mean macro-F1 **0.9490**）。

![v3 method comparison](results/v3_comparison_bar.png)

![v3 best-method confusion](results/v3_confusion_best.png)

![v3 best-method t-SNE](results/v3_tsne_best.png)

---

## 局限

- CWRU 为洁净实验室数据，现场噪声与非平稳性更强。  
- 包络谱假设冲击调制；并非所有工业故障形态都类似 CWRU。  
- AdaBN / DANN 部署时需要目标域无标签样本。  
- v1 的高分**不能**与跨负载结果直接对比。  
- 3 个随机种子的方差估计仍较粗，解读 mean±std 时需谨慎。

---

## 如何运行

### Kaggle（推荐 GPU T4×2）

1. 上传 / Import `notebooks/03_cross_load_optimized.ipynb`  
2. 打开 **Internet**，选择 GPU  
3. Run All（默认 `EPOCHS=25`，`SEEDS=3`，`RUN_DANN=1`）

冒烟测试可设环境变量：`EPOCHS=2 SEEDS=1`。

### 本地

```bash
git clone <this-repo>
cd cwru-bearing-fault-diagnosis
pip install -r requirements.txt
EPOCHS=25 SEEDS=3 python src/train.py
```

历史实验：`notebooks/01_segment_split.ipynb`（v1）、`02_cross_load.ipynb`（v2）。

---

## 仓库结构

```
cwru-bearing-fault-diagnosis/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_segment_split.ipynb          # v1
│   ├── 02_cross_load.ipynb             # v2
│   └── 03_cross_load_optimized.ipynb   # v3（主实验）
├── src/
│   └── train.py                        # v3 可本地运行脚本（自动下载数据）
└── results/                            # 图表与 JSON / 报告
```

---

## 引用与许可

- **数据**：Case Western Reserve University Bearing Data Center — https://engineering.case.edu/bearingdatacenter  
- **代码**：MIT License © 2026 xqj0423  
- 本仓库仅供学习与作品集展示。
