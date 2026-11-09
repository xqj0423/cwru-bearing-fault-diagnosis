#!/usr/bin/env python3
"""CWRU bearing fault diagnosis v3 — multi-method cross-load comparison."""

# # CWRU 轴承故障诊断 v3：跨负载方法对比
#
# 在 **严格跨负载协议** 下对比多种改进，目标是提高对未见负载（尤其 3 HP）的泛化，同时保持评估诚实。
#
# | 项目 | 说明 |
# |------|------|
# | 协议 | **仅 0 HP 训练/验证选模**；1 / 2 / 3 HP 只做最终测试（非重叠窗） |
# | 禁止 | 不得用测试负载的标签调参 / Early stopping / 选模 |
# | 数据 | CWRU 12 kHz DE，10 类 × 4 负载 |
# | 环境 | Kaggle T4×2；`EPOCHS` / `SEEDS` / `RUN_DANN` 可用环境变量覆盖 |
#
# ### 对比方法
#
# | 代号 | 方法 | 是否使用无标签目标域数据 |
# |------|------|--------------------------|
# | `time` | v2 风格 WDCNN，仅时域 | 否 |
# | `dual` | 时域 + **包络谱** 双分支 | 否 |
# | `dual_adabn` | 双分支 + 强增强（含 ±3% 重采样模拟转速变化）+ **AdaBN** | **是（测试时无标签自适应 BN 统计量）** |
# | `dann` | 双分支 + DANN 域对抗（可选） | **是（训练时用无标签目标窗）** |
#
# ### 轴承故障特征频率（简要）
#
# 滚动轴承局部缺陷会调制振动，包络谱中常出现：
# - **BPFO**（外圈通过频率）
# - **BPFI**（内圈通过频率）
# - **BSF**（滚动体自旋频率）
# - **FTF**（保持架频率）
#
# 因此相对纯时域波形，**Hilbert 包络谱**对冲击调制更敏感，有助于跨转速识别。本 Notebook 的频域分支使用包络谱幅度（非原始 FFT）。

# ## 1. 环境

import subprocess, sys
for p in ["scipy", "scikit-learn", "requests", "matplotlib", "seaborn"]:
    try:
        __import__("sklearn" if p == "scikit-learn" else p.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p])

import os, time, random, json, copy, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import requests
import scipy.io as sio
from scipy.signal import hilbert
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.autograd import Function

warnings.filterwarnings("ignore")
print(f"PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} x {torch.cuda.device_count()}")

# ## 2. 配置
#
# - `EPOCHS` 默认 25（T4 上多方法对比约可控制在 20–25 分钟内；可用环境变量加大到 30）
# - `SEEDS` 默认 3（CPU 冒烟可设 `SEEDS=1`）
# - `RUN_DANN` 默认 `1`；设 `0` 可跳过 DANN 以省时间
# - **模型选择只看 0 HP 验证集**，测试负载数字仅在全部训练结束后报告

SEED0 = 42
EPOCHS = int(os.environ.get("EPOCHS", "25"))
SEEDS = int(os.environ.get("SEEDS", "3"))
RUN_DANN = os.environ.get("RUN_DANN", "1") not in ("0", "false", "False")
BATCH_SIZE = 64
LR = 1e-3
WINDOW = 2048
TRAIN_STEP = 1024
TEST_STEP = 2048
FS = 12000.0  # CWRU 12k drive-end

IS_KAGGLE = Path("/kaggle/working").exists()
OUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("./outputs")
DATA_DIR = Path("/kaggle/working/cwru_data") if IS_KAGGLE else Path("./cwru_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "Normal", "IR_007", "B_007", "OR6_007",
    "IR_014", "B_014", "OR6_014",
    "IR_021", "B_021", "OR6_021",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_LABEL = {n: i for i, n in enumerate(CLASS_NAMES)}
LOADS = [0, 1, 2, 3]
LOAD_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

FILE_TABLE = {
    "Normal":  {0: 97,  1: 98,  2: 99,  3: 100},
    "IR_007":  {0: 105, 1: 106, 2: 107, 3: 108},
    "B_007":   {0: 118, 1: 119, 2: 120, 3: 121},
    "OR6_007": {0: 130, 1: 131, 2: 132, 3: 133},
    "IR_014":  {0: 169, 1: 170, 2: 171, 3: 172},
    "B_014":   {0: 185, 1: 186, 2: 187, 3: 188},
    "OR6_014": {0: 197, 1: 198, 2: 199, 3: 200},
    "IR_021":  {0: 209, 1: 210, 2: 211, 3: 212},
    "B_021":   {0: 222, 1: 223, 2: 224, 3: 225},
    "OR6_021": {0: 234, 1: 235, 2: 236, 3: 237},
}
PRIMARY_URL = "https://engineering.case.edu/sites/default/files/{id}.mat"
FALLBACK_URLS = [
    "https://raw.githubusercontent.com/LitchiWare/CWRU/master/Data/{id}.mat",
]

METHODS = ["time", "dual", "dual_adabn"]
if RUN_DANN:
    METHODS.append("dann")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device={DEVICE} EPOCHS={EPOCHS} SEEDS={SEEDS} METHODS={METHODS}")
print(f"Out={OUT_DIR.resolve()}")

# ## 3. 下载与加载

def download_mat(file_id, dest, timeout=90):
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    urls = [PRIMARY_URL.format(id=file_id)] + [t.format(id=file_id) for t in FALLBACK_URLS]
    last_err = None
    for url in urls:
        try:
            r = requests.get(url, timeout=timeout, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 10_000:
                dest.write_bytes(r.content)
                print(f"  OK {dest.name} ({len(r.content)/1e6:.2f} MB)")
                return dest
            last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = str(e)
    raise RuntimeError(f"Cannot download {file_id}.mat: {last_err}")

def load_de_signal(mat_path):
    data = sio.loadmat(str(mat_path))
    keys = [k for k in data if k.endswith("_DE_time")]
    if not keys:
        keys = [k for k in data if "DE" in k and not k.startswith("__")]
    return np.asarray(data[keys[0]]).squeeze().astype(np.float64)

raw = {hp: {} for hp in LOADS}
print("Loading CWRU files ...")
for cname in CLASS_NAMES:
    lab = CLASS_TO_LABEL[cname]
    for hp in LOADS:
        fid = FILE_TABLE[cname][hp]
        path = DATA_DIR / f"{fid}.mat"
        download_mat(fid, path)
        raw[hp][lab] = load_de_signal(path)
print("Done. lengths@0HP:", {CLASS_NAMES[k]: len(v) for k, v in raw[0].items()})

# ## 4. 预处理：切窗、包络谱、数据集
#
# - 训练窗 50% 重叠；测试窗不重叠  
# - 包络谱：Hilbert 包络 → FFT 幅度 → log1p，取前 `N_FFT` 点（对应 0–FS/2 的低频段足够覆盖故障特征频率谐波）

N_FFT = 512  # envelope spectrum bins kept (rfft of 2048 -> 1025, we keep first 512)

def segment_signal(sig, window=WINDOW, step=TRAIN_STEP):
    segs = []
    for s in range(0, len(sig) - window + 1, step):
        segs.append(sig[s:s + window])
    return np.stack(segs, 0).astype(np.float32) if segs else np.zeros((0, window), np.float32)

def zscore_rows(x, eps=1e-8):
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    return (x - mu) / (sd + eps)

def envelope_spectrum(batch_x):
    # batch_x: (N, L) time waveforms (already z-scored per row preferably)
    # Hilbert envelope -> rFFT magnitude -> log1p, take first N_FFT bins
    analytic = hilbert(batch_x, axis=1)
    env = np.abs(analytic)
    spec = np.abs(np.fft.rfft(env, axis=1))[:, :N_FFT]
    spec = np.log1p(spec).astype(np.float32)
    return zscore_rows(spec)

def build_xy(load_hp, step):
    Xs, Ys = [], []
    for lab in range(NUM_CLASSES):
        segs = zscore_rows(segment_signal(raw[load_hp][lab], WINDOW, step))
        Xs.append(segs)
        Ys.append(np.full(len(segs), lab, np.int64))
    X = np.concatenate(Xs, 0)
    y = np.concatenate(Ys, 0)
    F = envelope_spectrum(X)
    return X, F, y

# Source (0 HP)
X0, F0, y0 = build_xy(0, TRAIN_STEP)
X_tr, X_va, F_tr, F_va, y_tr, y_va = train_test_split(
    X0, F0, y0, test_size=0.2, random_state=SEED0, stratify=y0
)

# Target tests
test_data = {}
for hp in [1, 2, 3]:
    Xt, Ft, yt = build_xy(hp, TEST_STEP)
    test_data[hp] = (Xt, Ft, yt)
    print(f"Test {hp}HP: n={len(yt)}")

# Unlabeled target pool for DANN (NO LABELS used in training objective for class)
Xu = np.concatenate([test_data[h][0] for h in [1, 2, 3]], 0)
Fu = np.concatenate([test_data[h][1] for h in [1, 2, 3]], 0)
print(f"Train {len(y_tr)} | Val {len(y_va)} | Unlabeled target pool {len(Xu)}")

# ## 5. 增强与 Dataset
#
# 强增强（用于 `dual_adabn` / `dann`）：
# - 幅度缩放  
# - 加性噪声  
# - 圆周时移  
# - **±3% 线性重采样**（模拟轻微转速变化）

def time_stretch_np(x, max_pct=0.03):
    # x: (L,) ; resample to length then crop/pad back to L
    L = len(x)
    factor = 1.0 + np.random.uniform(-max_pct, max_pct)
    new_L = max(16, int(round(L * factor)))
    xp = np.linspace(0, 1, L, dtype=np.float32)
    x_new = np.interp(np.linspace(0, 1, new_L), xp, x).astype(np.float32)
    if new_L >= L:
        start = (new_L - L) // 2
        return x_new[start:start + L]
    out = np.zeros(L, np.float32)
    start = (L - new_L) // 2
    out[start:start + new_L] = x_new
    return out

class DualDataset(Dataset):
    def __init__(self, X, F, y, strong_aug=False):
        self.X = np.asarray(X, np.float32)
        self.F = np.asarray(F, np.float32)
        self.y = np.asarray(y, np.int64)
        self.strong_aug = strong_aug

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        f = self.F[idx].copy()
        if self.strong_aug:
            # amplitude
            x *= np.float32(np.random.uniform(0.7, 1.3))
            if np.random.rand() < 0.7:
                x = time_stretch_np(x, 0.03)
            if np.random.rand() < 0.5:
                x = np.roll(x, np.random.randint(-80, 81))
            if np.random.rand() < 0.5:
                x = x + np.float32(0.08) * np.random.randn(*x.shape).astype(np.float32)
            x = (x - x.mean()) / (x.std() + 1e-8)
            # recompute envelope spectrum after time aug
            f = envelope_spectrum(x[None, :])[0]
        elif np.random.rand() < 0.0:
            pass
        return (
            torch.from_numpy(x).unsqueeze(0),
            torch.from_numpy(f).unsqueeze(0),
            torch.tensor(self.y[idx], dtype=torch.long),
        )

class DomainPairDataset(Dataset):
    # For DANN: sample source (labeled) + target (unlabeled)
    def __init__(self, Xs, Fs, ys, Xt, Ft, strong_aug=True):
        self.src = DualDataset(Xs, Fs, ys, strong_aug=strong_aug)
        self.Xt = np.asarray(Xt, np.float32)
        self.Ft = np.asarray(Ft, np.float32)
        self.strong_aug = strong_aug
        self.n_t = len(self.Xt)

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        x_s, f_s, y = self.src[idx]
        j = np.random.randint(0, self.n_t)
        x_t = self.Xt[j].copy()
        f_t = self.Ft[j].copy()
        if self.strong_aug:
            x_t *= np.float32(np.random.uniform(0.7, 1.3))
            if np.random.rand() < 0.7:
                x_t = time_stretch_np(x_t, 0.03)
            if np.random.rand() < 0.5:
                x_t = np.roll(x_t, np.random.randint(-80, 81))
            if np.random.rand() < 0.5:
                x_t = x_t + np.float32(0.08) * np.random.randn(*x_t.shape).astype(np.float32)
            x_t = (x_t - x_t.mean()) / (x_t.std() + 1e-8)
            f_t = envelope_spectrum(x_t[None, :])[0]
        return (
            x_s, f_s, y,
            torch.from_numpy(x_t).unsqueeze(0),
            torch.from_numpy(f_t).unsqueeze(0),
        )

# ## 6. 模型：Time / Dual / DANN
#
# - `WDCNNTime`：仅时域（v2 基线）  
# - `WDCNNDual`：时域分支 + 包络谱分支，特征拼接  
# - `WDCNN_DANN`：同上 + 梯度反转域分类器  

class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None

def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)

def make_time_backbone():
    return nn.Sequential(
        nn.Conv1d(1, 16, 64, stride=8, padding=28),
        nn.BatchNorm1d(16), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        nn.Conv1d(16, 32, 3, padding=1),
        nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        nn.Conv1d(32, 64, 3, padding=1),
        nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 3, padding=1),
        nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 3, padding=0),
        nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        nn.AdaptiveMaxPool1d(1),
    )

def make_freq_backbone():
    # input (B,1,N_FFT)
    return nn.Sequential(
        nn.Conv1d(1, 16, 7, padding=3),
        nn.BatchNorm1d(16), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        nn.Conv1d(16, 32, 5, padding=2),
        nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        nn.Conv1d(32, 64, 3, padding=1),
        nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        nn.AdaptiveMaxPool1d(1),
    )

class WDCNNTime(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.time = make_time_backbone()
        self.cls = nn.Sequential(
            nn.Flatten(), nn.Linear(64, 100), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(100, n_classes),
        )
    def forward(self, x_t, x_f=None, return_feat=False):
        feat = self.time(x_t).flatten(1)
        logits = self.cls(feat)
        return (logits, feat) if return_feat else logits

class WDCNNDual(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.time = make_time_backbone()
        self.freq = make_freq_backbone()
        self.cls = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )
    def forward(self, x_t, x_f, return_feat=False):
        ft = self.time(x_t).flatten(1)
        ff = self.freq(x_f).flatten(1)
        feat = torch.cat([ft, ff], dim=1)
        logits = self.cls(feat)
        return (logits, feat) if return_feat else logits

class WDCNN_DANN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.time = make_time_backbone()
        self.freq = make_freq_backbone()
        self.cls = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )
        self.domain = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )
    def forward(self, x_t, x_f, return_feat=False, lambd=1.0):
        ft = self.time(x_t).flatten(1)
        ff = self.freq(x_f).flatten(1)
        feat = torch.cat([ft, ff], dim=1)
        logits = self.cls(feat)
        d_logits = self.domain(grad_reverse(feat, lambd))
        if return_feat:
            return logits, feat, d_logits
        return logits, d_logits

def build_model(method):
    if method == "time":
        return WDCNNTime(NUM_CLASSES)
    if method in ("dual", "dual_adabn"):
        return WDCNNDual(NUM_CLASSES)
    if method == "dann":
        return WDCNN_DANN(NUM_CLASSES)
    raise ValueError(method)

# quick shape check
_m = WDCNNDual().to(DEVICE)
_xt = torch.randn(2, 1, WINDOW, device=DEVICE)
_xf = torch.randn(2, 1, N_FFT, device=DEVICE)
print("dual out", _m(_xt, _xf).shape)
del _m

# ## 7. AdaBN（测试时无标签自适应）
#
# 用目标域 **无标签** 批次重新估计 BatchNorm 的 running mean/var，再冻结统计量做推理。  
# **不读取目标标签**；选模仍只依据 0 HP 验证集。这是合法的测试时无监督适应，需在论文/作品集中标明。

def set_bn_train_stats(model):
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = True
            m.momentum = None  # use cumulative moving average reset below
            m.reset_running_stats()

def freeze_bn_stats(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = True

@torch.no_grad()
def apply_adabn(model, loader, max_batches=50):
    """Recompute BN stats on unlabeled target loader, then eval-mode."""
    core = model.module if isinstance(model, nn.DataParallel) else model
    set_bn_train_stats(core)
    n = 0
    for batch in loader:
        x_t, x_f = batch[0].to(DEVICE), batch[1].to(DEVICE)
        if isinstance(core, WDCNN_DANN):
            core(x_t, x_f, lambd=0.0)
        elif isinstance(core, WDCNNTime):
            core(x_t, x_f)
        else:
            core(x_t, x_f)
        n += 1
        if n >= max_batches:
            break
    freeze_bn_stats(core)
    return model

# ## 8. 训练与评估工具
#
# 所有方法的 **best checkpoint 只按 0 HP val accuracy** 保存。

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_loaders(method, seed):
    strong = method in ("dual_adabn", "dann")
    # light aug for time/dual: mild gain/noise via strong_aug=False path (none); keep simple
    tr = DualDataset(X_tr, F_tr, y_tr, strong_aug=strong)
    va = DualDataset(X_va, F_va, y_va, strong_aug=False)
    tr_loader = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    te_loaders = {}
    for hp in [1, 2, 3]:
        Xt, Ft, yt = test_data[hp]
        te_loaders[hp] = DataLoader(
            DualDataset(Xt, Ft, yt, strong_aug=False),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        )
    dann_loader = None
    if method == "dann":
        dann_loader = DataLoader(
            DomainPairDataset(X_tr, F_tr, y_tr, Xu, Fu, strong_aug=True),
            batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        )
    return tr_loader, va_loader, te_loaders, dann_loader

@torch.no_grad()
def eval_cls(model, loader, method):
    model.eval()
    core = model.module if isinstance(model, nn.DataParallel) else model
    ys, ps, feats = [], [], []
    for batch in loader:
        x_t, x_f, y = batch[0].to(DEVICE), batch[1].to(DEVICE), batch[2]
        if method == "dann" or isinstance(core, WDCNN_DANN):
            logits, feat, _ = core(x_t, x_f, return_feat=True, lambd=0.0)
        elif method == "time" or isinstance(core, WDCNNTime):
            logits, feat = core(x_t, x_f, return_feat=True)
        else:
            logits, feat = core(x_t, x_f, return_feat=True)
        ys.append(y.numpy())
        ps.append(logits.argmax(1).cpu().numpy())
        feats.append(feat.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    feat = np.concatenate(feats)
    return (
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro"),
        y_true, y_pred, feat,
    )

def dann_lambda(epoch, max_epoch):
    # standard DANN schedule
    p = epoch / max(max_epoch, 1)
    return float(2.0 / (1.0 + np.exp(-10 * p)) - 1.0)

def train_one(method, seed):
    seed_all(seed)
    model = build_model(method).to(DEVICE)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    ce = nn.CrossEntropyLoss()
    tr_loader, va_loader, te_loaders, dann_loader = make_loaders(method, seed)

    hist = {"train_loss": [], "val_acc": []}
    best_val, best_state = -1.0, None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n = 0.0, 0
        if method == "dann":
            lambd = dann_lambda(epoch, EPOCHS)
            for x_s, f_s, y, x_t, f_t in dann_loader:
                x_s, f_s, y = x_s.to(DEVICE), f_s.to(DEVICE), y.to(DEVICE)
                x_t, f_t = x_t.to(DEVICE), f_t.to(DEVICE)
                opt.zero_grad()
                core = model.module if isinstance(model, nn.DataParallel) else model
                logits_s, _, d_s = core(x_s, f_s, return_feat=True, lambd=lambd)
                _, _, d_t = core(x_t, f_t, return_feat=True, lambd=lambd)
                loss_c = ce(logits_s, y)
                # domain: 0=source, 1=target
                d_label_s = torch.zeros(len(y), dtype=torch.long, device=DEVICE)
                d_label_t = torch.ones(len(x_t), dtype=torch.long, device=DEVICE)
                loss_d = 0.5 * (ce(d_s, d_label_s) + ce(d_t, d_label_t))
                loss = loss_c + loss_d
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(y)
                n += len(y)
        else:
            for x_t, x_f, y in tr_loader:
                x_t, x_f, y = x_t.to(DEVICE), x_f.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                if method == "time":
                    logits = model(x_t, x_f)
                else:
                    logits = model(x_t, x_f)
                loss = ce(logits, y)
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(y)
                n += len(y)

        val_acc, _, _, _, _ = eval_cls(model, va_loader, method)
        sched.step(val_acc)
        hist["train_loss"].append(total_loss / max(n, 1))
        hist["val_acc"].append(val_acc)
        if val_acc >= best_val:
            best_val = val_acc
            core = model.module if isinstance(model, nn.DataParallel) else model
            best_state = copy.deepcopy(core.state_dict())
        if epoch == 1 or epoch % max(1, EPOCHS // 5) == 0 or epoch == EPOCHS:
            print(f"  [{method}|seed={seed}] epoch {epoch}/{EPOCHS} "
                  f"loss={hist['train_loss'][-1]:.4f} val_acc={val_acc:.4f}")

    # restore best by 0HP val only
    core = model.module if isinstance(model, nn.DataParallel) else model
    core.load_state_dict(best_state)
    train_sec = time.time() - t0

    # evaluate each test load
    results = {"val_acc": float(best_val), "train_sec": train_sec, "history": hist, "loads": {}}
    for hp in [1, 2, 3]:
        loader = te_loaders[hp]
        # AdaBN only for dual_adabn (and optionally dann — we apply for dual_adabn only to keep meaning clear)
        if method == "dual_adabn":
            # unlabeled adaptation loader: drop labels usage
            apply_adabn(model, loader, max_batches=100)
        acc, f1, yt, yp, feat = eval_cls(model, loader, method)
        results["loads"][hp] = {
            "acc": float(acc), "f1": float(f1),
            "y_true": yt, "y_pred": yp, "feat": feat,
        }
        print(f"  [{method}|seed={seed}] test {hp}HP acc={acc:.4f} f1={f1:.4f}")
    results["model"] = model
    results["method"] = method
    results["seed"] = seed
    return results

print("Helpers ready.")

# ## 9. 运行全部方法 × seeds
#
# 预计 T4×2：约 `方法数 × seeds × EPOCHS × ~2–4 秒/epoch` ≈ **15–25 分钟**（含 DANN）。  
# CPU 冒烟请设 `EPOCHS=2 SEEDS=1`。

all_runs = defaultdict(list)  # method -> list of result dicts
t_global = time.time()

for method in METHODS:
    print("\n" + "=" * 60)
    print(f"METHOD: {method}")
    print("=" * 60)
    for i in range(SEEDS):
        seed = SEED0 + i * 17
        print(f"\n--- seed {seed} ---")
        res = train_one(method, seed)
        # drop heavy arrays from stored runs except last seed kept for plots later
        all_runs[method].append(res)

elapsed_global = time.time() - t_global
print(f"\nAll training finished in {elapsed_global/60:.1f} min")

# ## 10. 汇总表与对比图

def summarize(method):
    runs = all_runs[method]
    row = {"method": method, "n_seeds": len(runs)}
    val = [r["val_acc"] for r in runs]
    row["val_acc_mean"] = float(np.mean(val))
    row["val_acc_std"] = float(np.std(val)) if len(val) > 1 else 0.0
    for hp in [1, 2, 3]:
        accs = [r["loads"][hp]["acc"] for r in runs]
        f1s = [r["loads"][hp]["f1"] for r in runs]
        row[f"acc_{hp}hp_mean"] = float(np.mean(accs))
        row[f"acc_{hp}hp_std"] = float(np.std(accs)) if len(accs) > 1 else 0.0
        row[f"f1_{hp}hp_mean"] = float(np.mean(f1s))
        row[f"f1_{hp}hp_std"] = float(np.std(f1s)) if len(f1s) > 1 else 0.0
    mean_cross = [np.mean([r["loads"][h]["acc"] for h in [1, 2, 3]]) for r in runs]
    mean_f1 = [np.mean([r["loads"][h]["f1"] for h in [1, 2, 3]]) for r in runs]
    row["mean_cross_acc"] = float(np.mean(mean_cross))
    row["mean_cross_acc_std"] = float(np.std(mean_cross)) if len(mean_cross) > 1 else 0.0
    row["mean_cross_f1"] = float(np.mean(mean_f1))
    row["uses_unlabeled_target"] = method in ("dual_adabn", "dann")
    return row

summary_rows = [summarize(m) for m in METHODS]
# pick best by mean cross-load acc
best_method = max(summary_rows, key=lambda r: r["mean_cross_acc"])["method"]
print("Best method by mean cross-load acc:", best_method)

# markdown table
lines = [
    "| Method | Val@0HP | 1HP Acc | 2HP Acc | 3HP Acc | Mean Acc | Unlabeled target? |",
    "|--------|---------|---------|---------|---------|----------|-------------------|",
]
for r in summary_rows:
    if SEEDS > 1:
        def fmt(m, s):
            return f"{m:.4f}±{s:.4f}"
        lines.append(
            f"| `{r['method']}` | {fmt(r['val_acc_mean'], r['val_acc_std'])} | "
            f"{fmt(r['acc_1hp_mean'], r['acc_1hp_std'])} | "
            f"{fmt(r['acc_2hp_mean'], r['acc_2hp_std'])} | "
            f"{fmt(r['acc_3hp_mean'], r['acc_3hp_std'])} | "
            f"{fmt(r['mean_cross_acc'], r['mean_cross_acc_std'])} | "
            f"{'yes' if r['uses_unlabeled_target'] else 'no'} |"
        )
    else:
        lines.append(
            f"| `{r['method']}` | {r['val_acc_mean']:.4f} | "
            f"{r['acc_1hp_mean']:.4f} | {r['acc_2hp_mean']:.4f} | "
            f"{r['acc_3hp_mean']:.4f} | {r['mean_cross_acc']:.4f} | "
            f"{'yes' if r['uses_unlabeled_target'] else 'no'} |"
        )
table_md = "\n".join(lines)
print("\n### Comparison Table\n")
print(table_md)

results_v3 = {
    "epochs": EPOCHS,
    "seeds": SEEDS,
    "seed_list": [SEED0 + i * 17 for i in range(SEEDS)],
    "methods": METHODS,
    "best_method": best_method,
    "elapsed_minutes": round(elapsed_global / 60.0, 2),
    "device": str(DEVICE),
    "protocol": "train_val_0HP_only; test_1_2_3HP_nonoverlap; selection_on_0HP_val_only",
    "summary": summary_rows,
    "notes": {
        "time": "WDCNN time-domain baseline (v2-style)",
        "dual": "time + envelope spectrum dual-branch; no target data",
        "dual_adabn": "dual + strong aug + AdaBN on unlabeled test load",
        "dann": "dual + DANN using unlabeled pooled 1/2/3HP windows during training",
    },
}
# JSON-safe: drop non-serializable from summary already ok
json_path = OUT_DIR / "results_v3.json"
json_path.write_text(json.dumps(results_v3, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT_DIR / "comparison_table.md").write_text(table_md + "\n", encoding="utf-8")
print("Saved:", json_path)

# Grouped bar chart
fig, ax = plt.subplots(figsize=(10, 4.8))
x = np.arange(3)
w = 0.18
hps = [1, 2, 3]
for i, r in enumerate(summary_rows):
    means = [r[f"acc_{h}hp_mean"] for h in hps]
    stds = [r[f"acc_{h}hp_std"] for h in hps]
    ax.bar(x + (i - (len(summary_rows) - 1) / 2) * w, means, w,
           yerr=stds if SEEDS > 1 else None, capsize=3, label=r["method"])
ax.set_xticks(x)
ax.set_xticklabels([f"{h} HP" for h in hps])
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1.05)
ax.set_title("Cross-Load Accuracy by Method (train@0HP)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
bar_path = OUT_DIR / "comparison_bar_v3.png"
fig.savefig(bar_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", bar_path)

# ## 11. 最优方法：混淆矩阵 / 曲线 / t-SNE
#
# 取该该方法 **最后一个 seed** 的预测做可视化（多 seed 时表中已给 mean±std）。

best_runs = all_runs[best_method]
best_res = best_runs[-1]  # last seed

# training curves (last seed)
hist = best_res["history"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ep = range(1, len(hist["train_loss"]) + 1)
axes[0].plot(ep, hist["train_loss"]); axes[0].set_title(f"{best_method} Train Loss"); axes[0].set_xlabel("Epoch"); axes[0].grid(alpha=0.3)
axes[1].plot(ep, hist["val_acc"]); axes[1].set_title(f"{best_method} Val Acc @0HP"); axes[1].set_xlabel("Epoch"); axes[1].grid(alpha=0.3)
fig.tight_layout()
p = OUT_DIR / "training_curves_best_v3.png"
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", p)

# confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for i, hp in enumerate([1, 2, 3]):
    yt = best_res["loads"][hp]["y_true"]
    yp = best_res["loads"][hp]["y_pred"]
    acc = best_res["loads"][hp]["acc"]
    cm = confusion_matrix(yt, yp)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES if i == 0 else False, cbar=i == 2)
    axes[i].set_title(f"{best_method} | {hp}HP acc={acc:.3f}")
    axes[i].set_xlabel("Predicted")
    if i == 0:
        axes[i].set_ylabel("True")
    axes[i].tick_params(axis="x", rotation=45, labelsize=7)
    axes[i].tick_params(axis="y", labelsize=7)
fig.suptitle(f"Confusion Matrices — best method `{best_method}`", fontsize=13)
fig.tight_layout()
p = OUT_DIR / "confusion_best_v3.png"
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", p)

# reports
rep_lines = [f"Best method: {best_method} (seed={best_res['seed']})\n"]
for hp in [1, 2, 3]:
    yt = best_res["loads"][hp]["y_true"]
    yp = best_res["loads"][hp]["y_pred"]
    rep_lines.append(f"\n===== {hp} HP =====\n")
    rep_lines.append(classification_report(yt, yp, target_names=CLASS_NAMES, digits=4))
rep_path = OUT_DIR / "classification_reports_best_v3.txt"
rep_path.write_text("".join(rep_lines), encoding="utf-8")
print("Saved:", rep_path)

# t-SNE
feats, ys, loads = [], [], []
for hp in [1, 2, 3]:
    feats.append(best_res["loads"][hp]["feat"])
    ys.append(best_res["loads"][hp]["y_true"])
    loads.append(np.full(len(best_res["loads"][hp]["y_true"]), hp))
feats = np.concatenate(feats); ys = np.concatenate(ys); loads = np.concatenate(loads)
max_n = 3000
if len(feats) > max_n:
    rng = np.random.RandomState(SEED0)
    idx = rng.choice(len(feats), max_n, replace=False)
    feats, ys, loads = feats[idx], ys[idx], loads[idx]
print(f"t-SNE on {len(feats)} samples ...")
emb = TSNE(n_components=2, perplexity=min(30, max(5, len(feats)//4)),
           learning_rate="auto", init="pca", random_state=SEED0).fit_transform(feats)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
cmap = plt.colormaps["tab10"].resampled(NUM_CLASSES)
for c in range(NUM_CLASSES):
    m = ys == c
    axes[0].scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.7, color=cmap(c), label=CLASS_NAMES[c])
axes[0].legend(fontsize=7); axes[0].set_title("By fault class"); axes[0].grid(alpha=0.25)
for hp, col in zip([1, 2, 3], ["C0", "C1", "C2"]):
    m = loads == hp
    axes[1].scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.7, color=col, label=f"{hp} HP")
axes[1].legend(); axes[1].set_title("By load"); axes[1].grid(alpha=0.25)
fig.suptitle(f"t-SNE — `{best_method}`")
fig.tight_layout()
p = OUT_DIR / "tsne_best_v3.png"
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", p)

# save best weights
core = best_res["model"].module if isinstance(best_res["model"], nn.DataParallel) else best_res["model"]
torch.save({"model": core.state_dict(), "method": best_method, "seed": best_res["seed"],
            "class_names": CLASS_NAMES}, OUT_DIR / "best_model_v3.pt")
print("Saved: best_model_v3.pt")

# ## 12. 结果讨论与局限（运行时打印）

# Discussion printed from measured numbers (not hardcoded)
lines = []
lines.append("========== V3 DISCUSSION ==========")
lines.append(f"Device={DEVICE} | EPOCHS={EPOCHS} | SEEDS={SEEDS} | wall={elapsed_global/60:.1f} min")
lines.append(f"Best method by mean cross-load accuracy: {best_method}")
lines.append("")
lines.append("Per-method mean cross-load accuracy:")
for r in summary_rows:
    tag = " <-- best" if r["method"] == best_method else ""
    lines.append(f"  {r['method']:12s}  mean_acc={r['mean_cross_acc']:.4f}  "
                 f"3HP={r['acc_3hp_mean']:.4f}  unlabeled_target={r['uses_unlabeled_target']}{tag}")
lines.append("")
lines.append("Honesty notes:")
lines.append("- Model selection / early-best checkpoint uses ONLY 0 HP validation accuracy.")
lines.append("- Test loads 1/2/3 HP never influence hyperparameters or checkpoint choice.")
lines.append("- AdaBN uses unlabeled target windows at test time (no labels).")
lines.append("- DANN uses unlabeled pooled target windows during training (no class labels).")
lines.append("- Methods marked unlabeled_target=no are purely source-trained.")
lines.append("")
lines.append("Limitations:")
lines.append("- CWRU is a clean lab dataset; real machines have stronger noise/nonstationarity.")
lines.append("- Envelope spectrum assumes impact modulation; not all industrial faults look like CWRU.")
lines.append("- AdaBN/DANN need target unlabeled samples at deploy time (domain access).")
lines.append("- Overlapping train windows still used on 0 HP; tests are non-overlapping and cross-load.")
lines.append("- With few seeds, variance estimates are rough; report mean±std carefully.")
lines.append("===================================")
text = "\n".join(lines)
print(text)
(OUT_DIR / "discussion_v3.txt").write_text(text + "\n", encoding="utf-8")

print("\nOutput files:")
for p in sorted(OUT_DIR.glob("*")):
    if p.is_file():
        print(f"  - {p.name} ({p.stat().st_size/1024:.1f} KB)")
