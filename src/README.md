# src

`train.py` 是 v3 主实验的可执行脚本（与 `notebooks/03_cross_load_optimized.ipynb` 等价逻辑）。

```bash
EPOCHS=25 SEEDS=3 python train.py
EPOCHS=2 SEEDS=1 RUN_DANN=0 python train.py   # 更快冒烟
```

数据会下载到 `./cwru_data/`（或 Kaggle 上的 `/kaggle/working/cwru_data/`），产物写入 `./outputs/`。
