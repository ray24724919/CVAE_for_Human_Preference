# CVAE / VAE 研究整理

> 研究脈絡：VAE → CVAE → CVAE for Contextual Bandit Regret Minimization → CVAE for Human Preference / LM → CVAE for MNIST Reconstruction

> **本 repo 收錄範圍：** 此 git repo 僅收錄 `01_bandit/` 與 `02_human_preference/` 兩個子專案。`03_mnist/` 是另一個獨立的 CVAE-on-MNIST 練習，未收錄於此 repo（本機保留但不進版控）。下方「三大主題」章節仍保留完整脈絡說明供參考。

## 三大主題

### 01_bandit/ — CVAE for Contextual Bandit (2023/10 - 2023/12)

使用條件式變分自編碼器（CVAE）解決情境決策臂（Contextual Bandit）的遺憾最小化問題。

| 子目錄 | 說明 |
|--------|------|
| `core/` | 核心演算法（共用 cvae_model.py + 參數化 train_cvae/run_benchmark） |
| `results/` | 合併的實驗結果（records/, models/, plots/, archive_pickles/） |
| `scripts/` | 空目錄——舊版 7 支繪圖腳本在先前整理時遺失，未曾合併成單一腳本（見下方命名對照表註記）。`results/plots/` 已保留當時繪圖後的圖檔成果，不影響既有結果的可信度 |
| `archive/` | 舊版演算法與早期實驗（cvae_yuheng.py, cvae_bandit_ver_final.py, variants/） |

### 02_human_preference/ — CVAE for Human Preference / LM (2024/03 - 2024/07)

將 CVAE 應用於人類偏好資料（WebGPT comparison dataset），預測 reward score。

| 子目錄 | 說明 |
|--------|------|
| `core/` | 最終版演算法（v6~v10, nn_for_LM） |
| `data/` | CSV 資料集（question, answer, score） |
| `scripts/` | 資料前處理與基線模型 |
| `results/` | 實驗結果圖表 |
| `archive/` | 舊版演算法（v3~v5）與舊版資料處理 |

### 03_mnist/ — CVAE for MNIST Reconstruction (練習實驗)

將 CVAE 應用於 MNIST 手寫數字重建（使用 torchvision MNIST dataset）。

| 子目錄 | 說明 |
|--------|------|
| `cvae__fix.py` | MNIST CVAE 訓練與重建腳本 |
| `MNIST_data/` | MNIST 資料集 |
| `results/`、`results_seed8/` | 重建圖片與取樣結果 |
| `train_curve/` | 訓練曲線圖 |

## 命名對照表

### 核心演算法

| 原始檔名 | 新檔名 | 來源目錄 |
|----------|--------|----------|
| — | `01_bandit/core/cvae_model.py` | 共用模組（取代舊有 4 份重複 CVAE class） |
| — | `01_bandit/core/train_cvae.py` | 參數化訓練腳本（取代 cvae_regret + cvae_regret_best + 14 ablation） |
| — | `01_bandit/core/run_benchmark.py` | 基準測試（取代 run_comparison.py + baselines.py） |
| `cvae.py` | `01_bandit/archive/cvae_vae_prototype.py` | VAE/ |
| `cvae_bandit_ver_final.py` | `01_bandit/archive/cvae_bandit_ver_final.py` | CVAE_1102/ |
| `cvae_regret1125.py` | `01_bandit/archive/cvae_regret1125.py` | CVAE_with_contextual_bandit/ |
| `reuse.py` | `01_bandit/archive/reuse.py` | CVAE_with_contextual_bandit/ |
| `new_cvae_org.py` | `01_bandit/archive/new_cvae_org.py` | Regret_CVAE_lab/ |
| `cvae_yuheng.py` | `01_bandit/archive/cvae_yuheng.py` | CVAE_with_contextual_bandit/ |
| Cornell-RL/active_CB repo | `01_bandit/archive/active_CB/` | active_CB/ |

### 輔助腳本

| 原始檔名 | 新檔名 | 來源目錄 |
|----------|--------|----------|
| `loss_plot.py` + `plot_diff.py` + `plot4.py` + `read2.py` + `test.py` + `plot_episodes.py` + `plot_regret.py` | *（遺失）* | 原計畫合併 7 檔為 1 個參數化腳本，但這 7 支原始檔案均已找不到，合併從未完成。`results/plots/` 保留了這些腳本當時產出的圖檔 |

### 人類偏好 CVAE（02_human_preference/）

| 原始目錄 | 新位置 |
|----------|--------|
| `CVAE_240426/cvae_v10_bert.py` | `02_human_preference/core/` |
| `CVAE_240426/cvae_for_LM_v9_tsne.py` | `02_human_preference/core/` |
| `CVAE_240426/cvae_for_LM_v8_add_layer.py` | `02_human_preference/core/` |
| `CVAE_240426/cvae_for_LM_v7_class.py` | `02_human_preference/core/` |
| `CVAE_240426/cvae_for_LM_v6_testall.py` | `02_human_preference/core/` |
| `CVAE_human_preference/cvae_for_LM_v3*.py` | `02_human_preference/archive/` |
| `CVAE_human_preference/cvae_for_LM_v4.py` | `02_human_preference/archive/` |
| `CVAE_human_preference/cvae_for_LM_v5*.py` | `02_human_preference/archive/` |

### MNIST CVAE（03_mnist/）

| 原始位置 | 新位置 |
|----------|--------|
| `CVAE_imp/cvae__fix.py` | `03_mnist/cvae__fix.py` |
| `CVAE_imp/MNIST_data/` | `03_mnist/MNIST_data/` |
| `CVAE_imp/results/` | `03_mnist/results/` |
| `CVAE_imp/results_seed8/` | `03_mnist/results_seed8/` |
| `CVAE_imp/train_curve/` | `03_mnist/train_curve/` |
| `NLP/cvae_for_LM.py` | `02_human_preference/archive/cvae_for_LM_v1.py` |
| `NLP/cvae_for_LM_v2.py` | `02_human_preference/archive/` |
| `NLP/cvae_for_LM_v3.py` | `02_human_preference/archive/` |
| `NLP/cvae_for_LM_v3_scale.py` | `02_human_preference/archive/` |
| `NLP/cvae_for_LM_v3_scale_double_mps.py` | `02_human_preference/archive/` |
| `NLP/cvae_for_LM_v7.py` | `02_human_preference/archive/` |
| `NLP/data_transform_and_saving.py` + `data_transform_v4` + `data_transform_v5` | `02_human_preference/scripts/data_pipeline.py`（參數化 3 種模式） |
| `NLP/training.py` | 已刪除（superseded by `data_pipeline.py nlp`） |
| `NLP/bert2bert/` | `02_human_preference/archive/bert2bert/` |
| `NLP/測試用/` | `02_human_preference/archive/test_scratch/` |
| `研究_old/MPC_LM_v2/cvae_for_LM_v9_tsne.py` | `02_human_preference/archive/` |
| `研究_old/MPC_LM_v2/nn_for_LM.py` | `02_human_preference/archive/` |
| `研究_old/MPC_LM_v2/data_transform_and_saving_v4_split_y1_y2.py` | `02_human_preference/scripts/data_pipeline.py sbert` |

## 路徑更新

所有搬遷後的 Python 程式碼已更新內部路徑：
- `./models/` → `../results/models/`（或對應的 ablation 路徑）
- `./record/` → `../results/records/`
- `./csv/` → `../data/`
- `./plot_*/` → `../results/plots/`
- `./models_*/` → `../results/models/`

## 原始目錄狀態

所有原始目錄的內容已完整搬遷至此，原始目錄已全數刪除：
- `VAE/` → 已刪除（`cvae.py` → `01_bandit/archive/cvae_vae_prototype.py`）
- `CVAE_1102/` → 已刪除（所有腳本 + 資料已搬至 `01_bandit/`）
- `CVAE_cpu/` → 已刪除（所有腳本 + 資料已搬至 `01_bandit/`）
- `CVAE_imp/` → 已刪除（所有內容已搬至 `03_mnist/`）
- `CVAE_with_contextual_bandit/` → 已刪除（所有腳本 + 資料已搬至 `01_bandit/`）
- `Regret_CVAE/` → 已刪除（所有腳本 + 資料已搬至 `01_bandit/`）
- `Regret_CVAE_lab/` → 已刪除（所有腳本 + 資料已搬至 `01_bandit/`）
- `NLP/` → 已刪除（所有內容已搬至 `02_human_preference/`，為 v1~v7 早期實驗及大型原始資料）
- `plot/` → 已刪除（3 個 episode 的 regret/loss .pkl 已搬至 `01_bandit/results/records/cpu_episodes/`）
- `研究_old/MPC_LM_v2/` → CVAE 部分已搬至 `02_human_preference/archive/` + `results/models/mpc_lm_v2/`
- `研究_old/圖/` → 已刪除（20 張 CVAE 訓練曲線圖已搬至 `02_human_preference/results/plots/pre_cvae/`）

> **注意：** `研究_old/` 中的 CVAE 相關子目錄已於第一階段整理時刪除。
