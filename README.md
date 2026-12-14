# 以 Siamese Network 進行影像相似度與度量學習

**EEB532 圖形識別 · 期末專題 · Topic 1**

學生：林晏辰 · 學號：s1154853

本專題執行、解析並延伸 PyTorch 官方的
[Siamese Network 範例](https://github.com/pytorch/examples/tree/main/siamese_network)。
這個網路的任務是判斷兩張影像是否屬於同一類別。我先重現原始程式在 MNIST 上的結果，再加入幾組實驗，檢驗模型學到的相似度在三種情況下是否依然有效：換成較難的資料集、改用另一種方式合併兩個分支，以及測試訓練時從未看過的類別。

* 完整報告（GitHub Pages）：https://kevin-s1154853.github.io/s1154853/
* 示範影片：https://youtu.be/OuVKyBJD62A
* 期末簡報：[`slides/Siamese_Network_s1154853_zh.pptx`](slides/Siamese_Network_s1154853_zh.pptx)

## Repository 內容

| 路徑 | 內容 |
|---|---|
| `index.html` | 期末報告 |
| `README.md` | 本說明檔 |
| `main.py` | PyTorch 官方原始範例，未經修改（BSD-3-Clause，見致謝） |
| `experiments.py` | 我延伸撰寫的實驗程式 |
| `requirements.txt` | 需要的 Python 套件 |
| `results/summary.csv` | 每組實驗一列最終指標 |
| `results/<實驗名稱>/` | 各實驗的 `metrics.csv`、`summary.json` 與圖表 |
| `results/baseline_log.txt` | 原始 `main.py` 的執行紀錄 |
| `papers/` | 參考論文 |
| `slides/` | 期末簡報 |

## 模型運作方式

```
影像 1 ──► ResNet-18（共享權重）──► f1（512 維）─┐
                                                ├─► 合併 ─► Linear 256 ─► ReLU ─► Linear 1 ─► sigmoid ─► 相似度分數
影像 2 ──► ResNet-18（同一個網路）──► f2（512 維）─┘
```

* **共享權重。** 兩張影像都會呼叫 `forward_once()`，也就是通過同一個 ResNet-18，因此相似的影像會得到相似的 embedding。
* **Backbone。** 使用隨機初始化的 torchvision ResNet-18。第一層卷積改為接受單通道灰階影像，並移除最後的分類層，輸出 512 維的 embedding。
* **合併兩個分支。** 原始程式將 `[f1, f2]` 串接成 1024 維。`experiments.py` 也可以改用 Koch et al. (2015) 論文中的逐元素距離 `|f1 − f2|`（512 維）。
* **訓練 pair。** 每個 epoch 隨機產生 60,000 組 pair：一半來自同一類別（目標值 1），一半來自不同類別（目標值 0）。
* **損失函數與判斷。** 以二元交叉熵（`nn.BCELoss`）比較 sigmoid 分數與目標值。測試時，分數大於 0.5 就判定為「同一類」。
* **最佳化設定。** Adadelta（lr = 1.0）、StepLR（每個 epoch gamma = 0.7）、batch size 64、14 個 epoch、seed 1。這些都是 `main.py` 的預設值，未做更動。

## 我修改與新增的部分（`experiments.py`）

1. **固定且平衡的測試 pair。** `main.py` 每次評估都會重新隨機產生測試 pair，因此每次執行的準確率都不同。我改為只產生一次 10,000 組測試 pair（5,000 組同類、5,000 組不同類，seed 12345），所有 epoch 與實驗都使用同一批。
2. **`--dataset fashion`**：改用較難的 Fashion-MNIST。
3. **`--holdout 7,8,9`**：訓練時排除這些類別，另外單獨測試，藉此檢驗模型學到的是通用的相似度，還是只記住了訓練類別。
4. **`--head absdiff`**：改用 Koch et al. (2015) 的 `|f1 − f2|` 合併方式。
5. **更多評估**：ROC-AUC、分數分布直方圖、ROC 曲線、embedding 的 t-SNE，以及最有把握卻判錯的案例，全部自動存檔。

模型、損失函數、最佳化器與學習率排程都與 `main.py` 相同。

## 實驗結果

硬體與環境：NVIDIA GeForce RTX 4070 · PyTorch 2.15.0+cu134 · Python 3.14 · Windows。
每組實驗約需 4.5–5 分鐘。

| 實驗 | 訓練類別 | 測試資料 | 準確率 | ROC-AUC | 錯誤數 / 10,000 |
|---|---|---|---|---|---|
| `main.py`（原始） | 全部 10 個數字 | 隨機 pair | 99.55 % | – | 45 |
| `mnist_concat` | 全部 10 個數字 | 固定 pair | 99.56 % | 0.9998 | 44 |
| `fashion_concat` | 全部 10 類衣物 | 固定 pair | 94.83 % | 0.9903 | 517 |
| `fashion_absdiff` | 全部 10 類衣物 | 固定 pair | 94.57 % | 0.9890 | 543 |
| `mnist_concat_holdout789` | 數字 0–6 | 看過的（0–6） | 99.76 % | 1.0000 | 24 |
| | | **沒看過的（7、8、9）** | **73.02 %** | **0.7815** | **2,698** |
| `mnist_absdiff_holdout789` | 數字 0–6 | 看過的（0–6） | 99.72 % | 0.9997 | 28 |
| | | **沒看過的（7、8、9）** | **60.36 %** | **0.6433** | **3,964** |

所有測試集的 pair 都是同類、不同類各半，因此隨機猜測的準確率是 50 %。

### 主要發現

1. **成功重現。** 使用固定測試 pair 後，模型準確率為 99.56 %，與原始程式的 99.55 % 一致。`main.py` 印出的百分比會四捨五入到整數，所以最後一行顯示的是「100 %」。
2. **資料集變難。** 換成 Fashion-MNIST 後，錯誤數從 44 增加到 517。最終測試 loss（0.141）約為訓練 loss（0.075）的兩倍，代表模型對訓練 pair 的擬合程度高於新的 pair。
3. **沒看過的類別。** 訓練時排除數字 7、8、9 後，這三個數字的 pair 準確率降到 73.02 %，而訓練過的數字則有 99.76 %。網路學到的相似度在很大程度上只適用於訓練過的類別。
4. **兩種合併方式。** 在 Fashion-MNIST 上，串接與 `|f1 − f2|` 的結果幾乎相同（94.83 % 與 94.57 %）。但在沒看過的數字上，`|f1 − f2|` 明顯較差（60.36 % 與 73.02 %），與我原本的預期相反。可能的原因在報告中討論。

**限制：** 每種設定只跑一次（seed 1）；holdout 實驗只用 7 個類別訓練；`|f1 − f2|` 合併方式並非完整重現 Koch et al. 的做法（論文使用單層加權、正規化與資料增強）。

## 執行方式

已在 Windows 11 的 PowerShell 與 NVIDIA GPU 環境下測試。沒有 GPU 也能以 CPU 執行，只是比較慢。

```powershell
# 1. 建立並啟動虛擬環境
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. 安裝 PyTorch（CUDA 版；請依自己的系統到 pytorch.org/get-started/locally 選擇指令）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt

# 3. 確認 GPU
python -c "import torch; print(torch.cuda.is_available())"

# 4. 執行原始範例
python main.py --epochs 14 --save-model

# 5. 執行我的實驗（MNIST / Fashion-MNIST 會自動下載到 ../data）
python -u experiments.py --dataset mnist   --head concat
python -u experiments.py --dataset fashion --head concat
python -u experiments.py --dataset fashion --head absdiff
python -u experiments.py --dataset mnist   --head concat  --holdout 7,8,9
python -u experiments.py --dataset mnist   --head absdiff --holdout 7,8,9
```

每組實驗的結果會存到 `results/<實驗名稱>/`，並在 `results/summary.csv` 新增一列。
模型權重檔（`model.pt`，每個約 45 MB）未放入 repository。

其他參數：`--epochs`、`--batch-size`、`--lr`、`--gamma`、`--seed`、`--train-pairs`、`--test-pairs`、`--data`（資料集資料夾）、`--out`（結果資料夾）、`--name`（實驗名稱）。

## 參考文獻

1. G. Koch, R. Zemel, R. Salakhutdinov. *Siamese Neural Networks for One-shot Image Recognition.* ICML Deep Learning Workshop, 2015.
2. F. Schroff, D. Kalenichenko, J. Philbin. *FaceNet: A Unified Embedding for Face Recognition and Clustering.* CVPR 2015. [arXiv:1503.03832](https://arxiv.org/abs/1503.03832)
3. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
4. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE, 1998（MNIST）。
5. H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)

## 致謝與來源

* `main.py` 與模型設計來自
  [pytorch/examples – siamese_network](https://github.com/pytorch/examples/tree/main/siamese_network)，採用 BSD-3-Clause 授權。
* `experiments.py` 沿用該模型定義；實驗設計、評估方式、圖表與分析為本人所做。程式與文件撰寫過程中有使用 AI 工具輔助。
