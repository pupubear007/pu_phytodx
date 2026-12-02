# pu_phytodx

**繁體中文** | [English](README.md)

用公開資料集做**植物病害影像診斷**的研究專案。名稱：phyto（植物）+ dx（醫學上 diagnosis「診斷」的慣用縮寫）。

核心問題：模型在**實驗室照片**上幾乎都能拿到 98–99%，換到**田間照片**就大幅下降。這個專案用同一套流程，比較各種「凍結的基礎模型」（不重新訓練模型本體，只在它輸出的向量上訓練很小的分類器）在這個落差上的表現，並分析它們**錯在哪裡**。

## 目前做到哪裡（0.1.0）

| 步驟 | 內容 | 狀態 |
|---|---|---|
| 1. 切出葉片 | 用 SAM 3（Segment Anything Model 3，輸入文字「leaf」分割）去背 | 還沒做 |
| 2. 向量 + 分類 | 凍結模型把圖轉成向量，再訓練小分類器；可把多個模型的向量並排（融合） | **這一版** |
| 3. 病斑與嚴重度 | 用 PlantSeg 訓練病斑分割，比較 YOLO26 與 RF-DETR | 還沒做 |
| 4. 檢索佐證 | 回傳最相似的已確診照片 | 還沒做 |

這一版已經用真實資料跑過的部分：下載 PlantDoc 和 PlantVillage、建立索引、色彩直方圖基準、三種分類器、三種評估設定。
**還沒跑過**的部分：各個基礎模型（Mistral、SigLIP 2、DINOv2、DINOv3、BioCLIP 2）的載入程式是照模型頁面寫的，沒有在這裡實際下載執行過；PlantWild 的資料夾結構也還沒確認。

## 第一個結果：只看顏色的基準

`colorhist` 不用任何模型，只數每張圖的顏色分布（512 個數字）。它是所有模型都必須超過的底線。

| 設定 | 分類器 | 準確率 | 宏觀 F1 |
|---|---|---|---|
| PlantVillage 內（80% 訓練、20% 測試，3 次） | 最近鄰 | 84.6% | 0.792 |
| PlantDoc 內（它自己的訓練 / 測試切分） | 最近鄰 | 16.9% | 0.163 |
| PlantVillage 訓練 → PlantDoc 測試（28 個共同類別） | 線性 | 6.8% | 0.057 |

**只看顏色就能在 PlantVillage 拿到 85%**，表示這個資料集的高分有很大一部分來自背景和拍攝條件，不是病徵。換到田間照片就接近亂猜（28 類亂猜約 3.6%）。這就是為什麼 PlantVillage 的準確率不能當作診斷能力的證據。

（宏觀 F1：每個類別各算一個 F1 分數再平均，所以張數少的病害和張數多的一樣重要。）

## 資料集

| 名稱 | 內容 | 授權 |
|---|---|---|
| `plantvillage` | 54,305 張，38 類，實驗室單葉、素色背景 | 見資料集自己的說明，重新散布前要確認 |
| `plantdoc` | 2,578 張，28 類（全部也在 PlantVillage 裡），網路 / 田間照片 | CC BY 4.0 |
| `plantwild` | 田間照片，類別更多 | CC BY-NC-ND 4.0（非商業、禁止改作；僅供研究） |

`src/phytodx/classes.csv` 把兩個資料集的類別名稱對齊成同一個 `class_id`，並標上寄主和**病原類群**（真菌 fungus、卵菌 oomycete、細菌 bacterium、病毒 virus、蟎 mite、健康 healthy）。錯誤分析就是依這一欄分組。

## 模型

| 名稱 | 模型 | 授權 |
|---|---|---|
| `colorhist` | 色彩直方圖（不是模型） | — |
| `mistral` | Mistral Multimodal Embed 1B：圖、文字、影片共用一個向量空間 | Apache-2.0 |
| `siglip2` | SigLIP 2 base：圖文對比式 | Apache-2.0 |
| `dinov2` | DINOv2 large：純視覺、自監督 | Apache-2.0 |
| `dinov3` | DINOv3 large | DINOv3 License（要先在 Hugging Face 同意條款） |
| `bioclip2` | BioCLIP 2：用生物分類資料訓練 | 見模型頁面 |

模型權重下載到專案裡看得到的 `model/` 資料夾，不放進隱藏的 `.cache`。

## 開始使用

```bash
git clone https://github.com/pupubear007/pu_phytodx.git ~/pu_phytodx
cd ~/pu_phytodx
./tools/setup.sh --models        # 不加 --models 就只裝基準測試本身（不含 PyTorch）
source .venv/bin/activate

phytodx download plantdoc plantvillage          # 各約 1.9 GB，放在 data/
phytodx embed plantdoc --model colorhist mistral
phytodx embed plantvillage --model colorhist mistral
phytodx probe plantdoc --models mistral                               # PlantDoc 內
phytodx probe plantvillage --test plantdoc --models mistral           # 實驗室 → 田間
phytodx probe plantvillage --test plantdoc --models mistral --shots 5 # 每類只給 5 張
phytodx probe plantdoc --models mistral dinov2 siglip2                # 三個模型融合
phytodx status
```

每次 `probe` 會在 `results/<名稱>/` 寫出：

- `summary.csv`：每種分類器的準確率、宏觀 F1（平均和標準差）
- `recall_per_class.csv`：每個類別認對的比例，由低到高
- `confusion.csv`、`top_confusions.csv`：哪個類別被認成哪個
- `error_groups.csv`：錯誤裡有多少留在同一寄主、同一病原類群，多少是「有病認成健康」

畫面上印的內容也會存一份到 `log/`。向量有快取，中斷後再跑會接著做。

三種分類器：`linear`（邏輯迴歸，一般說的 linear probe）、`prototype`（最接近哪個類別的平均向量）、`knn`（最相似的 5 張訓練圖投票）。

## 授權

- 本專案：授權還沒決定（目前私人使用，之後會開源）。
- 資料集和模型各有自己的授權，見上面兩個表；本專案不附任何資料或權重。
