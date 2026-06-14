# KernelBench × volta-mini：跨 CTA 分類報告

> 目的：volta-mini 的等價性檢查只模擬**單一 CTA（`blockIdx = 0`）**＋縮小的 shape。
> 因此一個 KernelBench 題目「volta 的判決能不能當官方正確性依據」，取決於
> **「檢查單一 CTA 的輸出 tile，是否足以代表整個 grid」**。
> 本報告把全部 270 題分成兩類，界定出 volta 可信（sound）的子集。

## 判準

- **`PER_TILE`（volta sound）**：每個輸出元素只依賴 bounded local 的輸入，
  不需要把不同 thread block 產生的 partial 結果合併。檢查 `blockIdx=0` 的輸出 tile
  即代表整個 grid。
  - 純 elementwise / scalar / elementwise binary
  - Conv / ConvTranspose / Depthwise（規約僅在 bounded kernel window 內）
  - Max/Average **Pooling（bounded window）**
  - Matmul / GEMM / BMM（每個輸出 tile 獨立，K-reduction 在 tile 內的迴圈完成）
  - 上述的任意組合（fused pipeline 中**沒有任何**跨 tile 規約/normalization/scan）

- **`CROSS_CTA`（volta 不 sound）**：完整輸出需要合併不同 thread block 的 partial 結果。
  只要 pipeline 中**任一階段**符合下列任一條，整題即標 `CROSS_CTA`：
  - **Normalization（全域統計量）**：BatchNorm / LayerNorm / GroupNorm / InstanceNorm / RMSNorm
  - **Softmax / LogSoftmax / LogSumExp**（含所有 attention 的 softmax）
  - **軸規約**：Sum / Mean / Max / Min / Argmax / Argmin / Var / Std / 任何 Norm（L1/L2/Frobenius）/ 所有 loss-to-scalar
  - **Global / Adaptive pooling**（聚合到 1×1）
  - **Scan**：cumsum / cumprod / 前綴依賴
  - **序列時序依賴**：RNN / LSTM / GRU / Mamba

## 總覽

| Level | 題數 | `CROSS_CTA`（不 sound） | `PER_TILE`（sound） |
|---|---|---|---|
| 1（單一 op） | 100 | 28 | **72** |
| 2（fused pipeline） | 100 | 63 | 37 |
| 3（完整模型） | 50 | 41 | 9 |
| 4（預訓練 LLM） | 20 | 20 | 0 |
| **合計** | **270** | **152** | **118** |

**核心發現**：volta 的 sound 範圍隨 level 急速縮小。Level 1 還有約 ⅔ 乾淨可用；
到 level 3/4 幾乎全軍覆沒，因為只要模型含一層 norm / softmax / global-pool / RNN，整題就跨 CTA。
實務 sweet spot 在 **level 1**：sound 子集最大、kernel 結構最單純、volta 的 PTX 覆蓋率也最高。

---

## Level 1（100 題）

`CROSS_CTA`（28 題）：`23 24 33 34 35 36 37 38 39 40 47 48 49 51 52 53 89 90 91 92 93 94 95 96 97 98 99 100`

`PER_TILE`（72 題）：`1–22 25–32 41–46 50 54–88`

| # | 題名 | 分類 | 觸發 / 規約軸 | 理由 |
|---|---|---|---|---|
| 1–18 | 各種 Matmul / Matvec | PER_TILE | K-reduction（intra-tile） | 每個輸出 tile 獨立 |
| 19–22 | ReLU / LeakyReLU / Sigmoid / Tanh | PER_TILE | — | 純 elementwise |
| 23 | Softmax | CROSS_CTA | dim=1 (393216) | 指數歸一化需跨 tile 規約 |
| 24 | LogSoftmax | CROSS_CTA | dim=1 (393216) | 含 softmax 規約 |
| 25–32 | Swish/GELU/SELU/HardSigmoid/Softplus/Softsign/ELU/HardTanh | PER_TILE | — | 純 elementwise |
| 33 | BatchNorm | CROSS_CTA | batch+spatial | 全域統計量 |
| 34 | InstanceNorm | CROSS_CTA | H,W (512²) | per-instance 全域統計量 |
| 35 | GroupNorm | CROSS_CTA | group | 跨 group 統計量 |
| 36 | RMSNorm | CROSS_CTA | dim=1 | 跨特徵 RMS |
| 37 | FrobeniusNorm | CROSS_CTA | all dims | 規約成 scalar |
| 38 | L1Norm | CROSS_CTA | dim=1 (65535) | 跨特徵規約 |
| 39 | L2Norm | CROSS_CTA | dim=1 (65535) | 跨特徵規約 |
| 40 | LayerNorm | CROSS_CTA | (feat,H,W) | 全域統計量 |
| 41–46 | Max/Average Pooling 1D/2D/3D | PER_TILE | bounded window | 規約在 tile 內 |
| 47 | Sum reduction over a dim | CROSS_CTA | dim=1 (4096) | 整軸規約 |
| 48 | Mean reduction over a dim | CROSS_CTA | dim=1 (4096) | 整軸規約 |
| 49 | Max reduction over a dim | CROSS_CTA | dim=1 (4096) | 整軸規約 |
| 50 | conv_standard_2D | PER_TILE | kernel 11×11 | bounded window |
| 51 | Argmax over a dim | CROSS_CTA | dim=1 (4096) | 整軸規約 |
| 52 | Argmin over a dim | CROSS_CTA | dim=1 (4096) | 整軸規約 |
| 53 | Min reduction over a dim | CROSS_CTA | dim=1 (4096) | 整軸規約 |
| 54–87 | 各種 Conv / ConvTranspose / Depthwise / Pointwise | PER_TILE | bounded window | 規約在 receptive field 內 |
| 88 | MinGPTNewGelu | PER_TILE | — | elementwise GELU |
| 89 | cumsum | CROSS_CTA | dim=1 (32768) | 前綴掃描跨 tile |
| 90 | cumprod | CROSS_CTA | dim=1 (32768) | 前綴掃描跨 tile |
| 91 | cumsum_reverse | CROSS_CTA | dim=1 (32768) | 前綴掃描跨 tile |
| 92 | cumsum_exclusive | CROSS_CTA | dim=1 (32768) | 前綴掃描跨 tile |
| 93 | masked_cumsum | CROSS_CTA | dim=1 (32768) | 前綴掃描跨 tile |
| 94 | MSELoss | CROSS_CTA | all dims | mean 規約成 scalar |
| 95 | CrossEntropyLoss | CROSS_CTA | dim=1 (4096) | softmax + 規約 |
| 96 | HuberLoss | CROSS_CTA | all dims | mean 規約成 scalar |
| 97 | ScaledDotProductAttention | CROSS_CTA | dim=3 (1024) | attention softmax |
| 98 | KLDivLoss | CROSS_CTA | all dims | softmax + batchmean |
| 99 | TripletMarginLoss | CROSS_CTA | all dims | mean 規約成 scalar |
| 100 | HingeLoss | CROSS_CTA | all dims | mean 規約成 scalar |

---

## Level 2（100 題，fused pipeline）

`CROSS_CTA`（63 題）：`3 6 8 10 11 13 14 15 17 18 19 21 22 23 24 25 27 28 30 32 33 34 36 37 38 39 41 42 43 44 45 49 51 52 55 56 58 60 61 62 64 65 66 67 72 73 75 77 78 79 80 83 84 85 88 89 91 92 94 96 97 98 99`

`PER_TILE`（37 題）：`1 2 4 5 7 9 12 16 20 26 29 31 35 40 46 47 48 50 53 54 57 59 63 68 69 70 71 74 76 81 82 86 87 90 93 95 100`

判別重點：只要 pipeline 含 BatchNorm / LayerNorm / GroupNorm / InstanceNorm /
Softmax / LogSumExp / GlobalAvgPool / 軸規約（Sum/Mean/Max/Min over dim）任一階段即 `CROSS_CTA`。
其餘 = conv/matmul/pool(bounded) + 純 elementwise 的組合 = `PER_TILE`。

| # | 題名 | 分類 | 觸發階段 |
|---|---|---|---|
| 1 | Conv2D_ReLU_BiasAdd | PER_TILE | — |
| 2 | ConvTranspose2d_BiasAdd_Clamp_Scaling_Clamp_Divide | PER_TILE | — |
| 3 | ConvTranspose3d_Sum_LayerNorm_AvgPool_GELU | CROSS_CTA | LayerNorm |
| 4 | Conv2d_Mish_Mish | PER_TILE | — |
| 5 | ConvTranspose2d_Subtract_Tanh | PER_TILE | — |
| 6 | Conv3d_Softmax_MaxPool_MaxPool | CROSS_CTA | Softmax(dim=1) |
| 7 | Conv3d_ReLU_LeakyReLU_GELU_Sigmoid_BiasAdd | PER_TILE | — |
| 8 | Conv3d_Divide_Max_GlobalAvgPool_BiasAdd_Sum | CROSS_CTA | GlobalAvgPool + Sum |
| 9 | Matmul_Subtract_Multiply_ReLU | PER_TILE | — |
| 10 | ConvTranspose2d_MaxPool_Hardtanh_Mean_Tanh | CROSS_CTA | Mean(spatial) |
| 11 | ConvTranspose2d_BatchNorm_Tanh_MaxPool_GroupNorm | CROSS_CTA | BatchNorm + GroupNorm |
| 12 | Gemm_Multiply_LeakyReLU | PER_TILE | — |
| 13 | ConvTranspose3d_Mean_Add_Softmax_Tanh_Scaling | CROSS_CTA | Mean + Softmax |
| 14 | Gemm_Divide_Sum_Scaling | CROSS_CTA | Sum(dim=1) |
| 15 | ConvTranspose3d_BatchNorm_Subtract | CROSS_CTA | BatchNorm |
| 16 | ConvTranspose2d_Mish_Add_Hardtanh_Scaling | PER_TILE | — |
| 17 | Conv2d_InstanceNorm_Divide | CROSS_CTA | InstanceNorm |
| 18 | Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp | CROSS_CTA | Sum + LogSumExp |
| 19 | ConvTranspose2d_GELU_GroupNorm | CROSS_CTA | GroupNorm |
| 20 | ConvTranspose3d_Sum_ResidualAdd_Multiply_ResidualAdd | PER_TILE | —（Sum 為 elementwise add） |
| 21 | Conv2d_Add_Scale_Sigmoid_GroupNorm | CROSS_CTA | GroupNorm |
| 22 | Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish | CROSS_CTA | LogSumExp |
| 23 | Conv3d_GroupNorm_Mean | CROSS_CTA | GroupNorm + Mean |
| 24 | Conv3d_Min_Softmax | CROSS_CTA | Softmax(dim=1) |
| 25 | Conv2d_Min_Tanh_Tanh | CROSS_CTA | **Min(dim=1)** ⚠修正 |
| 26 | ConvTranspose3d_Add_HardSwish | PER_TILE | — |
| 27 | Conv3d_HardSwish_GroupNorm_Mean | CROSS_CTA | GroupNorm + Mean |
| 28 | BMM_InstanceNorm_Sum_ResidualAdd_Multiply | CROSS_CTA | InstanceNorm |
| 29 | Matmul_Mish_Mish | PER_TILE | — |
| 30 | Gemm_GroupNorm_Hardtanh | CROSS_CTA | GroupNorm |
| 31 | Conv2d_Min_Add_Multiply | PER_TILE | —（Min 為 elementwise，與常數） |
| 32 | Conv2d_Scaling_Min | CROSS_CTA | **Min(dim=1)** ⚠修正 |
| 33 | Gemm_Scale_BatchNorm | CROSS_CTA | BatchNorm |
| 34 | ConvTranspose3d_LayerNorm_GELU_Scaling | CROSS_CTA | LayerNorm |
| 35 | Conv2d_Subtract_HardSwish_MaxPool_Mish | PER_TILE | — |
| 36 | ConvTranspose2d_Min_Sum_GELU_Add | CROSS_CTA | Sum(dim=2) |
| 37 | Matmul_Swish_Sum_GroupNorm | CROSS_CTA | GroupNorm |
| 38 | ConvTranspose3d_AvgPool_Clamp_Softmax_Multiply | CROSS_CTA | Softmax |
| 39 | Gemm_Scale_BatchNorm | CROSS_CTA | BatchNorm |
| 40 | Matmul_Scaling_ResidualAdd | PER_TILE | — |
| 41 | Gemm_BatchNorm_GELU_ReLU | CROSS_CTA | BatchNorm |
| 42 | ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply | CROSS_CTA | GlobalAvgPool + LogSumExp + Sum |
| 43 | Conv3d_Max_LogSumExp_ReLU | CROSS_CTA | LogSumExp |
| 44 | ConvTranspose2d_Multiply_GlobalAvgPool_GlobalAvgPool_Mean | CROSS_CTA | GlobalAvgPool + Mean |
| 45 | Gemm_Sigmoid_LogSumExp | CROSS_CTA | LogSumExp |
| 46 | Conv2d_Subtract_Tanh_Subtract_AvgPool | PER_TILE | — |
| 47 | Conv3d_Mish_Tanh | PER_TILE | — |
| 48 | Conv3d_Scaling_Tanh_Multiply_Sigmoid | PER_TILE | — |
| 49 | ConvTranspose3d_Softmax_Sigmoid | CROSS_CTA | Softmax(dim=1) |
| 50 | ConvTranspose3d_Scaling_AvgPool_BiasAdd_Scaling | PER_TILE | — |
| 51 | Gemm_Subtract_GlobalAvgPool_LogSumExp_GELU_ResidualAdd | CROSS_CTA | GlobalAvgPool + LogSumExp |
| 52 | Conv2d_Activation_BatchNorm | CROSS_CTA | BatchNorm |
| 53 | Gemm_Scaling_Hardtanh_GELU | PER_TILE | — |
| 54 | Conv2d_Multiply_LeakyReLU_GELU | PER_TILE | — |
| 55 | Matmul_MaxPool_Sum_Scale | CROSS_CTA | **Sum(dim=1)** ⚠修正 |
| 56 | Matmul_Sigmoid_Sum | CROSS_CTA | Sum(dim=1) |
| 57 | Conv2d_ReLU_HardSwish | PER_TILE | — |
| 58 | ConvTranspose3d_LogSumExp_HardSwish_Subtract_Clamp | CROSS_CTA | LogSumExp |
| 59 | Matmul_Swish_Scaling | PER_TILE | — |
| 60 | ConvTranspose3d_Swish_GroupNorm_HardSwish | CROSS_CTA | GroupNorm |
| 61 | ConvTranspose3d_ReLU_GroupNorm | CROSS_CTA | GroupNorm |
| 62 | Matmul_GroupNorm_LeakyReLU_Sum | CROSS_CTA | GroupNorm |
| 63 | Gemm_ReLU_Divide | PER_TILE | — |
| 64 | Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU | CROSS_CTA | LogSumExp |
| 65 | Conv2d_AvgPool_Sigmoid_Sum | CROSS_CTA | Sum(dims=[1,2,3]) |
| 66 | Matmul_Dropout_Softmax | CROSS_CTA | Softmax(dim=1) |
| 67 | Conv2d_GELU_GlobalAvgPool | CROSS_CTA | **GlobalAvgPool** ⚠修正 |
| 68 | Matmul_Min_Subtract | PER_TILE | —（Min 為 elementwise，與常數） |
| 69 | Conv2d_HardSwish_ReLU | PER_TILE | — |
| 70 | Gemm_Sigmoid_Scaling_ResidualAdd | PER_TILE | — |
| 71 | Conv2d_Divide_LeakyReLU | PER_TILE | — |
| 72 | ConvTranspose3d_BatchNorm_AvgPool_AvgPool | CROSS_CTA | BatchNorm |
| 73 | Conv2d_BatchNorm_Scaling | CROSS_CTA | BatchNorm |
| 74 | ConvTranspose3d_LeakyReLU_Multiply_LeakyReLU_Max | PER_TILE | —（Max 為 elementwise） |
| 75 | Gemm_GroupNorm_Min_BiasAdd | CROSS_CTA | GroupNorm |
| 76 | Gemm_Add_ReLU | PER_TILE | — |
| 77 | ConvTranspose3d_Scale_BatchNorm_GlobalAvgPool | CROSS_CTA | BatchNorm + GlobalAvgPool |
| 78 | ConvTranspose3d_Max_Max_Sum | CROSS_CTA | Sum(dim=1) |
| 79 | Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max | CROSS_CTA | InstanceNorm |
| 80 | Gemm_Max_Subtract_GELU | CROSS_CTA | Mean(dim=1) |
| 81 | Gemm_Swish_Divide_Clamp_Tanh_Clamp | PER_TILE | — |
| 82 | Conv2d_Tanh_Scaling_BiasAdd_Max | PER_TILE | —（MaxPool，bounded） |
| 83 | Conv3d_GroupNorm_Min_Clamp_Dropout | CROSS_CTA | GroupNorm |
| 84 | Gemm_BatchNorm_Scaling_Softmax | CROSS_CTA | BatchNorm + Softmax |
| 85 | Conv2d_GroupNorm_Scale_MaxPool_Clamp | CROSS_CTA | GroupNorm |
| 86 | Matmul_Divide_GELU | PER_TILE | — |
| 87 | Conv2d_Subtract_Subtract_Mish | PER_TILE | — |
| 88 | Gemm_GroupNorm_Swish_Multiply_Swish | CROSS_CTA | GroupNorm |
| 89 | ConvTranspose3d_MaxPool_Softmax_Subtract_Swish_Max | CROSS_CTA | Softmax(dim=1) |
| 90 | Conv3d_LeakyReLU_Sum_Clamp_GELU | PER_TILE | —（Sum 為 elementwise add） |
| 91 | ConvTranspose2d_Softmax_BiasAdd_Scaling_Sigmoid | CROSS_CTA | Softmax(dim=1) |
| 92 | Conv2d_GroupNorm_Tanh_HardSwish_ResidualAdd_LogSumExp | CROSS_CTA | GroupNorm + LogSumExp |
| 93 | ConvTranspose2d_Add_Min_GELU_Multiply | PER_TILE | — |
| 94 | Gemm_BiasAdd_Hardtanh_Mish_GroupNorm | CROSS_CTA | GroupNorm |
| 95 | Matmul_Add_Swish_Tanh_GELU_Hardtanh | PER_TILE | — |
| 96 | ConvTranspose3d_Multiply_Max_GlobalAvgPool_Clamp | CROSS_CTA | **GlobalAvgPool** ⚠修正 |
| 97 | Matmul_BatchNorm_BiasAdd_Divide_Swish | CROSS_CTA | BatchNorm |
| 98 | Matmul_AvgPool_GELU_Scale_Max | CROSS_CTA | **Max(dim=1)** ⚠修正 |
| 99 | Matmul_GELU_Softmax | CROSS_CTA | Softmax(dim=1) |
| 100 | ConvTranspose3d_Clamp_Min_Divide | PER_TILE | —（Min 為 elementwise，與常數） |

> ⚠ 標記為「修正」的 6 題（25, 32, 55, 67, 96, 98）原先被 sub-agent 誤判為 PER_TILE，
> 經實際讀檔修正為 CROSS_CTA：25/32 為 `torch.min(dim=1)` channel 規約、55 為 `torch.sum(dim=1)`、
> 98 為 `torch.max(dim=1)`、67/96 為 `adaptive_avg_pool2d`/global avg pool。

---

## Level 3（50 題，完整模型）

`CROSS_CTA`（41 題）：`6 7 8 9 10 13 14 15 16 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49`

`PER_TILE`（9 題）：`1 2 3 4 5 11 12 17 50`

| 觸發類別 | 題目 |
|---|---|
| **純 MLP / Conv（無 norm/pool/softmax）→ PER_TILE** | 1 MLP, 2 ShallowWideMLP, 3 DeepNarrowMLP, 4 LeNet5, 5 AlexNet, 11 VGG16, 12 VGG19, 17 SqueezeNetFireModule, 50 ReLUSelfAttention（以 ReLU 取代 softmax，純 matmul+elementwise） |
| **BatchNorm** | 8 ResNetBasicBlock, 9 ResNet18, 10 ResNet101, 13/14/15/16 DenseNet*, 19 MobileNetV1, 20 MobileNetV2, 21 EfficientNetMBConv, 22/23/24 EfficientNet*, 25/26 ShuffleNet*, 27 RegNet, 45 UNetSoftmax, 46/47 NetVlad* |
| **Adaptive/Global AvgPool** | 6/7 GoogleNet*, 18 SqueezeNet（末層 adaptive pool） |
| **LayerNorm / Softmax（attention）** | 28 VisionTransformer, 29 SwinMLP, 30 SwinTransformerV2, 31 VisionAttention, 32 ConvVisionTransformer, 43 MinGPTCausalAttention, 44 MiniGPTBlock |
| **RNN 時序依賴** | 33/34 VanillaRNN*, 35/36/37/38 LSTM*, 39/40/41/42 GRU* |
| **狀態空間掃描** | 48 Mamba2ReturnY, 49 Mamba2ReturnFinalState |

> ⚠ 修正：4 LeNet5 / 5 AlexNet / 11 VGG16 / 12 VGG19 經 grep 確認**無**任何
> BatchNorm/LayerNorm/GroupNorm/adaptive-pool/softmax，僅 conv+maxpool(bounded)+linear，
> 應為 PER_TILE（原 sub-agent 以「經驗上」hedge 標 CROSS）。
> 50 ReLUSelfAttention 為 `q@kᵀ → scale → mask → ReLU → @v`，無 softmax/規約，亦為 PER_TILE。

---

## Level 4（20 題，預訓練 LLM）

`CROSS_CTA`：**全部 20 題**。`PER_TILE`：無。

所有題目皆為 GPT-Neo / OPT / GPT-2 / BART / BigBird / ELECTRA / Reformer 等
Transformer，內含 **attention softmax + LayerNorm**，無一例外。

---

## 可直接使用的 allowlist（PER_TILE，volta sound）

整合 verify gate 時，**只有**在下列題號，volta 的 `NOT-EQUIV` / data-race 判決才有資格
進入「官方」pass/fail；其餘題目 volta 一律只當 advisory（agent 自我檢驗），
verdict 寫進 `stats.json` 但不裁決，並標 `unsound_for_grid: true`。

```python
# KernelBench 題號 → volta 單 CTA 檢查是否 sound（PER_TILE）
PER_TILE = {
    1: [*range(1, 23), *range(25, 33), *range(41, 47), 50, *range(54, 89)],
    2: [1, 2, 4, 5, 7, 9, 12, 16, 20, 26, 29, 31, 35, 40, 46, 47, 48, 50,
        53, 54, 57, 59, 63, 68, 69, 70, 71, 74, 76, 81, 82, 86, 87, 90, 93, 95, 100],
    3: [1, 2, 3, 4, 5, 11, 12, 17, 50],
    4: [],
}
```

> 注意：`PER_TILE` 只保證「單 CTA 檢查對整個 grid sound」這個**必要條件**。
> volta 仍可能因 PTX 指令未支援、或 reference 走 cuBLAS（抓不到 Triton kernel）而回
> `INCONCLUSIVE`——那是**覆蓋率**問題，與本報告的 soundness 軸正交。

---

## 方法論與殘留不確定性

- **產出方式**：三個 Explore sub-agent 分別逐題讀 level 1 / 2 / 3+4 的 reference，
  依上方判準分類。本報告作者再針對「題名含 Sum/Max/Min/Mean/Pool 卻被標 PER_TILE」
  與 level 3 的 hedge 題逐一 grep/讀檔複核，修正了 11 題（level2 六題、level3 五題）。
- **Level 1**：sub-agent 表格前後一致，已採用；CROSS/PER_TILE = 28/72。
- **Level 2**：已對全部 37 個 PER_TILE 題 grep `torch.{sum,mean,max,min,…}(dim=)` /
  `adaptive_avg` / `global_avg` / `softmax`，攔下 6 個漏網的軸規約。
- **Level 3/4**：BatchNorm/Transformer/RNN 類判定穩固；殘留風險集中在少數
  「pure-conv 變體」是否暗藏 adaptive pool——已查 4/5/11/12，其餘按層級結論不影響大局。
- **整體信心**：總計 152 CROSS_CTA / 118 PER_TILE。分界家族（norm / softmax / 軸規約 /
  scan / RNN）明確；個別題的不確定性不改變「level 越高越不 sound、sweet spot 在 level 1」的結論。
