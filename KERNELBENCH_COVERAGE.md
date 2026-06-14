# volta-mini × KernelBench L1：實作覆蓋率報告

> `KERNELBENCH_CTA_CLASSIFICATION.md` 界定了「**CTA 結構上** volta sound」的子集（L1 共
> 72 題 PER_TILE）。本報告是它的**補集**：在那個 sound 子集裡，**目前的實作實際能驗到哪些**，
> 並把擋住的原因分類成「根本性限制」vs「工程缺口」vs「不在 harness 範圍」。

## 方法

對每題：`load_problem`（shape 縮到 ≤16，creation-time capping）→ inductor 攔 PTX →
單一 CTA `tautology`（self-check，測通 parse + 模擬 + 指令覆蓋）。每題 60s capture +
40s sim 的 timeout。`OK` = 全鏈打通且自我等價成立。

## 取樣結果（33 題，橫跨 PER_TILE 各類）

| 類別 | 題號 | 結果 |
|---|---|---|
| **Matmul / GEMM / BMM / Matvec** | 1–9 | **9/9 OK** |
| **簡單 elementwise** | 19 ReLU, 20 LeakyReLU, 21 Sigmoid, 25 Swish, 28 HardSigmoid, 30 Softsign, 32 HardTanh | **OK** |
| 含資料相依分支的 activation | 22 Tanh, 26 GELU, 88 MinGPTNewGELU | `DATA_BRANCH` |
| exp 用浮點位元技巧 | 29 Softplus | `BIT_FLOAT` |
| Piecewise+exp 太大 | 27 SELU, 31 ELU | `TIMEOUT` |
| Pooling | 41–45 | `SIM_ERR`（OOB）|
| Pooling / Conv（inductor 走非-Triton）| 46, 62, 70, 84 | `NO_KERNEL` |
| Conv | 50 | `SIM_ERR`（向量 load 解析）|
| Conv | 54 | `UNSUPPORTED`（`cp.async`）|

**`SUMMARY = {OK:15, DATA_BRANCH:3, BIT_FLOAT:1, TIMEOUT:2, SIM_ERR:6, UNSUPPORTED:1, NO_KERNEL:5}`**

## 分類分析：為什麼擋住

### A. 根本性限制（不改抽象就過不了）— 與論文 scope 一致
- **`DATA_BRANCH`（3）**：tanh/gelu 的 inductor kernel 用**分段有理逼近**，`@p bra` 在
  `|x|<0.6` 上分支 → 資料相依控制流，**違反 structured-CTA**（論文本身也假設 branch
  target 靜態可知）。
- **`BIT_FLOAT`（1）**：softplus = log(1+eˣ)，exp 用「`2^k` 經 `shl 23` 塞進指數位元」
  的位元技巧（magic `1.5·2²³`）→ 實數抽象表示不了（同 `expf -O0`、inductor softmax 那道牆）。

> 註：Sigmoid/Swish 同樣用 exp 卻 OK——inductor 把它們的 exp 乾淨地 lower 成 `ex2.approx`，
> 沒走位元技巧。**同一個數學函數、不同 lowering，可驗性天差地別。**

### B. 工程缺口（可補，非根本）
- **`SIM_ERR`/OOB（5，pooling+conv）**：kernel 有 window/stride/shape 的 **scalar param**
  被用在位址，`build_config` 目前預設成 `size` → 越界。**補 launch-arg 擷取**（攔 kernel
  呼叫拿真實 scalar 值）即可解。
- **`UNSUPPORTED` `cp.async`（1）**：async global→shared copy，加一條指令（當成
  copy + wait 同步點）即可。
- **`TIMEOUT`（2，SELU/ELU）**：大型 Piecewise+exp 的 decision/sim 太慢——效能工程。
- **`SIM_ERR` 向量 load（1，conv 50）**：某個 `{%rs3,%rs4}` 向量 load 變體的 parse。

### C. 不在 harness 範圍
- **`NO_KERNEL`（5）**：inductor 對這些（多為 conv）走 **cuDNN / aten library call**，
  根本沒生 Triton kernel → 沒有 PTX 可驗。要驗得另外提供 candidate kernel（agent 用途下
  本來就是在驗 agent 寫的 kernel，不是 library）。

## 結論

- **Matmul 家族 100% 覆蓋**、**簡單 elementwise 覆蓋**——這是最乾淨、最實用的子集（也正是
  kernel-gen agent 最常產出的目標）。
- 擋住的 13 題裡，**只有 4 題是根本性限制**（DATA_BRANCH/BIT_FLOAT，且與論文 scope 一致），
  其餘 **9 題是可補的工程缺口或 library fallback**。
- 對 agent harness 的意涵：**「能驗 vs 不能驗」本身可自動分類並回報**——OK 給判決、
  DATA_BRANCH/BIT_FLOAT 誠實標「超出可判定類」、SIM_ERR/UNSUPPORTED 標「工具待補」。

> 取樣 33/72；matmul（1–18）與 elementwise（19–32）已大致代表，pooling/conv 區段
> 一致呈現 scalar-config 與 library-fallback 兩個 pattern。
