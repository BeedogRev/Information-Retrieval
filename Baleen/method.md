# Baleen（FLIPR + 两阶段事实压缩的多跳检索）总流程

- 源码：https://github.com/stanford-futuredata/ColBERT/tree/main/baleen
- 论文：[Baleen: Robust Multi-Hop Reasoning at Scale via Condensed Retrieval (NeurIPS 2021)](https://arxiv.org/abs/2101.00436)

## 0、执行总览（粗粒度索引）

> **本质难题与核心解法**
> - 传统多跳检索把前几跳召回的**整篇段落**直接拼回原问题再去搜下一跳：一篇 200 字的段落里往往只有 1 句话含桥接实体，跳到第 3、4 跳时一方面迅速撑爆编码器 512 token 上限（**上下文膨胀**），另一方面大量无关背景词把真正的新线索彻底淹没（**噪音稀释**）。
> - 如果每跳改由生成式 LLM 自由改写下一跳查询，不仅逐 token 解码延迟极高，还容易凭空编造实体或改偏原意（**幻觉漂移**）。
> - **Baleen 的破局思路**：底层直接复用 ColBERT 多向量索引，用 **FLIPR（Focused Late Interaction）** 在每跳打分时只聚焦原问题和历史事实里得分最高的局部 token，配合 **两阶段 Electra 句子级压缩器（Condenser）** 做“抽取式瘦身”——每跳只挑极少数核心事实句带入下一跳，并实时重筛剔除早期误选的假线索。

**离线建库（复用 ColBERT 索引 + 准备句子库 + 训练两阶段压缩器）**
1. [**复用 ColBERT 索引与句子库**](#离线1-复用colbert索引与句子库)：全库段落按标准 ColBERT 流程建多向量索引（不建图谱），另存按句切分的 `collectionX` JSONL 语料供在线按 `(pid, sid)` 查表
2. [**训练两阶段 Electra 压缩器**](#离线2-训练两阶段electra压缩器)：基于 `ElectraReader` 分别训练单段筛选模型 `modelL1` 与跨段联合重筛模型 `modelL2`，利用句子前插 `[MASK]` 槽位一次性给全段所有句子打分

**在线检索（循环 `num_hops` 跳，默认 `depth=100`，每跳预算 `k = depth // num_hops`）**
> 贯穿所有跳数的三个全局状态（见 `baleen/engine.py`）：
> - `facts`：当前保留的核心事实句列表，元素为 `(pid, sid)`（段落 ID + 句号），初始为空 `[]`
> - `context`：把 `facts` 对应的 `"标题 | 句子"` 用 `' [SEP] '` 拼成的短上下文串，作为下一跳 ColBERT 检索的追加背景（Hop 0 为 `None`）
> - `pids_bag`：跨跳累计收集的候选段落集合，每跳按序补齐 `k` 篇，最终保证凑满 `depth`（100）篇

1. [**多跳查询编码**](#在线1-多跳查询编码)：原问题定长编码为 64 token（不足补 `[MASK]`），历史 `context` 紧接其后（总长 $\le 512$ ），整体送入 ColBERT 输出多向量矩阵 $Q$
2. [**FLIPR 聚焦后期交互检索**](#在线2-flipr聚焦后期交互检索)：检索时不再对全部 query token 的 MaxSim 求和，而是对原问题段只取 Top-32、历史事实段只取 Top-8 求和；剔除 `facts` 已有段落后截前 `k` 篇进入压缩
3. [**Stage 1 单段级聚焦压缩**](#在线3-stage1单段级聚焦压缩)：用 `' # '` 拼出 `query + 历史事实`，逐篇扫描本跳 `k` 篇新段落的所有句子，由 `modelL1` 跨段挑全局 Top-9 句，与历史 `facts` 合并去重截前 9 句
4. [**Stage 2 跨段全局重筛与输出**](#在线4-stage2跨段全局重筛与输出)：每跳紧接着把这最多 9 句跨段候选拼成单篇超段落送进 `modelL2` 联合重打分——得分 `> 0` 的更新为新 `facts` 驱动下一跳（自动淘汰早期假线索）；最后一跳按“至少 2 句、最多 4 篇文档”输出最终证据链 `stage2_L3x`

---

## 一、离线阶段

### 离线1-复用colbert索引与句子库
- **底层检索引擎**：直接沿用标准 ColBERT 多向量索引（文档离线编码为 token 级 128 维向量矩阵 + IVF/PLAID 倒排结构，详见 [ColBERT-PLAID](../ColBERT-PLAID/method.md)），不需要离线抽取实体图谱或预建文档边。
- **句子级语料查表结构（`collectionX` / `CollectionY`）**：
  - 离线需准备按句子切分好的 JSONL 语料（每行包含 `pid`、`title` 和句子列表 `text`），启动时在内存中构建两张字典（见 `baleen/condenser/condense.py`）：
    - `CollectionX[pid] = [title] + text`：保留原始标题与完整句子列表，供 Stage 1 逐篇扫描打分；
    - `CollectionY[(pid, sid)] = title + " | " + sentence`：把文档标题拼在每一句话前面，保证单句抽离原文后依然自带主语实体，供跨跳 `context` 拼接和 Stage 2 联合重筛使用。

### 离线2-训练两阶段electra压缩器
- **模型骨架（`ElectraReader`，见 `baleen/condenser/model.py`）**：
  - 底层为 `google/electra-base-discriminator` 或 `google/electra-large-discriminator`，顶层仅接一个线性分类头 `nn.Linear(hidden_size, 1)`，无生成解码器。
  - **单次前向多句并行打分（`[MASK]` 槽位技巧）**：把候选句子拼进输入序列时，在每一句话前面插入一个 `[MASK]`（token id 为 `103`）；Electra 前向跑完后，代码直接筛选所有 `input_ids == 103` 位置的隐藏态送进线性头，用 `_mask_2d_index` 按样本整理成二维得分矩阵（不同段落句子数不等，空位填 $-\infty$ ）。一次前向即可同时评估整篇段落里的全部句子，推理极快且绝不会像生成式 LLM 那样编造幻觉。
- **两个独立训练的 Checkpoint**：
  - **`modelL1`（Stage 1 压缩器）**：学会在“已知原问题 + 历史事实”的条件下，独立扫描单篇新召回段落，快速筛出最可能推进下一跳推理的候选句子；
  - **`modelL2`（Stage 2 压缩器）**：学会在“仅看原问题”的条件下，把来自不同段落、不同跳数的候选事实句放在同一个自注意力窗口里联合比对，识别真正首尾相连的证据链、把孤立或误选的假线索打成负分。

---

## 二、在线阶段

每条查询进入 `Baleen.search(query, num_hops, depth=100)` 后，先算每跳预算 `k = depth // num_hops`（例如 2 跳时 `k=50`，4 跳时 `k=25`），再循环执行 `num_hops` 轮“检索 → Stage 1 压缩 → Stage 2 重筛”。

### 在线1-多跳查询编码
- 入口在 `HopSearcher.encode`（`baleen/hop_searcher.py`），底层调用 `QueryTokenizer.tensorize`（`colbert/modeling/tokenization/query_tokenization.py`），把查询拆成“固定前段 + 动态后段”两段拼接：
  1. **原问题段（定长 `query_maxlen = 64`）**：
     - 开头插入 `[CLS]` 和查询标记 `[Q]`，截断或补齐至 64 token，并按 ColBERT 惯例把所有 `[PAD]` 替换成 `[MASK]`（充当软查询扩展位）。
  2. **历史事实段（变长，上限 `background_maxlen = 512 - 64 + 1 = 449`）**：
     - Hop 0 时 `context` 为 `None`，跳过此步；
     - 第 2 跳及之后，`context` 为上一跳浓缩出的事实串（格式为 `"标题1 | 事实句1 [SEP] 标题2 | 事实句2 ..."`），单独 tokenize 后去掉开头的 `[CLS]`（`[:, 1:]`），直接拼在 64 维原问题 token 后面，总长度 $L_Q \le 512$ 。
- 拼好的整条 `input_ids` 一次性送入 ColBERT 编码器，输出查询多向量矩阵 $Q \in \mathbb{R}^{L_Q \times 128}$ （Hop 0 恒为 $64 \times 128$ ，后续跳随事实句数在 $64 \sim 512$ 之间动态变化）。

### 在线2-flipr聚焦后期交互检索
- **为什么标准 ColBERT MaxSim 在多跳场景下会跑偏？**
  - 标准 ColBERT 把查询里所有 $L_Q$ 个 token 的最大相似度全部相加。但在多跳检索里，原问题前半段往往已被第 1 跳满足，且历史事实句里也夹杂大量非实体修饰词；如果全量求和，一篇只重复命中“旧约束 + 背景废话”的段落反而会压过真正包含“下一跳新答案”的目标段落。
- **FLIPR（Focused Late Interaction Passage Retrieval）打分公式**：
  - 见 `colbert/modeling/colbert.py` 中的 `colbert_score_reduce(..., interaction='flipr')`：
  - 先算查询第 $i$ 个 token 与候选段落 $d$ 所有 token 的最大点积相似度：

    $`\displaystyle s_i(d) = \max_{j \in d} \left( Q_i \cdot D_j^\top \right)`$

  - 然后把 $L_Q$ 个 token 严格按位置切成“原问题段（前 64 位）”和“历史事实段（第 65 位起）”，**各自只取 Top-K 求和**（源码固定超参 `query_maxlen = 64`、 $K_1 = 32$ 、 $K_2 = 8$ ）：

    $`\displaystyle \mathrm{Score}_{\text{FLIPR}}(q, c, d) = \underbrace{\sum_{i \in \mathrm{Top}\text{-}32(1..64)} s_i(d)}_{A\text{：原问题聚焦段}} + \underbrace{\sum_{i \in \mathrm{Top}\text{-}8(65..L_Q)} s_i(d)}_{B\text{：历史事实聚焦段（无上下文时为 } 0\text{）}}`$

  - **直觉效果**：
    - 原问题段只取 Top-32（刚好一半）：允许目标段落只精准匹配当前尚未解决的那一半问题约束，不必强求一篇段落同时回答整道多跳题；
    - 历史事实段只取 Top-8：哪怕拼进了 4～5 句浓缩事实（上百个 token），最终只认最强的 8 个核心桥接词 token，彻底免疫冗余词稀释。
- **候选过滤与预算控制**：
  - 每次 `searcher.search(query, context=context, k=depth)` 召回 `depth`（100）篇段落；
  - 遍历排序结果，跳过已经在 `facts` 里出现过的段落（`pid not in facts_pids`），截取前 `k` 篇构成 `ranking_` 送入压缩器；同时顺手往 `pids_bag` 里补齐至 `k * (hop_idx + 1)` 篇不重复段落，确保全流程结束时 `pids_bag` 恰好收满 100 篇。

### 在线3-stage1单段级聚焦压缩
- 对应 `Condenser._stage1(query, BACKS, ranking, TOPK=9)`（`baleen/condenser/condense.py`）：
  1. **拼接历史条件查询**：从 `CollectionY` 取出当前已有的历史事实句 `BACKS`，用 `' # '` 拼在原问题后面：
     ```text
     query_L1 = 原问题 # 标题1 | 历史事实1 # 标题2 | 历史事实2 ...
     ```
  2. **逐篇构造 `[MASK]` 句子序列**：遍历本跳选出的 `k` 篇新段落，对每篇 `CollectionX[pid] = [title, s_0, s_1, ...]` 用 `' [MASK] '` 拼接成一条文本：
     ```text
     passage = title [MASK] s_0 [MASK] s_1 [MASK] s_2 ...
     ```
     这里第 `sid` 个 `[MASK]` 恰好锚定在句子 `s_sid` 之前。
  3. **跨段落全局截 Top-9**：
     - 将 `query_L1` 与这 `k` 篇段落组成 batch 送入 `modelL1` 跑一次混合精度推理，得到每个 `(pid, sid)` 的标量相关性分；
     - 把所有 `k` 篇段落的句子得分摊平到一维，直接取全局 **Top-9** 句子 `preds`；
     - 将历史事实 `BACKS` 与本跳新挑的 `preds` 合并、保序去重（`f7`），再截断前 9 句输出 `pred_plus`：

       $`\displaystyle \mathrm{Cand}_{\text{S1}} = \mathrm{dedup}(\mathrm{BACKS} + \mathrm{preds})[:9]`$

### 在线4-stage2跨段全局重筛与输出
- **关键工程设计**：Stage 2 并非只在全部跳数跑完后才执行一次，而是**每一跳紧跟在 Stage 1 之后都会跑一遍**（见 `Condenser.condense`）。
- 对应 `Condenser._stage2(query, preds)`：
  1. **跨段拼装单一超段落**：把 Stage 1 产出的最多 9 句候选（可能混合了前几跳的老事实和本跳的新事实），每句从 `CollectionY` 取出 `"标题 | 句子"`，全部前置 `[MASK]` 拼成**同一条文本**：
     ```text
     psg = " [MASK] 标题A | 句子A [MASK] 标题B | 句子B ..."
     ```
  2. **全局联合注意力重打分**：把 `(纯原问题 query, psg)` 送入 `modelL2` 做单次前向。此时来自不同跳数、不同文档的 9 句话在同一个 Transformer 窗口里两两可见，模型能直接判断哪几句话能拼成完整逻辑链、哪几句只是早期跳误选的死胡同。
  3. **按得分降序先截前 5（`[:5]`），再按两种规则分流输出**：
     - **更新 `facts`（驱动下一跳检索）**：只保留 `score > 0` 的句子（最多 5 句）。如果第 1 跳误选了某条假线索，到第 2 跳和真正的新证据同台比对时得分跌破 0，就会被**当场踢出 `facts`**，不再污染下一跳的 `context`。
     - **生成 `stage2_L3x`（最终证据链输出）**：
       - 至少保底 2 句（阈值取 `min(0, preds[1][0] - 1e-10)`，即使整体分数偏低也确保不空）；
       - 按排序先后最多保留来自 4 篇不同文档的句子（`earliest_pids = dedup(pids)[:4]`），把最终证据链严格控制在紧凑范围内。
  4. **回写 `context` 进入下一跳**：用更新后的 `facts` 拼出新的 `context = ' [SEP] '.join(...)` 传给下一跳 `searcher.search`；当 `num_hops` 跳全部结束后，返回最后一轮的 `(stage2_L3x, pids_bag, stage1_preds)`。

---

## 三、与 SAG2 的本质对比

Baleen 与 SAG2 都不让生成式 LLM 在线自由写 query（共同规避高延迟与幻觉），且都强调“每跳只抽最精炼的桥梁信息驱动下一跳”，但两者在底层表征、离线成本和推理机制上走了两条完全不同的技术路线：

| 对比维度 | Baleen（ColBERT + Condenser） | SAG2（SQLite FTS5 + Jev） |
| :--- | :--- | :--- |
| **底层检索方式** | ColBERT 稠密多向量（token 级 128 维）+ **FLIPR**（原问题 Top-32 + 历史事实 Top-8 MaxSim） | SQLite FTS5 倒排表 + 自研 C 扩展 **BM25**（`title : heading : body = 2 : 2 : 1`） |
| **离线成本与迁移性** | 重离线：需 GPU 编码全库 token 向量建索引，且需多跳标注数据有监督训练 `modelL1` / `modelL2` | 零向量、零训练：纯分词建倒排 + 预统计 `aliases` / `DF` / `diversity_idf`，开箱即用 |
| **多跳桥梁形态** | 抽取式完整自然语言事实句（`"标题 \| 句子"`，每跳最多保留 5 句） | 统计激活出的 Top-20 桥接词 / 多词实体短语（带 0 命中两级词表修复） |
| **抗噪音与防跑偏机制** | FLIPR 硬截断局部 Top-K + Stage 2 每跳跨段联合重筛（`score <= 0` 直接淘汰假线索） | 4 因子激活过滤原问题旧词 + 锁定 Hop 0 前 5 锚点保送 + 全局评分账本 `latest` |
| **跨段证据整合方式** | 专用 `modelL2` 把最多 9 句跨段事实塞进同一窗口做全交互重排，直接输出最终证据句 | 通用决策模型 Jev 带上下文逐篇打连续概率分 + Top-10 内部零开销本地 DPP 去重 |
| **适用场景取舍** | 同分布大规模多跳 QA（如 HotpotQA / HoVer），追求极致的检索-压缩协同精度与低延迟 | 跨领域/私有知识库零样本多跳检索，无标注训练数据、强调可解释与轻量部署 |
