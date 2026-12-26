# GraLC-RAG（结构感知晚切分检索）总流程

- 源码：https://github.com/pouriamrt/gralc-rag
- 论文：[GraLC-RAG (arXiv)](https://arxiv.org/abs/2603.22633v1)

## 0、执行总览（粗粒度索引）

> 核心思想：返回形态依然是「1 段 chunk 原文 + 1 条单向量」，不改检索范式，只改建库时的两件事——**① 晚切分（Late Chunking）**：先带上下文把整篇文档算成逐 token 的向量矩阵，再切 chunk 并对区间内 token 向量取平均，让短 chunk 天然带上下文语义；**② 结构感知切点**：给每个 token 间隙按「章节/段落结构 + 左右语义突变 − 医学实体内部惩罚」打分，沿局部峰下刀，不乱劈章节和专有名词。在此之上，作者还叠加了可选的医学概念向量增强与在线概念重排。

**先厘清三件事的边界（最容易混在一起）**

| 操作 | 决定什么 | 是否决定返回哪段原文 |
| :--- | :--- | :--- |
| **tokenizer 分词** | 模型把文本拆成哪些 token 序列 | 否 |
| **滑动模型读取窗口** | 一次喂给 Transformer 多少 token（窗口可重叠） | 否 |
| **划分 chunk** | 最终每条检索记录对应的原文起止范围与单向量区间 | **是** |

```text
传统先切后算：正文 → 划分 chunk → 每条单独 encode() → 每条 1 个向量（短块缺前文指代）
晚切分流程：  正文 → 分词 → 重叠窗口算全文 token 向量 → 划分 chunk → 区间均值池化 → 每条 1 个向量
```

- **为什么晚切分能解决短 chunk 代词断句问题**：传统做法先切块再各自编码，一旦某段开头是“该药物显著降低了复发率”，模型看不到前文具体药名，算出的句向量语义残缺。晚切分先让 Transformer 带着前后文通读全文（窗口内自注意力让“该药物”对应的 token 隐藏状态已经吸收了前文药名语义），再去切块并把区间内 token 向量取平均，切出来的短 chunk 自然带着窗口内的局部上下文。

**离线建库（先编码后切块 + 可选概念增强）**
1. [**解析文档结构**](#离线1-解析文档结构)：从 JATS XML 提取 `ParsedArticle`（章节标题、层级、有序自然段），拼接全文并记录段落边界（注意公开脚本拼接符不一致的偏移 bug）
2. [**重叠窗口算全文 token 向量**](#离线2-重叠窗口算全文token向量)：按滑动重叠窗口（全文脚本 256 / 重叠 64）取底层 `last_hidden_state`，用三角形中心权重融合重叠区，合成全文 $N \times 384$ 的 token 向量矩阵与 `token_to_char` 偏移表
3. [**给每个 token 间隙打切分分**](#离线3-给每个token间隙打切分分)：按 `0.5 × 结构分 + 0.3 × 左右 32 token 语义差异 − 0.5 × 实体内部标记` 计算全部 $N - 1$ 个间隙的边界得分
4. [**选局部峰定切点与区间池化**](#离线4-选局部峰定切点与区间池化)：`find_peaks` 取得分 $\ge 0.3$ 且间距 $\ge$ `min_chunk` 的局部峰，超长 `max_chunk` 强制补切；区间内 token 向量直接均值池化得到 1 条单向量（注意公开代码 `g` vs `g+1` 的 1-token 起点偏移 bug）
5. [**可选：医学概念向量增强入库**](#离线5-可选医学概念向量增强入库)：区分论文设计（UMLS + SapBERT + GAT + token 级注入）与代码实际跑法（MeSH 词表 + SapBERT + 语料 PCA 降到 384 维 + chunk 级加 `0.1 × 均值`），L2 归一化写入 FAISS `IndexFlatIP`

**在线检索（单向量粗召回 + 可选概念重排）**
1. [**单向量粗召回**](#在线1-单向量粗召回)：query 经同一个 `all-MiniLM-L6-v2` 编成 1 条 384 维归一化向量，在 FAISS 内积检索取 Top-20
2. [**可选：概念分融合重排**](#在线2-可选概念分融合重排)：仅在 Top-20 内部按 `0.7 × 向量分 + 0.3 × 名称匹配分` 重排返回（实测负收益，附真实边界与工程单拆建议）

---

## 一、离线阶段

### 离线1-解析文档结构
- 源码入口：`corpus/parser.py`（`parse_pmc_xml()`）
  - 递归解析 JATS XML 的 `<sec>` 与 `<p>`，产出 `ParsedArticle`：含 `pmid`、`title`、`abstract`、嵌套 `sections` 以及按深度优先展平的 `paragraphs` 列表。
  - 每个 `Paragraph` 记录 5 个字段：`text`（段正文）、`section_title`（所属章节名）、`section_level`（`0` 为一级章节，`> 0` 为下级章节）、`position`（全文段序号）、`citations`（`<xref ref-type="bibr">` 的 `rid`，只存下，后续切分打分完全没用到）。
- 全文拼接与 **源码真实 Bug #1（拼接符不一致导致实体偏移错位）**：
  - `structure_aware_chunk()` 内部拼给 tokenizer 的全文用的是双换行：`full_text = "\n\n".join(p.text for p in article.paragraphs)`；
  - 但实验入口 `scripts/08_evaluate_fulltext_retrieval.py` 在调用 `entity_linker.get_entity_spans(text)` 抽医学实体字符跨度时，用的却是单空格：`text = " ".join(p.text for p in article.paragraphs)`。
  - 结果每跨一个自然段就差 1 个字符偏移，文档段落越多错位越远，后续把 `entity_spans` 映射回 `token_to_char` 时，实体内部惩罚会打偏到错误的 token 上。工程移植时，实体匹配和 tokenizer 必须吃**同一份拼接字符串**。

### 离线2-重叠窗口算全文token向量
- 源码入口：`chunking/structure_aware.py`（`_compute_token_embeddings()`、`_triangular_weights()`）
- 默认文本编码器为 `all-MiniLM-L6-v2`（隐藏维 `384`），不调用直接返回句向量的 `model.encode()`，而是直接拿底层 Transformer（`model[0].auto_model`）逐窗口读 `last_hidden_state`：
  1. **整篇一次性分词**：调用 `tokenizer(full_text, return_offsets_mapping=True, truncation=False, add_special_tokens=False)`，拿到全文 `input_ids`（长度 $N$ ）与字符偏移映射 `token_to_char = [start for start, _ in offsets]`。
  2. **滑动重叠窗口前向**：步长 `stride = max_tokens - overlap`（全文脚本 `08` 传 `max_chunk=256`、`min_chunk=64` 直接复用为 `max_tokens=256`、`overlap=64`，即 `stride=192`，窗口依次为 `[0, 256)`、`[192, 448)`……，总编码量约为全文的 `256 / 192 ≈ 1.33` 倍）。每个窗口前向取 `outputs.last_hidden_state`，得到 `(win_len, 384)`。
  3. **三角形中心加权融合重叠区**：窗口边缘 token 缺少一侧上下文、表示容易失真，代码给长度为 $L$ 的窗口生成对称三角形权重向量，中心权重大、两端趋近 0：

     $`\displaystyle w_i = 1 - \frac{|i - L / 2 + 0.5|}{L / 2}, \quad i = 0, 1, \dots, L - 1`$

     对每个窗口累加加权向量与权重和，遍历完所有窗口后归一化，得到全文逐 token 向量矩阵 $H \in \mathbb{R}^{N \times 384}$ （`float32`）：

     $`\displaystyle H_t = \frac{\sum_{m \ni t} w_{m, t} \cdot h_{m, t}}{\max\left(\sum_{m \ni t} w_{m, t}, 10^{-12}\right)}`$

     （注：上面公式中分母保护值为 `1e-12`；实际代码里先用 `float64` 累加 `weighted_sum` 和 `weight_sum`，最后转回 `float32`。）
- **附带好处**：同一篇文档只需编码一次得到 $N \times 384$ 矩阵，即可复用于不同切分策略的离线对照实验。

### 离线3-给每个token间隙打切分分
- 源码入口：`chunking/structure_aware.py`（`compute_boundary_scores()`）
- **直观意图**：模拟人读长文时找「自然换气点」——遇到章节/段落边界优先切；没有结构标记但前后语义突然换话题也切；如果正好落在医学专有名词内部就狠扣分，防止把一个术语劈成两半。
- 对全文 $N$ 个 token 之间的全部 $N - 1$ 个相邻间隙 $g \in \{0, 1, \dots, N - 2\}$ （位于 token $g$ 与 token $g + 1$ 之间），逐位计算边界得分：

  $`\displaystyle \text{BoundaryScore}(g) = 0.5 \cdot S_{\text{struct}}(g) + 0.3 \cdot S_{\text{sem}}(g) - 0.5 \cdot I_{\text{entity}}(g)`$

  三项在源码里的精确算式与取值如下：
  - **结构分** $S_{\text{struct}}(g)$ （权重 `alpha1 = 0.5`）：
    - 顺序在 `full_text` 中用 `text.find(para.text, running_offset)` 找每个自然段的起点字符偏移 `char_start`，再用二分查找 `_map_char_offset_to_token()` 映射到 `tok_idx`，将该段边界记在紧邻其前的间隙 `gap_idx = max(0, tok_idx - 1)`（若多个段落撞在同一间隙则取 `max`）。
    - 与前一段相比：换了一级章节（`section_title` 变化且 `section_level == 0`）记 `1.0`；换了下级章节（`section_title` 变化且 `section_level > 0`）记 `0.7`；同章节内换自然段记 `0.4`；其余位置为 `0.0`。第 0 段之前不打分。
  - **左右语义差异** $S_{\text{sem}}(g)$ （权重 `alpha2 = 0.3`）：
    - 代码默认 `window_size = 64`，半宽 `half_w = 32`：取间隙左侧最多 32 个 token `[max(0, g + 1 - 32), g + 1)` 的向量均值 $\bar{h}_L(g)$ ，与右侧最多 32 个 token `[g + 1, min(N, g + 1 + 32))` 的向量均值 $\bar{h}_R(g)$ ，计算余弦距离：

      $`\displaystyle S_{\text{sem}}(g) = 1 - \cos\left(\bar{h}_L(g), \bar{h}_R(g)\right)`$

    - 即使文档没有任何标题层级，只要前后 32 个 token 语义发生突变，也能在这里抬高边界分。
  - **实体内部惩罚指示** $I_{\text{entity}}(g)$ （扣分 `0.5`）：
    - 对传入的每个实体字符跨度 `(char_start, char_end)`，二分映射到 `(tok_start, tok_end)`，将实体跨度内部的所有间隙 $g \in [\text{start}, \min(\text{end}, N - 1))$ 置 $I_{\text{entity}}(g) = 1$ （直接减去 `0.5`），其余为 `0`。

### 离线4-选局部峰定切点与区间池化
- 源码入口：`chunking/structure_aware.py`（`_select_boundaries()`、`structure_aware_chunk()`）
- **第 1 步：局部峰选切点 + 超长强制补切**
  - 调用 `scipy.signal.find_peaks(scores, height=0.3, distance=min_chunk)`：只保留得分 $\ge 0.3$ 的局部极大值，并保证任意两个选中峰的间距 $\ge$ `min_chunk`。
  - 顺序扫描候选切点 `b`，若当前段长 `b - prev > max_chunk`（以及末尾残段 `total_tokens - prev > max_chunk`），不断在 `prev + max_chunk` 处插入强制切点，最后去重排序得到 `boundaries`。
  - **三个细节/坑点**：
    1. **三套 `min_chunk / max_chunk` 参数不能混用**：论文正文写 `128 / 1024`，函数默认签名是 `128 / 512`，而全文实验脚本 `08` 实际传的是 `64 / 256`（并复用为窗口长度 `256` 与重叠 `64`）。
    2. **约束不严格**：`find_peaks` 的 `distance=min_chunk` 只保证峰与峰之间的间距，不保证首段、尾段或强制补切后的残段长度 $\ge$ `min_chunk`；且超长强制补切按固定步长硬砍，不会避开医学实体。
    3. **源码真实 Bug #2（`g` vs `g + 1` 起点偏移 1 token）**：间隙 $g$ 位于 token $g$ 与 token $g + 1$ 之间，切开后左侧 chunk 应到 `g + 1`（不含），右侧 chunk 应从 `g + 1` 起算；但代码在 `structure_aware_chunk()` 中直接把 `find_peaks` 返回的间隙下标 `boundaries` 当作 token 起点拼成 `starts = [0] + boundaries`、`ends = boundaries + [total_tokens]`，导致每个切点右侧 chunk 都多吞进了前一段的最后一个 token $g$ 。
- **第 2 步：区间均值池化与 chunk 元数据组装**
  - 对每个切分出来的 token 区间 $[s, e)$ ，直接对 `token_embeddings[s:e]` 取算术平均得到 1 条 384 维 chunk 向量（离线后即丢弃 token 级矩阵，不存 token 向量供在线打分）：

    $`\displaystyle v_{\text{chunk}} = \frac{1}{e - s} \sum_{t = s}^{e - 1} H_t`$

  - 按 `token_to_char[s]` 到 `token_to_char[e]`（末段到 `len(full_text)`）截出原文 `chunk_text`；
  - 用 `_dominant_section()` 计算 `[char_start, char_end)` 与各自然段字符区间的重叠长度，取重叠字符最多的章节作为 `section_title`；
  - 产出 `Chunk(text, embedding, metadata)`，元数据包含 `strategy`、`position`、`doc_id`、`section_title`、`token_span`。

### 离线5-可选医学概念向量增强入库
- **论文设计与公开代码实际跑法完全是两条路径**，对照如下：

| 环节 | 论文设计（图 1 / §3.1.2–3.1.5） | 公开代码实际跑法（`08` 脚本 + `kg_infusion.py`） |
| :--- | :--- | :--- |
| **术语识别** | 实体链接到 UMLS 概念，取 CUI | `SimpleEntityLinker` 用 MeSH 词表按最长优先正则 `\b(...)\b` 匹配，返回 `text / start / end / mesh_id`；不调 UMLS，不取 CUI |
| **概念编码** | SapBERT 编码 + 1 跳邻居做 GAT 聚合 + MLP 投影到 token 维度 | `load_sapbert_embeddings()` 用 `SapBERT-from-PubMedBERT-fulltext` 取 `[CLS]` 得 768 维（缓存至 `sapbert_cache.npz`），再由 `project_embeddings()` 在语料命中实体上拟合 PCA 降到 384 维（样本不足 384 时零填充） |
| **注入位置** | 注入到命中实体覆盖的 token 向量上，再随 chunk 均值池化 | 先有 chunk 向量，再用 `find_entities(c.text)` 找该 chunk 命中实体，把命中实体的 384 维向量均值乘 `0.1` 加到 chunk 向量上 |
| **训练与可复现性** | 未交代 GAT/MLP 的训练数据、损失函数，也无公开权重 | 无训练过程；PCA 为建库时临时拟合的线性投影，语料变动重新拟合后旧向量空间会漂移 |

- **代码里未接线的函数**：`knowledge/kg_infusion.py` 确实写了 token 级注入函数 `infuse_kg_into_tokens()`，但 `08_evaluate_fulltext_retrieval.py` 和 `10_evaluate_fulltext_generation.py` 两个实验入口都没有调用它，也没有 GAT 模块。实际跑的是 chunk 级加权融合与归一化：

  $`\displaystyle v_{\text{enriched}} = \frac{v_{\text{chunk}} + 0.1 \cdot \bar{e}_{\text{ent}}}{\left\|v_{\text{chunk}} + 0.1 \cdot \bar{e}_{\text{ent}}\right\|_2}`$

  其中 $\bar{e}_{\text{ent}}$ 是该 chunk 命中且在投影缓存表中有向量的全部 MeSH 实体向量的均值。
- **FAISS 入库**（`retrieval/index.py`）：`VectorIndex.build()` 对所有 chunk 向量做 L2 归一化后写入 `faiss.IndexFlatIP(384)`（内积等价于余弦相似度），并行持久化 `.faiss` 索引文件与 `.meta.pkl` 元数据列表（额外在内存中维护 `chunk_entity_map: chunk_idx → list[str]` 供在线概念重排使用）。

---

## 二、在线阶段

### 在线1-单向量粗召回
- 源码入口：`retrieval/index.py`（`VectorIndex.search()`）+ `scripts/08_evaluate_fulltext_retrieval.py`
- 用户 query 经过同一个 `all-MiniLM-L6-v2` 编码并 L2 归一化，得到 1 条 384 维向量；
- 在 `faiss.IndexFlatIP` 中做内积检索，取 Top-20（`TOP_K = 20`），按行号取出对应的元数据（`doc_id`、`section_title`、`chunk_idx`、`text`）与余弦相似度分 $S_{\text{dense}}(q, c)$ 。
- **能力边界**：检索形态仍然是「1 条 query 向量对 1 条 chunk 向量」。晚切分只能让单个 chunk 带上滑动窗口内的局部上下文，**无法把分散在不同章节的多个证据 chunk 自动捆在一起召回**（例如“方法”段写评价指标、“结果”段写数值对比，两者依然各自独立打分）。

### 在线2-可选概念分融合重排
- 源码入口：`scripts/08_evaluate_fulltext_retrieval.py`（`_evaluate_retrieval()`，仅策略名含 `graph` 时触发）
- **只在粗召回 Top-20 内部重排，不扩张候选池**：
  1. 用 `SimpleEntityLinker.find_entities(qtext)` 抽出 query 中的医学实体名集合 $E_q$ ，按候选 `chunk_idx` 从 `chunk_entity_map` 取出该候选包含的实体名集合 $E_c$ ；
  2. 双方都查建库阶段同一张 384 维 PCA 实体向量表（过滤掉不在表中的实体，记为 $E_q'$ 、 $E_c'$ ）；
  3. 对 query 里的每个实体，在候选 chunk 的实体里找余弦相似度最高的一个，再对所有 query 实体取均值，作为名称匹配分 $S_{\text{kg}}(q, c)$ （若任一方为空则为 `0.0`）：

     $`\displaystyle S_{\text{kg}}(q, c) = \frac{1}{|E_q'|} \sum_{e_q \in E_q'} \max_{e_c \in E_c'} \cos\left(v_{e_q}, v_{e_c}\right)`$

  4. 按 `KG_WEIGHT_BETA = 0.7` 做线性融合重排并返回 Top-20：

     $`\displaystyle S_{\text{hybrid}}(q, c) = 0.7 \cdot S_{\text{dense}}(q, c) + 0.3 \cdot S_{\text{kg}}(q, c)`$

- **真实效果边界（踩坑记录）**：
  - **加 KG 与在线概念重排后，作者自己的排名指标反而全线下降**：
    - PubMedQA 摘要检索 MRR：纯语义切分基线 `Semantic` 为 `0.9802`，加 KG 向量后 `GraLC (KG)` 降到 `0.9687`，再加在线概念重排降到 `0.9502`；
    - PMC 全文跨章节检索 MRR：`Semantic` 为 `0.517`，纯结构感知晚切分 `structure_aware` 降到 `0.365`，加 KG 向量后 `GraLC (KG)` 进一步降到 `0.323`。
  - **为什么概念重排容易倒挂**：概念分只看病名/药名是否重合，不看段落是否真正回答了问题。比如“方法”段向量分 `0.74`、实体全命中名称分 `1.00`，合分 `0.818`；“结果”段向量分 `0.83`、没重复写全称名称分 `0.00`，合分 `0.581`——结果段直接被方法段反超。
  - **论文里的章节覆盖指标有统计口径偏差**：论文强调的 `SecCov@20` 收益，其代码实现（`evaluation/crosssection_metrics.py`）算的是 Top-k 检索结果中去重后的章节标签数均值（而非论文写的除以总章节数），且评测调用时没有校验这些章节是否来自目标文档，不能直接当有效结论引用。
  - **实际工程最值得单拆复用的两个模块**：
    - 不要照搬外部图谱增强（MeSH/UMLS + SapBERT + PCA）和在线 `0.7 / 0.3` 概念重排，成本高（作者 CPU 建库实测 KG 版耗时是朴素切分的 57.5 倍）且对排序有负收益；
    - 真正值得拆出来单独做消融验证的，是**完全不依赖外部知识图谱的两个模块**：① **结构感知切点**（章节/段落结构分 + 左右 32 token 语义突变 + 峰选约束），② **晚切分**（重叠窗口中心加权 `last_hidden_state` + 区间均值池化）；并且只适用于指南、论文全文这类有清晰层级结构、上下文指代密集的长文档（纯摘要或短文本意义不大）。
