# 实体与四元组结构化抽取 + AC 自动机重排（R2.1-K）总流程

## 0、执行总览（粗粒度索引）

> **核心动机**：在 ES（BM25 + Dense RRF）初召回 Top-N 候选池里，直接靠词面 BM25 容易被摘要里的背景铺垫和顺带提及的废话误导；直接拿 LLM 逐篇精排又太慢、在线延迟吃不消。这套方案把 LLM 挪到**离线**做信息提纯——每条证据抽成「主题实体 + 四元组（`subject_entity / relation / related_content / applicable_conditions`）」；**在线**用 Aho-Corasick（AC）自动机对检索式做 $O(L)$ 单遍线性扫描（典型耗时 1～3 ms），按命中短语数给候选池重新排位。命中**只增强排序信号，不硬删 0 分证据**。

**两条独立对照路线（共用同一份离线抽取产物，分别建索引、匹配与评测）**
- `R2.1.1-K`（`entities` 路线）：只索引每条证据去重后的主题实体，验证纯实体对焦信号。
- `R2.1.2-K`（`quadruples` 路线）：将四元组的 4 个字段拆成独立短语入索引，验证结构化关系与限定条件的补充信号。
- 三个来源（`paper` / `paper_cn` / `guide`） × 两条路线 = **6 套完全隔离的索引与自动机**，互不混串。

**离线建库（抽取提纯 → 严格校验 → 构建 AC 与外部关联表 → 原子发布）**
1. [**证据结构化抽取与派生**](#离线1-证据结构化抽取与派生)：离线 LLM 从每条证据的标题 + 摘要（或指南 chunk）抽取四元组，并按首次出现顺序去重派生主题实体（不再二次调 LLM）
2. [**输入校验与短语规范化**](#离线2-输入校验与短语规范化)：核对两份抽取文件的证据 ID 覆盖与派生一致性，按固定排序锁定输入顺序；所有短语统一做 NFKC + `casefold()` + 空白合并
3. [**AC 自动机与外部关联表拆分设计**](#离线3-ac自动机与外部关联表拆分设计)：`Automaton(STORE_INTS)` 只存 `规范化短语 → term_id`，外部 `terms.jsonl` 存 `term_id → 证据/原文/字段/四元组位置`；四元组 4 字段拆开独立入词表、跨证据跨字段复用 `term_id`
4. [**版本化原子发布与加载校验**](#离线4-版本化原子发布与加载校验)：写入独立版本目录（`automaton.pkl`、`terms.jsonl`、`evidence_ids.json`、`manifest.json`），全部落盘后再切换 `current.json`；加载时反向做四重一致性校验

**在线重排（毫秒级单遍扫描 → 池内回填去重计分 → 评测推荐增益）**
1. [**候选池截取与覆盖校验**](#在线1-候选池截取与覆盖校验)：按原 RRF 顺序截取前 N 条候选，核对这 N 个具体证据 ID 全部在 `evidence_ids.json` 已处理集合内
2. [**单遍线性扫描与中英文边界规则**](#在线2-单遍线性扫描与中英文边界规则)：检索式同口径规范化后跑 `automaton.iter(text)`；英文端点强制查 ASCII 词边界防误中，中文保留子串与重叠命中
3. [**池内回填、去重计分与排序**](#在线3-池内回填去重计分与排序)：按 `term_id` O(1) 查外部关联表并过滤到当前 Top-N；实体按 `term_id` 去重、四元组按 `(field, term_id)` 去重计分；降序排位、同分保原 RRF 次序、0 分原样保留
4. [**推荐截断与 G3 / G2 正向提升评测**](#在线4-推荐截断与g3g2正向提升评测)：按 `N → K` 上限表只取正分前 K 条做单证据打分，计算高质量目标证据的平均正向排名提升 `G3 / G2`

---

## 一、离线阶段

### 离线1-证据结构化抽取与派生
- **为什么要离线抽四元组**：医学文献摘要和指南 chunk 往往前半段全是疾病背景、流行病学铺垫，核心结论只占两三句。纯 BM25 在整篇摘要上算词频，很容易把“顺带提了一嘴”的背景文章拱到前面。离线用 LLM 把原文提炼成结构化四元组，相当于先做一次「去噪提纯」，只留下真正可核对的核心主张，在线再拿去和检索式对焦。
- **抽取输入与约束**（对应 `extraction/tuples.py`）：
  - 输入：`标题 + 摘要`（文献）或 `标题 + 指南 chunk`（指南）。
  - 强约束：保持原文语言、不翻译、不补充推断；每个四元组只表达一项可独立核对的陈述，结构校验失败时带字段要求重试一次。
  - 四个字段定义：
    - `subject_entity`（主题实体，非空）：核心研究或评价对象，原文核心名词短语，同一对象保持名称一致；
    - `relation`（关系，非空）：连接主题实体与关联内容的简洁短语（作用、比较结果、要求等）；
    - `related_content`（关联内容，非空）：关系指向的指标、数值、药物、术式等，并列结果分条输出；
    - `applicable_conditions`（适用条件，可为空字符串）：原文明确给出的人群、场景、时间、对照等限定词，未说明留空。
- **主题实体派生**（对应 `extraction/entities.py`）：
  - `R2.1.1-K` 不再单独请求 LLM，直接遍历同一份 `QuadrupleRecord.quadruples`，按 `subject_entity` 首次出现顺序去重得到 `ThemeEntityRecord.theme_entities`。
- **三类来源的证据 ID 约定**：
  - `paper`（英文论文）：`pmid`（非空字符串）
  - `paper_cn`（中文文献）：`id`（非空字符串）
  - `guide`（临床指南）：复合对象 `GuideId(guide_id, chunk_id)`，两者均不可为空
- **空四元组也要保留记录**：即使某篇证据抽出的 `quadruples` 为空列表（对应 `theme_entities` 也为空），依然作为合法已处理记录落盘，后续必须写进 `evidence_ids.json`。

### 离线2-输入校验与短语规范化
- **构建前全量校验**（对应 `indexing/inputs.py`）：
  1. 严格逐行解析 `theme_entities/<source>.jsonl` 与 `quadruples/<source>.jsonl`；
  2. 核对每条记录的 `evidence_id` 类型与来源匹配（如 `guide` 必须为非空复合 ID），拒绝重复 ID；
  3. 检查两份文件的证据 ID 集合对称差为空（完全一一对齐）；
  4. 对每条证据重新跑一次 `extract_theme_entities(quadruple)`，核对 `theme_entities` 文件内容与四元组派生结果 100% 一致；
  5. 按 `evidence_sort_key` 对证据排序，固定构建输入顺序，避免文件行序变动导致 `term_id` 编号漂移。
- **短语规范化规则**（对应 `matching/ac_automaton.py` 的 `normalize_text`，**建库与查询 100% 复用同一函数**）：
  1. Unicode `NFKC` 规范化（统一全角/半角与兼容字符）；
  2. `casefold()` 大小写折叠（比 `lower()` 更彻底地处理拉丁字符大小写）；
  3. `" ".join(normalized.split())` 把所有连续空白折叠为单个空格并去首尾空白。
  - **刻意不做翻译或同义词改写**：本路线专门测「纯结构化词面信号」，方便后续和同一份抽取产物上的 Embedding 语义匹配路线（`R2.1.1-E / R2.1.2-E`）做干净对照。

### 离线3-ac自动机与外部关联表拆分设计
- **为什么用 AC 自动机**：候选池动辄抽出数千上万条短语，在线如果拿检索式逐个短语做 `in` 或正则扫描，复杂度是 $O(\text{词表规模} \times L)$ ；AC 自动机把所有去重短语编成一棵带失败跳转指针的 Trie，在线只需把长度为 $L$ 的检索式**从头到尾扫 1 遍（ $O(L)$ 线性时间）**，就能一次抓出全部重叠命中，把单题重排压在 1～3 ms。
- **核心数据结构拆分：AC 内部 vs 外部关联表**（对应 `indexing/builders.py`、`matching/ac_automaton.py`）：

  | 存储层 | 文件 / 对象 | 保存内容 | 职责边界 |
  | :--- | :--- | :--- | :--- |
  | **AC 自动机内部** | `automaton.pkl` (`Automaton(STORE_INTS)`) | `规范化短语 → 整数 term_id` | 只负责高速多模式字符串匹配，返回 `(end, term_id)` |
  | **外部关联表** | `terms.jsonl` (`list[TermRecord]`) | `term_id → (规范化短语, occurrences)` | 负责把 `term_id` 还原为 `evidence_id`、原文 `text`、字段名 `field` 和四元组下标 `quadruple_position` |

  - `term_id` 分配规则：收集全部非空规范化短语后按字典序 `sorted()` 排序，从 `1` 开始连续编号（`1, 2, ..., M`）。`term_id` **只在当前索引版本内有效**，不是跨来源统一的医学概念 ID。
  - 实体路线 `occurrences` 存 `EntityOccurrence(evidence_id, text)`（同一证据内按规范化实体去重，保留首次原文）；
  - 四元组路线 `occurrences` 存 `QuadrupleOccurrence(evidence_id, text, field, quadruple_position)`（`quadruple_position` 从 0 开始计数，保留每次字段出现）。

- **三个关键设计决策（为什么这样拆）**：
  1. **为什么跨证据、跨字段复用同一个 `term_id`？**
     - **内存与存储紧凑**：同一个高频医学词（如 `psoriasis`、`metformin`）可能出现在几十篇证据、多条四元组的多个字段里。在 `Automaton(STORE_INTS)` 里只存一个节点和一个 C 原生整型 ID，不用在自动机内部挂载庞大的 Python list 对象，构建快、序列化小。
     - **O(1) 反查且与查询档位 `N` 解耦**：因为 `term_id` 从 1 连续递增，在线命中 `term_id` 后直接用 `index.content.terms[term_id - 1]` 常数时间取回全部归属，再过滤到当前 Top-N 即可。同一份索引可以直接服务 `N = 50 / 100 / 200 / 500 / 800`，不需要按 `N` 建多份索引。
     - **跨字段共享词条不丢字段信息**：哪怕同一个短语在证据 A 里是 `subject_entity`、在证据 B 里是 `related_content`，AC 一次命中就同时把两处归属捞回来，后续计分再按 `(field, term_id)` 分别处理。
  2. **为什么四元组的 4 个字段拆成独立短语入索引，而不是拼成一句？**
     - 检索式通常是若干关键概念的组合，几乎不可能与 LLM 抽出的完整四元组逐字连续一致；拼成一句入 AC 会导致命中率骤降、信号退化。
     - 拆成 4 个独立短语（空字段跳过）入同一棵 Trie，既享受了离线 LLM 过滤摘要背景噪声的好处，又允许检索式分别命中主题实体、关系动作、关联结果或适用条件，每多命中一个独立字段就多累加 1 分。
  3. **为什么空四元组证据也必须记入 `evidence_ids.json`？**
     - 某篇摘要可能确实没有抽出任何有效四元组，在 `terms.jsonl` 里完全没有出现过它的 `evidence_id`。把所有已处理证据（含空结果）统一写入 `evidence_ids.json`，在线做 `require_coverage()` 时才能严格区分「已抽过但本来就是 0 短语」和「扩大 N 后忘了补抽漏建索引」，防止静默丢数据。

- **AC 构建细节**：
  - 逐条调用 `automaton.add_word(pattern.text, pattern.term_id)`，拒绝空串、未规范化串、重复短语或重复 `term_id`；
  - 词表非空时调用 `automaton.make_automaton()` 构建失败指针（空词表跳过，避免 `pyahocorasick` 空构建异常）；
  - `build_ms` 仅计时「关联表组装 + AC 构建」，不含文件读写。

### 离线4-版本化原子发布与加载校验
- **版本目录结构**（对应 `indexing/storage.py`）：
  ```
  data/keyword_indexes/<run-id>/<entities|quadruples>/<paper|paper_cn|guide>/
  ├── current.json                  # 仅存 {"index_id": "<32位hex>"}
  └── <index_id>/
      ├── automaton.pkl             # pyahocorasick 自动机（pickle HIGHEST_PROTOCOL）
      ├── terms.jsonl               # 外部短语关联表（按 term_id 1..M 顺序）
      ├── evidence_ids.json         # 已处理证据 ID 全集（含空四元组证据）
      └── manifest.json             # format_version、run_id、source、证据数、短语数、build_ms
  ```
- **防半成品发布机制**：
  - 每次重建生成全新 `uuid4().hex` 作为 `index_id`，创建全新子目录（`exist_ok=False`），依次写完 4 个文件后，**最后一步**才覆盖写父目录的 `current.json`。
  - 如果中途磁盘满、进程被杀或数据异常，旧版本目录和 `current.json` 完好无损，在线服务仍能正常加载上一版本。
- **加载时四重一致性校验**（`load_index()`）：
  1. 核对 `manifest.json` 里的 `index_id`、`collection_run_id`、`source` 与请求路径一致；
  2. 核对 `evidence_ids.json` 无重复、格式合法且数量等于 `manifest.indexed_evidence_count`；
  3. 逐行核对 `terms.jsonl`：`term_id` 从 1 严格连续、短语已规范化无重复、每条 `occurrence` 的 `evidence_id` 都在已处理集合内、原文规范化后等于该词条文本、归属类型（`EntityOccurrence` vs `QuadrupleOccurrence`）与当前路线一致；
  4. 核对 `automaton.kind == AHOCORASICK`（非空时），且 `automaton.pattern_ids()` 与 `terms.jsonl` 的 `{text: term_id}` 映射完全相等，杜绝自动机和关联表错配。

---

## 二、在线阶段

### 在线1-候选池截取与覆盖校验
- 入口 `run_keyword_match()`（对应 `matching/pipeline.py`）：输入采集批次 `run_id`、来源列表、路线列表、题数 `limit` 和候选档位 `top_n`。
- **前置校验（全部通过才开始匹配）**：
  1. 读取各来源冻结的 RRF 候选池，核对多来源的问题 ID 和题面顺序完全一致；
  2. 按原 RRF 次序截取每题前 `N` 条，若任一所选来源不足 `N` 条直接报错（注：后续多档位批量评测时规划调整为跳过不足档位并记录实际条数）；
  3. 加载对应 `(source, index_type)` 的当前索引，调用 `index.require_coverage(ids)` 逐条检查这 `N` 个具体证据 ID 是否都在 `evidence_ids.json` 中——不以“总条数够不够”蒙混过关，缺任何一条就报错，提示先补抽重建索引。

### 在线2-单遍线性扫描与中英文边界规则
- 对当前来源的检索式 `pool.query` 调用 `normalize_text(query)`，直接跑 `automaton.iter(text)` 做一次 $O(L)$ 扫描（对应 `matching/ac_automaton.py` 的 `find()`）。
- **区间还原**：`pyahocorasick` 的 `iter(text)` 返回 `(end, term_id)`，其中 `end` 是匹配子串的闭区间末尾索引。自动机初始化时预缓存了 `_lengths[term_id] = len(text)`，从而 $O(1)$ 算回左闭右开区间 `[start, end + 1)`，其中 `start = end + 1 - length`。
- **中英文边界处理差异（核心避坑点）**：
  - 定义英文词字符：`is_english_word_character(ch)` 判定 `ch.isascii() and (ch.isalnum() or ch == "_")`。
  - **英文端点强制查词边界**（`_has_word_boundaries`）：
    - 若命中短语的**首字符**是英文词字符，且 `start > 0`，则紧邻其左边的 `text[start - 1]` **不能**是英文词字符；
    - 若命中短语的**尾字符**是英文词字符，且 `end < len(text)`，则紧邻其右边的 `text[end]` **不能**是英文词字符。
    - 效果：拦截 `cat` 误中 `category`、`art` 误中 `heart`；同时因为汉字不是 ASCII 词字符，中英混排邻接（如「口服metformin治疗」）不会被误杀。
  - **中文保留子串与重叠命中**：
    - 汉字首尾均不触发英文词边界拦截，且 `automaton.iter()` 天然输出同一位置上的所有重叠匹配。
    - 效果：检索式里出现「重症脓疱型银屑病」时，无需在线分词即可同时命中词表里的「银屑病」和「脓疱型银屑病」，天然兼容带前置/后置修饰词的中文医学短语。

### 在线3-池内回填去重计分与排序
- **池内回填**（对应 `matching/keyword.py` 的 `match_candidates()`）：
  1. 将本次扫描命中的所有匹配按 `term_id` 去重（`matched_term_ids = {m.term_id for m in matches}`），避免同一短语在检索式里出现两次被重复查表；
  2. 遍历 `matched_term_ids`，用 `index.content.terms[term_id - 1]` 取出全部归属记录；
  3. 用当前问题前 `N` 条的 `selected_ids` 集合过滤，**只把属于当前 Top-N 池子的归属回填到对应证据**。
- **两条路线的去重计分规则**：
  - **实体路线（`R2.1.1-K`）**：每篇证据按命中到的不同 `term_id`（即不同规范化主题实体）去重计数，`match_score = 命中的不同实体数`，`matches` 保留 `term_id` 与首次出现的原文 `text`。
  - **四元组路线（`R2.1.2-K`）**：每篇证据按 **`(field, term_id)`**（等价于 `(field, 规范化字段值)`）分组去重计数：
    - 同一短语在同一证据的**同一字段**跨多条四元组出现，只计 **1 分**，但 `quadruple_positions` 完整记录它出现过的全部四元组下标（升序去重），`text` 保留首次出现原文；
    - 同一短语在同一证据的**不同字段**命中（例如既在 `subject_entity` 又在 `related_content`），按不同字段分别计分；
    - `match_score = 去重后的 (field, term_id) 组数`。
- **排序与零分保留**：
  - 在前 `N` 条内部按 `(-match_score, original_rank)` 稳定排序：**命中分降序，同分严格沿用原 RRF 名次**，重新赋予 `new_rank`（从 1 开始）。
  - **0 分证据绝不删除**：未命中任何短语的证据 `match_score = 0`、`matches = []`，排在所有正分证据之后并维持原 RRF 相对顺序，满足 `counts.matched + counts.zero_score == actual_candidate_count`。
  - `query_ms` 仅计时「检索式规范化 → AC 扫描 → 池内回填 → 计分排序」，不包含索引加载和文件读写。

### 在线4-推荐截断与g3g2正向提升评测
- **固定上限推荐表（`N → K`）**：
  - 评测时，对 AC 重排后的前 `N` 条，**只截取排在最前面的正分证据，最多取 `K` 条**作为实际推荐集合 $R$ （若正分不足 `K` 条，不用 0 分证据补位）：

  | 原 RRF 候选档位 N | AC 正分证据推荐上限 K |
  | ---: | ---: |
  | 50 | 20 |
  | 100 | 20 |
  | 200 | 40 |
  | 500 | 40 |
  | 800 | 60 |

- **按需单证据打分**：
  - 仅对实际进入推荐集合 $R$ 的证据调独立评测 LLM（`temperature = 0` + 严格 JSON Schema，输入原问题 + 三个标准字段 + 证据标题与摘要/chunk），输出 `quality_score`（0～3 分）和 `match_score`（0/1 目标文献标记）。
  - 同题同来源跨路线、跨档位命中的同一篇证据直接复用评测缓存，不预刷整个 Top-800。
- **质量分组与正向排名提升公式（`G3 / G2`）**：
  - 从实际推荐集合 $R$ 中挑出两组高质量目标证据：
    - $D_3$ ：`quality_score == 3` 且目标匹配为 `1` 的证据集合；
    - $D_2$ ：`quality_score == 2` 且目标匹配为 `1` 的证据集合。
    - （质量 0/1 分或目标匹配为 0 的证据不参与提升量计算。）
  - 对组内每篇证据 $i$ ，按原 RRF 名次 $r_i^{\text{RRF}}$ 与 AC 重排名次 $r_i^{\text{AC}}$ （均从 1 开始）算单篇正向提升量（不变或下降记 0，不扣分）：

    $`\displaystyle \Delta_i = \max\left(0, r_i^{\text{RRF}} - r_i^{\text{AC}}\right)`$

  - 各质量组的平均正向排名提升：

    $`\displaystyle G_s = \frac{1}{|D_s|} \sum_{i \in D_s} \Delta_i \quad (s \in \{2, 3\})`$

- **指标物理含义与边界**：
  - **物理含义**： $G_3$ 、 $G_2$ 分别表示「3 分 / 2 分高质量目标证据平均往前拱了多少个名次」。组内没有前移（ $\Delta_i = 0$ ）的证据也会计入分母 $|D_s|$ ，拉低均值；`K` 只限制推荐名额，不限制单篇提升幅度（例如原 RRF 第 11 名被 AC 顶到第 1 名，贡献 10 位提升）。
  - **边界说明**：某质量组无样本（ $|D_s| = 0$ ）时对应指标记为 `null`（无样本）；该指标聚焦衡量「把原本沉在后面的高质量证据往前捞」的正向能力，不代表全池排序的净收益，最终融合权重需结合多档位曲线再定。
  - **可追溯输出**：评测结果按 `entities`、`quadruples` 分别落盘，每行保留 `top_n`、`retained_count`、`G3`、`G2`，以及按原 RRF 顺序排列的 `original_evidence_ids` 和按 AC 排名排列的 `retained_evidence`（含每篇命中的去重 `term_ids`），便于直接回溯是哪些具体短语把高质量文献顶到了前面。
