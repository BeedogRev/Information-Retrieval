# SAG2 总流程

## 源码连接
https://github.com/Zleap-AI/SAG-Benchmark

## 0、执行总览（粗粒度索引）

**离线建库（零 LLM、零 Embedding）**
1. [**校验索引签名**](#离线1-校验索引签名)（命中缓存则复用，否则重建）
2. [**文档切分**](#离线2-文档切分)：文档 → Block → 句子 → Chunk（入 `chunks` 表）
3. [**分词与倒排入库**](#离线3-分词与倒排入库)：改良版 `jieba` 分词 + 去停用词 → 写入 SQLite FTS5 建倒排索引（`chunk_fts` 表）
4. [**预计算全局数据**](#离线4-预计算全局数据)：`aliases`、`body` DF、`title_phrases`、离线平滑 `diversity_idf`
5. [**查询引擎热身**](#离线5-查询引擎热身)：开启 2GB `mmap`、编译别名正则、加载自研 C 语言 BM25 扩展

**在线检索（默认最多 3 轮评分 = Hop 0 + Hop 1 + Hop 2）**
> 贯穿三跳的三个全局状态：
> - `seen`：已召回并送 Jev 评过的 `chunk_id` 集合，后续 BM25 扩展召回直接排除（避免重复捞旧段落）
> - `latest`：全局评分账本（`chunk_id → 最新 Jev 评分与 Chunk 信息`），每轮重评后覆写为最新分，用于 Hop 2 历史高分补位与最终全局排序
> - `frontier`：已当过桥接词提取种子的 `chunk_id` 集合，后续选新种子时跳过（防原地打转）

1. [**Query 预处理**](#在线1-查询预处理)：重音别名保守修复 → 改良版 `jieba` 分词去重（前 80 词）→ 拼 FTS5 `OR` 表达式
2. [**Hop 0 初始召回**](#在线2-hop0初始召回)：BM25 召回原始 Top-100（长查询可选 WAND 剪枝），记平局分并锁定前 5 个保护锚点
3. [**Hop 0 初评 & 选第 1 批种子**](#在线3-hop0初评与选种)：无上下文送 Jev 打分 → 更新 `seen` 与 `latest` → 排前 10 作为第 1 批种子（`frontier`）
4. [**Hop 1 词项激活**](#在线4-hop1词项激活)：从 10 个种子正文切句提取候选词（多词名称短语 + 普通词），保留完整句算句级原问题关联度；仅在候选词打分时跳过原问题已有词与 `df=0` 词，按 4 因子跨种子累加 → 截 Top-20 桥接词
5. [**Hop 1 词项扩展召回**](#在线5-hop1词项扩展召回)：0 命中词两级词表修复 → 20 个词各自独立跑 BM25（排除 `seen`）→ 轮询交错合并凑满 100 个新候选
6. [**Hop 1 带上下文重评 & 选第 2 批种子**](#在线6-hop1重评与选种)：`5 锚点 + 10 老种子 + 100 新候选` 送 Jev（上下文为 `10 老种子 + 前 10 新候选`）→ 更新 `seen` 与 `latest` → 跳过老种子顺延取前 10 新种子
7. [**Hop 2 二次扩展召回**](#在线7-hop2二次扩展召回)：拿 Hop 1 的 10 个新种子重复「提 Top-20 词 → 修复 → 20 路 BM25 → 交错合并出 100 个新候选」
8. [**Hop 2 收口全局终审**](#在线8-hop2收口终审)：待打分池收口为 `5 锚点 + 20 累计种子 + 历史高分补位 + 本轮新候选前 20`（≤125），上下文覆盖为 `Hop 1 Top-10` → 送 Jev 终审打分并截取 Top-100
9. [**本地 DPP 轻排 & 输出**](#在线9-本地dpp重排与输出)：仅对 Top-10 内部做本地 DPP 去重重排 → 拼回第 11～100 名返回（下游按源文档去重按需截取）

---

## 一、离线阶段

### 离线1-校验索引签名
- 校验新构建索引签名 ---> 查 `metadata` 表核对版本，一致则直接复用已有 `.sqlite`，否则重建索引

### 离线2-文档切分
- 文档 → Block（结构块） → 句子（最小单元） → Chunk（最终分块）
  - 切 Block
    - 普通纯文本或代码文件：整篇作为 Block
    - Markdown 文档：逐行扫描，通过代码行围栏和标题行符号等结构边界，切出 Block
  - 切句子
    - 代码类文档，直接按换行符切
    - 自然语言文本类，按句末标点切
  - 组合 Chunk
    - 按固定上限组装句子为 chunk
  - 核心输出：id (chunk_id)、title、heading(各级标题路径)、content(chunk)
    - 切块边界：不同 heading 路径下正文绝不会混进同一个 Chunk，也不跨章节做重叠
    - 检索加权：在 FTS5 里单独占一列，BM25 TF 词频权重计算， title 和 heading 是 content 2 倍（title : heading : body = 2 : 2 : 1）
    - 辅助模型判断：在线给决策模型（Jev）打分时，连同标题一起作为 candidate_heading 传进去，帮模型知道出自哪个章节
### 离线3-分词与倒排入库
- 分词
  - NFKC 规范化以及全部转小写
  - jieba 变种分词器，优化了英文分词任务能力
  - 过滤纯标点符号和中英文停用词（STOPWORDS）
  - 词元列表以单个空格拼接为字符串，放进 SQLite chunk_fts 虚拟表
    - 标题分词结果 → chunk_fts.title
    - 章节路径分词结果 → chunk_fts.heading
    - 分块正文分词结果 → chunk_fts.body
  - FTS5 接受词串并记录三要素（倒排表 + 词位置 + 列长）
### 离线4-预计算全局数据
- 计算一些全局数据
    - aliases（拉丁重音别名映射）：把标题去掉重音符作为键，仅无歧义时收录，供下面编译成正则做在线别名修复
    - DF: df(t)=在 chunk_fts.body 列中出现过词项 t 的 Chunk 数量，Chunk 级
    - 总 chunk 数和总文档数
    - title 词数 >= 2 的，用于兜底当专有名词搜不到的情况做最长匹配子串
    - 离线平滑 IDF，文档级别，仅在本地 DPP 多样性重排使用
      - 遍历每篇源文档的正文（不含 title），用正则切出小写字母/汉字/数字词（不去停用词）并按单篇文档去重计数
      - 算 "词 --> 源文档" 粒度 DF

        $`\displaystyle \mathrm{IDF}_{\text{div}}(t) = \log\left(\frac{1 + D}{1 + \mathrm{df}_{\text{doc}}(t)}\right) + 1`$

      - $D$ 是全库总源文档数。 $\mathrm{df}_{\text{doc}}(t)$ 是源文档级

### 离线5-查询引擎热身
- 开启 SQLite 2GB 内存映射，把 .sqlite 索引文件映射到内存
  - 把 aliases 编译成正则表达式，属于关键词匹配质量层面的预处理优化
  - 加载自研 C 语言 BM25 扩展。SQLite FTS5 自带 bm25() 打分函数，但遇到三个问题：
    - 原生 bm25() 每次查询把表达式里所有词 IDF 重新查全库算一遍
    - 末尾的过滤词 AND `t_1` 会被重复算分（不准）
    - 拿不到逐个词 IDF，长查询剪枝没有依据

## 二、在线阶段

### 在线1-查询预处理
- Query 预处理
  - 重音别名保守修复: 用初始化好的 aliases 正则扫 Query，对疑似漏写重音符的名字（如 Zurich）先查索引
    - 原词 zurich 直接能搜到，继续后续
    - 原词 0 命中 && 对应别名 zürich 命中时，替换为别名
  - NFKC 规范化 + 小写 + 变种 jieba 分词器 + 去重 + 截断前 80 个词
  - 拼成 FTS5 OR 表达式: 每个词包双引号，用 OR 连起来。例如 "erik" OR "hort" OR "birthplace" OR "county"
### 在线2-hop0初始召回
- Hop0 初始词法检索
  - 查缓存 & 算统计量: 先查缓存，没有命中就算**全库平均文档长 avgdl** 以及 **OR 表达式里每个词的 IDF**
    - O(1) 读 FTS5 维护的全局计数器，得：

      $`\displaystyle \text{avgdl} = \frac{\text{全表所有 Chunk 的 title + heading + body 总词元数}}{\text{全表总 Chunk 数}}`$

    - 算每个词项的 Chunk 级 IDF，直接扫 FTS5 倒排表计算该词在 title/heading/body 三列任意命中的 chunk 数量之和 n

      $`\displaystyle \mathrm{IDF} = \max\left(10^{-6}, \ln\left(\frac{N - n_{\text{hit}} + 0.5}{n_{\text{hit}} + 0.5}\right)\right)`$

    - 将 avgdl 与各词 IDF 打包缓存在内存
- 长查询安全剪枝（WAND 加速，可选触发）
- 计算 BM25 得分，对其中的 TF 进行加权计算，在 chunk_fts 上按 title : heading : body = 2 : 2 : 1

  $`\displaystyle \text{BM25}(d) = \sum_{i=1}^{m} \mathrm{IDF}_i \times \frac{f_i \cdot (k_1 + 1)}{f_i + k_1 \cdot \left(1 - b + b \cdot \frac{D}{\text{avgdl}}\right)}`$

  - 固定超参： $k_1 = 1.2$ ， $b = 0.75$ 。
  - $m$ ：查询表达式中参与打分的词项/短语个数（跳过末尾过滤词 `AND t`）。
  - $f_i$ （列加权词频 TF）：词项 $i$ 在当前 Chunk $d$ 三列中出现次数的加权和：

    $`\displaystyle f_i = 2 \cdot \text{tf}_{\text{title}}(i, d) + 2 \cdot \text{tf}_{\text{heading}}(i, d) + 1 \cdot \text{tf}_{\text{body}}(i, d)`$

  - $\mathrm{IDF}_i$ （Chunk 级逆文档频率）：

    $`\displaystyle \mathrm{IDF}_i = \max\left(10^{-6}, \ln\left(\frac{N - n_{\text{hit}}(i) + 0.5}{n_{\text{hit}}(i) + 0.5}\right)\right)`$

    其中 $N$ 为全库总 Chunk 数， $n_{\text{hit}}(i)$ 为三列任意命中词项 $i$ 的 Chunk 行数（按行去重）。
  - $D$ ：当前 Chunk $d$ 在 `title + heading + body` 三列的总词元数。
  - $\text{avgdl}$ ：全库平均每个 Chunk 三列的词元数。
- 取 top100 进入候选池，并取三个列字段内容
- 记平局备用分 + 锁定 5 个锚点
  - 按初始 BM25 名次，记首次检索倒数排名分 `fusion_score` $= \frac{1}{61 + \text{rank}}$ （`rank` 从 0 计数），作为后续打分平局后的判断分数
  - 锁定 BM25 前 5 个 Chunk，后续每轮都保送进评审池，防止多跳跑偏

    - 待 Jev 打分池（pool） = protected（Hop 0 BM25 前 5 锚点） + carried（历史高分种子） + candidates（本轮新召回候选）
    - 共享上下文（state 里的 evidence） = carried（历史高分种子） + 本轮待候选的前 10 个

### 在线3-hop0初评与选种
- 决策模型打分& 选 Top-10 种子
  - state + 100 道独立决策
    - original_question：用户的原始问题
    - previously_retrieved_evidence：已保留证据——Hop 0 空列表 []，会动态增减。
    - questions: 本轮候选的 top100 + previously_retrieved_evidence + 5 个保护锚点

    ```
    {
    "model": "jev-1.14",
    "state": {
        "original_question": "原始问题",
        "previously_retrieved_evidence": []   // Hop 0 为空；Hop 1/2 放入对应上下文
      },
    "questions": {
        "candidate_{chunk_id}": {
        "type": "noul",
        "instructions": {
            "question": "答案链必要证据判断指令（仅看候选自身，不把上下文事实归因给候选，纯主题关联/背景不算）",
            "candidate_title": "文档标题",
            "candidate_heading": "章节路径（非空时携带）",
            "candidate_passage": "Chunk 正文"
        },
        "criteria": { "true": "正向标准", "false": "负向标准" }
        }
      }
    }
    ```

    - 整批累加 > 64,000 tokens 切分新 batch
    - JEV 返回每个候选为 true 连续概率分 jev_score
    - 更新 `seen`（已看过集合）：把本轮评过的 100 个 `chunk_id` 加入 `seen`，后续 Hop 1/2 的词法扩展召回会排除它们，只捞全新段落
    - 更新全局账本 `latest`（`chunk_id → 最新评分与 Chunk`）：记录每个 Chunk 的最新 `jev_score`（后续被重评会直接覆写更新），供 Hop 2 历史高分补位及最终排名使用
    - 按 jev_score 降序，分数相同的按首次词法检索的 fusion_score 降序排
    - 得到 top 10 种子并记录进 `frontier`（已当过种子的 `chunk_id` 集合），之后不再作为种子

### 在线4-hop1词项激活
- Hop1 词项激活，从 top10 种子提取 top20 桥接词
  - 遍历 10 个正文 content，按标点/换行切句，每句提取两类词项。这里和之前 chunk_fts 区别：
    1. chunk_fts 丢了大小写，需要框出大写专有名词
    2. chunk_fts 丢了句子边界，这里需要判断句级原问题关联度
  - 多词名称短语（name_phrase）：先正则 NAMES 匹配连续 2 个及以上首字母大写词（同时保留原始大小写 name），再送入改良版 jieba 进行 NFKC、小写等分词流程，并用空格拼为 1 个整体短语
  - 普通词元（word）：上面匹配到的多词名称短语替换为空格，剩余文本送入改良版 jieba 切出普通词元
  - 两类词的关系与拆分原因（单句内互斥互补，同一词位不会既算短语又被拆成散词）：
    1. 保护多词实体完整性：进 FTS5 时包双引号做连续短语匹配（如 `"persian gulf"`），避免拆散后引入大量无关噪音
    2. 查 DF 方式不同：普通词直接读离线预存的 `body` DF；多词短语需在线临时补查 FTS5 `body` 列的短语 DF
    3. 后续 0 命中修复策略不同：`name_phrase` 保留原始大小写 `name` 供别名正则锚定，且 0 命中时独享「最长标题子串兜底」修复（普通词不走此步）

- 将该 Chunk 内所有句子的词摊开，计算每个词在该 chunk 之内的局部词频 TF（包括多词名称短语和普通词元）
- 补查 DF，对新抽出的多词名称短语补全局 chunk 级别的 DF
- 每个种子（本质还是chunk）内打分：
  - 先算句级原问题关联度 $g_q(t, d)$ （此时未过滤旧词，用完整原句与原问题求交集，旧词充当定位灯塔，判断词项 t 所在的句子和原问题有多贴合）
    - 把未挖掉多词名称短语的完整句子 jieba 得到的词集，将原始问题词集的交集词项 IDF 进行累加
    - 若 t 出现在该 Chunk 的多句话中，该 t 统一为这个累加值的最大值

      $`\displaystyle g_q(t, d) = \max_{u \in \text{含 } t \text{ 的句子}} \sum_{v \in \mathrm{tok}(u) \cap \mathrm{tok}(q)} I(v)`$

    - 句子级，该句子内所有词项共用同一个值

  - 再算种子权重 $w(d)$ （区间 $[0.5, 1.0]$ ，全 0 时取 0.5）：

    $`\displaystyle w(d) = 0.5 + 0.5 \times \frac{\text{jevScore}(d)}{\max \text{jevScore}}`$

    - Chunk 级，该 Chunk 内所有词项共用同一个值

  - 逐词过滤：遍历该 Chunk 内的每个词项 t，过滤掉原问题里已经有的词（含完全由原问题旧词拼成的短语）或 df(t) == 0 的词（保证最终 Top-20 全是原问题里没有的新线索）

  - 对通过过滤的新词计算词频增益与正文级 IDF：
    - 局部词频增益： $1 + \ln \mathrm{tf}(t, d)$ ，Chunk 级
    - 正文级 BM25 IDF（词项 × 全库 Chunk 级 · 仅 body 单列）：

      $`\displaystyle I(t) = \ln\left(1 + \frac{N - \mathrm{df}(t) + 0.5}{\mathrm{df}(t) + 0.5}\right) \quad (N \text{ 为全库总 Chunk 数})`$

      (注：这是全项目 3 套 IDF 中用于正文激活的，既区别于离线源文档级平滑 IDF diversity_idf，也区别于 sag_stats 的三列检索原生 BM25 IDF)

    | 对比项       | ① 离线平滑 IDF (diversity_idf)                   | ② 检索原生 BM25 IDF (sag_stats)                                        | ③ 正文激活 BM25 IDF ($I(t)$)                        |
    | :----------- | :----------------------------------------------- | :--------------------------------------------------------------------- | :-------------------------------------------------- |
    | **公式**     | $\ln\left(\frac{1 + D}{1 + df_{doc}}\right) + 1$ | $\max\left(10^{-6}, \ln\frac{N - n_{hit} + 0.5}{n_{hit} + 0.5}\right)$ | $\ln\left(1 + \frac{N - df + 0.5}{df + 0.5}\right)$ |
    | **统计粒度** | 源文档（篇）级（基数 $D$ = 总源文档数）          | Chunk 级（基数 $N$ = 总 Chunk 数）                                     | Chunk 级（基数 $N$ = 总 Chunk 数）                  |
    | **统计范围** | 仅源文档正文 text（不含 title）                  | title + heading + body 三列并集                                        | 仅 body 单列                                        |
    | **分词方式** | 简单正则 diversity_tokens（不去停用词）          | 改良版 jieba（经 FTS5）                                                | 改良版 jieba（经 FTS5）                             |
    | **用途**     | 最终 Top-10 本地 DPP 重排                        | sag_bm25 检索打分 & WAND 剪枝                                          | Hop 1/2 词项激活（挑 Top-20 桥接词）                |

- 算综合分 --> 跨种子去重取最大 --> 排序截 top20
  - 算单个种子里的词项综合分

    $`\displaystyle \text{score}(t, d) = (1 + \ln \mathrm{tf}(t, d)) \cdot I(t) \cdot (1 + g_q(t, d)) \cdot w(d)`$

  - 跨种子合并，某个词如果多个种子有得分，取得分最大值

- 排序与截断
  - 10 个种子的词项得分计算完之后，对候选词排序:
    - 按 score 降序
    - score 相同，就按 Unicode 字典序 升序
  - 截取前 20 个词项返回，作为本轮的桥接扩展词

### 在线5-hop1词项扩展召回
- Hop1 词项扩展
  - 词项落地修复，逐个检查 top20 桥接词在 "JEV 未看过的 Chunk" 能不能搜到，搜到了放行，搜不到的两级词表兜底修复
    - 做 0 命中检查，对每个词项 t，查 chunk_fts 全三列，且没送过 JEV 的，如果至少有一条，保留原词
    - 0 命中进入两种修复
    - 修复1：重音别名修复
      - 该词项如果有名词名称就用 name，普通词就直接用 term
      - 上一步拿的词去匹配 aliases 正则，再校验 chunk_fts 三列确认命中
    - 修复2：最长标题子串兜底，仅为名词名称短语且修复 1 后仍为命中
      - 把多词短语按空格，拆成词项数组，例如 ["president", "barack", "obama"]，滑动窗口枚举数组里面，所有词数 >= 2 的连续子切片，如 ("president", "barack")、("barack", "obama")
      - 最长子串匹配任务，离线预存的 title_phrases 中匹配子切片，取词数最长的那个（同长取字典序最小）
  - 校验 + 替换
    - 确认该最长子串在 chunk_fts 全三列里确实有命中
    - 将原词替换为最长子串词组
- Hop1 桥接词召回
  - 把修复后的 20 个词，逐个包一层双引号，并用 OR 连接，再 OR 上 Hop0 的原始表达式，如 ranking = "persian gulf" OR "kuwait" OR ... OR "t20" OR ("region" OR "battle" OR "qurah" OR ...)
  - 多词名称短语也包在双引号里（如 "persian gulf"），FTS5 利用倒排表的词位置， persian 和 gulf 位置连续时才算命中
  - 用 ranking 计算并缓存 BM25 统计量
    - FTS5 拆解 ranking 的全部短语项，拆成 nPhrase 个双引号短语项，如20个扩展词 + 5 个原问题词 = 25 项
    - 算两个值，一个全表 avgdl，一个 BM25 IDF
      - （avgdl 公式上面有，不重复写了）
      - 遍历每个词，计算第 i 个词语在三列任意命中的 chunk 数 $n_{\text{hit}}$ ，代入：

        $`\displaystyle \mathrm{IDF} = \max\left(10^{-6}, \ln\left(\frac{N - n_{\text{hit}} + 0.5}{n_{\text{hit}} + 0.5}\right)\right)`$

      - 打包缓存，下面 20 次查询时用到的这两个值使用缓存
  - 20 个桥接词各自独立跑一次 BM25 检索（排除 `seen`，即 Hop 0 已评过的 100 个 Chunk；按 `ranking` 统一口径打分），每个词各取前 100 个 Chunk，得到 20 份独立列表
  - 按照桥接词优先级顺序，依次拿 20 份列表的第一名、然后 20 份列表的第二名......按 chunk_id 去重，凑满 100 个为止，并按顺序记上后续打分使用的平局分：`fusion_score` $= \frac{1}{61 + \text{rank}}$
### 在线6-hop1重评与选种
- 送 Jev 重评 + 选 hop2 种子
    - 「10 个老种子 + 前 10 个新候选」作为上下文参考，「Hop 0 的 5 个 BM25 锚点 + Hop 0 的 10 个老种子 + Hop 1 刚凑出的 100 个新候选」 进行打分
  - 按新分排序后，跳过 Hop 0 那 10 个已当过种子的老段落，取打分最高的 10 个全新 chunk 作为 Hop2 种子
  - 更新全局 jev_score 分数账本 latest

### 在线7-hop2二次扩展召回
- 与 Hop1 一样的提词 + 召回
  - 拿 Hop 1 刚选出的 10 个全新种子，再跑一遍：提 Top-20 桥接词 → 0 命中两级修复 → 20 路独立 BM25 检索（排除已看过的约 200 个 seen）→ 轮询交错合并出最多 100 个全新候选 Chunk

### 在线8-hop2收口终审
- Hop2 收口策略
  - 构造待打分池 「5 锚点 + 20 累计种子 + Hop 0/1 其余历史高分段落补位 + Hop 2 新候选前 20 个」，最多 125 个
    - Hop 2 新候选前 20 个: 轮询 20 个桥接词各自 BM25 召回的第 1 名（有重复等问题，就顺延取第 2 名）
    - Hop 0/1 其余历史高分段落补位（最多 80 个）: 从全局账本 latest 中按 jev_score 降序跳过已入选的 5 锚点与 20 种子，顺延补满剩余空位

  - 共享上下文 state：直接覆盖为 Hop1 排名的第 1 ～ 10 名
  - 得到打分池的 jev_score，返回的 100 个 chunk 分为两部分
    - final[:10] 本地 DPP，10 个进行内部重排
    - final[10:] 原封不动拼接回去
### 在线9-本地dpp重排与输出
- **定位与作用**：DPP（Determinantal Point Process，行列式点过程）是一种**零模型开销的本地多样性 Rerank**（< 1ms，仅对 Top-10 内部重排，不换人、第 1 名永远不动）
  - **为什么需要**：Jev 是单点独立打分（Pointwise），多跳场景下容易把讲「第 1 跳」的几篇雷同段落全排在 Top-3，把讲「第 2 跳」的关键段落挤出前排；DPP 把重复段落往后压、把互补的多跳证据往前顶，提升 Top-2 ~ Top-5 的完整证据链覆盖率

- **第 1 步：前 10 个 Chunk 转成单位 TF-IDF 词向量 & 填两两缓存表**
  - 对每个 Chunk 正文 `content` 用简单正则 `diversity_tokens`（小写字母/汉字/数字，不走改良版 jieba，不去停用词）统计词频 `tf`
  - 结合离线预存的 `diversity_idf`（文档级平滑 IDF，越罕见越关键的词权重越高）逐词算权重： $(1 + \ln \text{tf}) \times \mathrm{IDF}_{\text{div}}(\text{词})$
  - 对该 Chunk 内所有词权重做 L2 归一化，得到单位向量 `{词: 归一化权重}`：
    - 例：Chunk 0（ $v_0$ ）：`{"battle": 0.6, "qurah": 0.8}`；Chunk 1（ $v_1$ ）：`{"battle": 0.6, "qurah": 0.7, "naval": 0.39}`
  - 10 个 Chunk 两两配对，把共有词权重相乘再相加算出余弦相似度 $\cos(v_i, v_j)$ ：

    $`\displaystyle \cos(v_0, v_1) = \underbrace{0.6 \times 0.6}_{\text{battle}} + \underbrace{0.8 \times 0.7}_{\text{qurah}} + \underbrace{0 \times 0.39}_{\text{naval}} = \mathbf{0.92}`$

  - 再乘上两篇各自的 `jev_score`，预先填入 $10 \times 10$ 对称表（本质只是提前算好的“两两点积缓存表”，后续循环直接查表，无需矩阵求逆或特征分解）：

    $`\displaystyle \text{kernel}[i][j] = \text{jevScore}_i \times \text{jevScore}_j \times \cos(v_i, v_j)`$

- **第 2 步：循环 10 轮「挑剩余含金量最大 → 移出冠军 → 给剩余候选扣重复」**
  - **初始含金量**：每篇初始剩余价值取对角线 `residuals[i] = jevScore_i²`（初始 10 篇都在剩余候选池中）
  - **第 1 轮**：从 10 篇里选 `residuals` 最大的当第 1 名 `winner_0`（必为原 Jev 第 1 名）并**移出候选池（不再参选）**，然后对**剩下的 9 篇**各算出跟 `winner_0` 重叠的投影底边 $p_{i,0}$ ，再用勾股定理把 $p_{i,0}^2$ 扣掉（斜边² − 底边² = 垂直边²，即不重复的新干货）：

    $`\displaystyle p_{i,0} = \text{jevScore}_i \times \cos(\text{winner}_0, i)`$

    $`\displaystyle \text{新 residuals}[i] = \text{旧 residuals}[i] - p_{i,0}^2 = \text{jevScore}_i^2 \cdot \left(1 - \cos^2(\text{winner}_0, i)\right)`$

    *(注：代码里写成 `kernel[winner_0][i] / √residuals[winner_0]`，就是为了把 `kernel` 里多乘进去的冠军分数约掉，与上式完全等价。)*

  - **第 2 ～ 10 轮（不断更新剩余候选的“剩余价值分”）**：
    - 每轮从**尚未选中的剩余候选池**（9 篇、8 篇……）里，直接挑**当前剩余价值分（`residuals`）最高**的当本轮冠军 `winner_k`，并移出候选池；
    - 接着更新池子里其余每篇候选 $i$ 的剩余价值分：算出它和这位新冠军之间**尚未扣过的新重复量**（从两篇总重叠里减掉前几轮已经扣过的部分，避免同一块重复内容被扣两次），把它的平方再从 `residuals[i]` 里扣掉：

      $`\displaystyle \text{新重复量 } p_{i,k} = \frac{\text{jevScore}_{\text{winner}_k} \times \text{jevScore}_i \times \cos(\text{winner}_k, i) - \text{前几轮已扣重叠}}{\sqrt{\text{冠军当前剩余价值 } \text{residuals}[\text{winner}_k]}}`$

      $`\displaystyle \text{更新剩余价值分：新 residuals}[i] = \text{旧 residuals}[i] - p_{i,k}^2`$

    - 剩余候选带着更新后的剩余价值分进入下一轮，重复直到 10 篇全部排完

- **直观数值例子（3 篇简化版）**
  - 假设 Jev 打分：A = `0.90`（初始含金量 `0.81`）、B = `0.85`（`0.72`，与 A 相似度 `0.95`）、C = `0.80`（`0.64`，与 A 相似度 `0.10`）
  - 第 1 轮选 A 为第 1 名 $\to$ 扣重复后：B 暴跌为 `0.72 × (1 - 0.95²) ≈ 0.07`，C 几乎不掉血 `0.64 × (1 - 0.10²) ≈ 0.63`
  - 第 2 轮 C（`0.63`）反超 B（`0.07`）当第 2 名，最终输出顺序从 `[A, B, C]` 重排为 `[A, C, B]`

- **第 3 步：拼回输出**
  - 重排后的前 10 名拼回原封不动的第 11～100 名，返回完整 Top-100（下游评测时再按 `source_id` 去重映射回唯一源文档/源段落，按需截取 Top-k）
