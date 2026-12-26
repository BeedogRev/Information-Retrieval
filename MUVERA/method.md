# MUVERA（FDE 多向量转单向量召回）总流程

- 源码（官方 FDE 编码组件）：https://github.com/google/graph-mining/tree/main/sketching/point_cloud
- 论文：[MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings (NeurIPS 2024)](https://arxiv.org/abs/2405.19504)

## 0、执行总览（粗粒度索引）

> 核心思想：ColBERT 的 MaxSim（Chamfer 相似度）是「先逐 token 取 max、再求和」的非线性打分，无法直接拆成两个固定维向量的内积，也就没法直接套用 HNSW / DiskANN 等成熟单向量 ANN。MUVERA 通过 **FDE（Fixed Dimensional Encoding，固定维编码）**，用「SimHash 随机分桶 + 非对称聚合 + 随机 $\pm 1$ 降维 + 多次重复拼接」把一组变长的 token 向量压成 **1 个固定维度的大向量**，让单向量内积近似原始 MaxSim，把多向量召回改写成「**1 次单向量 ANN 粗召回 + 1 轮原始 MaxSim 精排**」。

**离线建库（数据无关的随机编码，无需训练）**
1. [**问题本质与 FDE 核心直觉**](#离线1-问题本质与fde核心直觉)：为什么 MaxSim 无法直接用单向量 ANN，以及分桶如何把 `sum-of-max` 近似成一次线性内积
2. [**生成随机分桶与投影参数**](#离线2-生成随机分桶与投影参数)：准备 $R_{\text{reps}}$ 组独立的 SimHash 随机高斯超平面（切出 $B = 2^{k_{\text{sim}}}$ 个桶）和随机 $\pm 1$ 降维矩阵
3. [**文档侧分桶、取质心与空桶填充**](#离线3-文档侧分桶取质心与空桶填充)：文档 token 落桶后桶内取均值（质心），空桶用汉明距离最近的文档 token 兜底填充
4. [**非对称设计的深层原因与手算验证**](#离线4-非对称设计的深层原因与手算验证)：用 2 桶 / 3 token 手算拆解「文档取均值 + 补空桶、Query 求和 + 不补空桶」缺一不可的原因
5. [**随机降维、重复拼接与 PQ 压缩入库**](#离线5-随机降维重复拼接与pq压缩入库)：每桶经随机 $\pm 1$ 压到 $d_{\text{proj}}$ 维，拼 $R_{\text{reps}}$ 组得 10,240 维文档 FDE，经 PQ-256-8 压 32 倍写入单向量 ANN（原始 token 向量另存供精排）

**在线检索（1 次单向量 ANN + 原始 MaxSim 精排）**
1. [**Query 侧非对称 FDE 编码**](#在线1-query侧非对称fde编码)：用同一套随机参数把 query token 分桶，**桶内求和、且不补空桶**，投影拼接成 1 个同维 query FDE
2. [**单向量内积 ANN 粗召回**](#在线2-单向量内积ann粗召回)：拿 1 个 query FDE 在单向量 ANN 里只查 1 次，按内积取 Top-N 候选
3. [**原始 MaxSim 精排**](#在线3-原始maxsim精排)：读回 Top-N 候选的原始 token 向量，算精确 MaxSim 重排返回 Top-K

**对比与边界**
- [**与 PLAID 的对比及工程边界**](#补充-与plaid的对比及工程边界)：机制差异、BEIR / MS MARCO 实测表现、效率上限与双份存储代价

---

## 一、离线阶段

### 离线1-问题本质与fde核心直觉
- **多向量打分的非线性难题**：ColBERT 类模型把 query 表示为集合 $Q = \{q_1, \dots, q_{|Q|}\}$ ，文档表示为集合 $P = \{p_1, \dots, p_{|P|}\}$ （每个向量通常 L2 归一化， $d = 128$ ），相关性用 MaxSim（数学上即 Chamfer 相似度）：

  $`\displaystyle \mathrm{Chamfer}(Q, P) = \sum_{q \in Q} \max_{p \in P} \langle q, p \rangle`$

  - 难点不在求和，而在里面的 $\max_{p \in P}$ ：每个 query token $q$ 都要动态挑选文档里和它最像的那个 $p^*(q)$ ，挑谁同时取决于 $Q$ 和 $P$ 双方（后期交互），所以 $\mathrm{Chamfer}(Q, P)$ 是非线性的，没法直接写成 $\langle f(Q), g(P) \rangle$ 塞进 HNSW / DiskANN。
  - **为什么不能直接均值池化**：如果把整篇文档和整条 query 各自求平均再做内积，算出来的是所有 query-doc token 两两点积的均值：

    $`\displaystyle \left\langle \sum_{q \in Q} q, \frac{1}{|P|} \sum_{p \in P} p \right\rangle = \frac{1}{|P|} \sum_{q \in Q} \sum_{p \in P} \langle q, p \rangle`$

    一篇文档有上百个 token，真正和某一个 query 词匹配的往往只有 1～2 个，直接平均会被大量无关词稀释掉，完全不是 MaxSim。
- **FDE 的核心抽象（把「全局取 max」变成「局部按桶对齐」）**：
  - 换个思路：如果能把向量空间 $\mathbb{R}^d$ 切成很多足够细的小区域（桶），使得每个 query token $q$ 和它在文档里最像的那个 token $p^*(q)$ 大概率掉进同一个桶 $k$ ，且这个小桶里几乎没有其他无关的文档 token——那么「先在整篇文档里找 max 再对 $q$ 求和」，就会自动等价于「按桶号对齐、逐桶做点积再相加」：

    $`\displaystyle \mathrm{Chamfer}(Q, P) = \sum_{q \in Q} \max_{p \in P} \langle q, p \rangle \approx \sum_{k=0}^{B-1} \langle \vec{q}_{(k)}, \vec{p}_{(k)} \rangle = \langle \vec{q}_{\text{FDE}}, \vec{p}_{\text{FDE}} \rangle`$

  - 一旦拆成按桶号拼接的两个大向量，非线性 $\max$ 就被编码进了「空间分桶」这个数据无关的映射里，检索时只需要做一次标准单向量内积。

### 离线2-生成随机分桶与投影参数
- MUVERA 的编码完全**数据无关（data-oblivious）**，不需要像 ColBERTv2 / PLAID 那样先在全库上跑 k-means 训练质心，只要用固定随机种子生成 $R_{\text{reps}}$ 组独立参数即可。
- **SimHash 随机超平面分桶的几何意义**：
  - 每组独立采样 $k_{\text{sim}}$ 个标准高斯随机向量 $g_1, \dots, g_{k_{\text{sim}}} \sim \mathcal{N}(0, I_d)$ ，每个 $g_j$ 定义一个过原点的随机超平面，把 $\mathbb{R}^d$ 切成 $B = 2^{k_{\text{sim}}}$ 个锥形区域（桶）：

    $`\displaystyle \varphi(x) = \left(\mathbb{I}(\langle g_1, x \rangle > 0), \dots, \mathbb{I}(\langle g_{k_{\text{sim}}}, x \rangle > 0)\right) \in \{0, 1\}^{k_{\text{sim}}}`$

  - 把这 $k_{\text{sim}}$ 位二进制串转成整数，就是向量 $x$ 落入的桶编号 $k \in \{0, \dots, B - 1\}$ 。
  - **几何性质**：对任意两个单位向量 $q, p$ ，设夹角为 $\theta$ ，单个随机超平面把它们分到同一侧的概率为 $1 - \theta / \pi$ 。夹角越小（内积越大），两个向量掉进同一个桶的概率越高；语义无关的向量几乎不会撞桶。这正是 SimHash 能把「最像的 token 对」聚到一起的几何依据。
- **三个核心超参**：

  | 超参 | 含义 | 论文常用值 | 取舍 |
  | :--- | :--- | :--- | :--- |
  | $k_{\text{sim}}$ | 随机超平面数，桶数 $B = 2^{k_{\text{sim}}}$ | $5$ （ $B = 32$ 桶） | 桶越细，桶内质心越接近单个最近邻；但空桶越多、维度翻倍 |
  | $d_{\text{proj}}$ | 每桶内部随机 $\pm 1$ 降维后的维数 | $16$ （实验里 8～16 够用） | 越大内积估计方差越小，但总维度线性增长 |
  | $R_{\text{reps}}$ | 独立重复分桶与投影的次数 | $20$ | 压低随机分桶边界切裂方差的主力，维度线性增长 |

- 最终单向量维度：

  $`\displaystyle d_{\text{FDE}} = R_{\text{reps}} \cdot 2^{k_{\text{sim}}} \cdot d_{\text{proj}}`$

  代入论文默认配置 $20 \times 32 \times 16 = 10,240$ 维。

### 离线3-文档侧分桶取质心与空桶填充
- 对每篇文档的 token 向量集合 $P$ ，在每一组独立分桶 $\varphi$ 下，构造 $B$ 个 $d$ 维桶向量 $\vec{p}_{(0)}, \dots, \vec{p}_{(B-1)}$ ：
  1. **非空桶：桶内取均值（质心）**

     $`\displaystyle \vec{p}_{(k)} = \frac{1}{|P \cap \varphi^{-1}(k)|} \sum_{p \in P : \varphi(p) = k} p \qquad (P \cap \varphi^{-1}(k) \neq \emptyset)`$

  2. **空桶：用汉明距离最近的文档 token 兜底填充**

     $`\displaystyle \vec{p}_{(k)} = \arg\min_{p \in P} d_H\big(\varphi(p), k\big) \qquad (P \cap \varphi^{-1}(k) = \emptyset)`$

     其中 $d_H(\varphi(p), k)$ 是文档 token 的 $k_{\text{sim}}$ 位哈希码与空桶编号 $k$ 的汉明距离（不同比特位的个数；平局时按固定规则打破）。
- 这一步完成后，文档侧的每一个桶都是非零的：有词的桶用桶内质心代表，没词的桶用「隔壁最像的桶」里的文档词顶上。

### 离线4-非对称设计的深层原因与手算验证
- 文档侧和 query 侧的聚合方式是严格**非对称**的：
  - **文档侧**：桶内**取均值**，空桶**必须补**；
  - **Query 侧**：桶内**求和**，空桶**绝不补（严格填 0）**。
- **极简 2 桶 / 3 token 手算例子**：
  - 设向量在 2 维单位圆上，取 1 条过原点的超平面 $g = (0, 1)$ 切出 2 个桶： $x_2 \le 0$ 落入**桶 0**， $x_2 > 0$ 落入**桶 1**。
  - **文档 $P$**（2 个 token，全在桶 0，桶 1 为空）：
    - $p_1 = (1, 0)$ （桶 0）
    - $p_2 = (0.8, -0.6)$ （桶 0）
  - **Query $Q$**（3 个 token：2 个挤在桶 0，1 个刚好跨过超平面落在桶 1）：
    - $q_1 = (1, 0)$ （桶 0）
    - $q_2 = (0.8, -0.6)$ （桶 0）
    - $q_3 = (0.8, 0.6)$ （桶 1，在文档里最像它的是 $p_1$ ）
  - **基准：真实 MaxSim（Chamfer）**
    - $q_1$ ： $\max(1.00, 0.80) = 1.00$
    - $q_2$ ： $\max(0.80, 1.00) = 1.00$
    - $q_3$ ： $\max(0.80, 0.28) = 0.80$
    - **真实总分** $= 1.00 + 1.00 + 0.80 = \mathbf{2.80}$
  - **按 MUVERA 非对称规则算 FDE 内积（未降维前）**：
    - 文档侧：桶 0 取均值 $\vec{p}_{(0)} = \frac{p_1 + p_2}{2} = (0.9, -0.3)$ ；桶 1 为空，补汉明距离最近的文档 token $p_1$ 得 $\vec{p}_{(1)} = (1, 0)$ 。拼得 $\vec{p} = (0.9, -0.3, 1, 0)$ 。
    - Query 侧：桶 0 求和 $\vec{q}_{(0)} = q_1 + q_2 = (1.8, -0.6)$ ；桶 1 求和 $\vec{q}_{(1)} = q_3 = (0.8, 0.6)$ 。拼得 $\vec{q} = (1.8, -0.6, 0.8, 0.6)$ 。
    - **FDE 内积**：桶 0 贡献 $1.8 \times 0.9 + (-0.6) \times (-0.3) = 1.80$ ，桶 1 贡献 $0.8 \times 1 + 0.6 \times 0 = 0.80$ ，**总分 $= 2.60$**（贴近真实 `2.80`）。
- **四条规则只要改错任何一条，都会立刻出明确的 bug**：

  | 违背的规则 | 上例算出来的错误结果 | 深层 bug 原因 |
  | :--- | :--- | :--- |
  | **文档侧改成求和**（不取均值） | $\vec{p}_{(0)} = (1.8, -0.6)$ ，桶 0 得分翻倍成 `3.60`，总分飙到 **`4.40`** | MaxSim 里每个 query token 只能挑 1 个文档 token 得分；文档侧求和会把桶内多个词的点积全叠加，长文档或重复词直接虚高，退化成 SumSim |
  | **文档侧空桶不补**（填 0） | $\vec{p}_{(1)} = (0, 0)$ ，桶 1 得分归 `0`，总分掉到 **`1.80`** | 一篇文档只有一两百词，桶切细后大量桶为空；只要 query 词和最近文档词刚好被随机超平面切在边界两侧，这一分就会凭空清零 |
  | **Query 侧改成取均值**（不求和） | $\vec{q}_{(0)} = (0.9, -0.3)$ ，桶 0 得分砍半成 `0.90`，总分掉到 **`1.70`** | MaxSim 外层本身就是对所有 query token 求和； $q_1, q_2$ 碰巧落进同一桶，由线性性 $\langle q_1 + q_2, \vec{p}_{(0)} \rangle = \langle q_1, \vec{p}_{(0)} \rangle + \langle q_2, \vec{p}_{(0)} \rangle$ ，取均值会把每个词的权重无故除以桶内词数 |
  | **Query 侧也补空桶** | 若 $Q$ 只有 $\{q_1, q_2\}$ （真实分 `2.00`），把 $q_1$ 补进空桶 1 会多算一次 $\langle q_1, \vec{p}_{(1)} \rangle = 1.00$ ，总分虚增到 **`2.80`** | 同一个 query token 被复制进多个桶，在不同文档桶里被反复计分，严重破坏近似 |

### 离线5-随机降维重复拼接与pq压缩入库
- **为什么还要桶内随机 $\pm 1$ 降维（CountSketch / AMS 风格）**：
  - 若每个桶保留原始 $d = 128$ 维， $B = 32$ 桶重复 $R_{\text{reps}} = 20$ 次就是 $128 \times 32 \times 20 = 81,920$ 维，索引根本存不下。
  - MUVERA 对每个桶的 $d$ 维向量乘一个随机 $\pm 1$ 矩阵 $S \in \{-1, +1\}^{d_{\text{proj}} \times d}$ （元素独立等概率取 $\pm 1$ ）：

    $`\displaystyle \psi(x) = \frac{1}{\sqrt{d_{\text{proj}}}} S x \in \mathbb{R}^{d_{\text{proj}}}`$

  - 这是经典的 Johnson-Lindenstrauss / AMS 风格线性草图：它是**无偏内积估计器**，满足 $\mathbb{E}[\langle \psi(u), \psi(v) \rangle] = \langle u, v \rangle$ ，方差按 $1 / d_{\text{proj}}$ 衰减。因为 $\psi$ 是线性的，文档侧和 query 侧先聚合再投影与先投影再聚合完全等价。
- **为什么还要重复 $R_{\text{reps}}$ 次拼接（用维度换方差收敛）**：
  - 单次随机分桶的方差来自两个地方：一是 SimHash 超平面运气不好，恰好把本来很近的 $(q, p^*)$ 切在边界两边；二是单次 $\psi$ 降维到 16 维本身有投影方差。
  - 独立做 $R_{\text{reps}}$ 次分桶与投影，把第 $r = 1, \dots, R_{\text{reps}}$ 次得到的分段向量 $\vec{p}^{(r)}$ 顺序拼成一根总向量：

    $`\displaystyle \vec{p}_{\text{FDE}} = \left(\vec{p}^{(1)}, \vec{p}^{(2)}, \dots, \vec{p}^{(R_{\text{reps}})}\right) \in \mathbb{R}^{d_{\text{FDE}}}`$

    （注：论文还支持可选的全局二次随机投影将总维压到 $d_{\text{final}}$ ；拼接后是否乘 $1 / R_{\text{reps}}$ 不影响排序，因为内积只关心相对大小。）
  - 检索时做一次大向量内积，等价于把 $R_{\text{reps}}$ 次独立无偏估计加总取平均，总方差直接缩小到原来的 $1 / R_{\text{reps}}$ ——本质就是**用维度换估计稳定性**。
  - *理论界说明*：论文证明了在足够高维度下，FDE 内积能以 $\varepsilon$ 加性误差近似归一化 Chamfer 相似度，但最坏情况维度界 $d_{\text{FDE}} = (m / (\varepsilon \delta))^{O(1/\varepsilon^2)}$ 只是理论存在性结果，工程上不能拿它算容量，实际维度靠实验定（如 10,240 维）。
- **PQ 压缩与入库**：
  - 10,240 维 float32 原始占 $10,240 \times 4 = 40,960$ 字节（和 MS MARCO 单篇文档原始 token 向量总浮点数量级相当），真正把内存压下来靠的是**乘积量化（PQ）**。
  - 论文采用 **PQ-256-8**：每 8 维切为 1 个子空间（共 $10,240 / 8 = 1,280$ 个子空间），每个子空间用 256 个质心（1 字节）编码，总大小从 40,960 字节压到 **1,280 字节（压缩 32 倍）**。
  - 压缩后的文档 FDE 直接写入任意支持内积的单向量 ANN 索引（论文用 DiskANN，也可换成 HNSW / ScaNN）。
  - **注意**：FDE 只是召回用的代理向量，**原始 token 向量（或压缩后的残差表示）必须另存一份**供在线精排使用。

---

## 二、在线阶段

### 在线1-query侧非对称fde编码
- 用离线同一套随机种子恢复出 $R_{\text{reps}}$ 组 SimHash 超平面 $\varphi^{(r)}$ 和随机 $\pm 1$ 投影矩阵 $\psi^{(r)}$ 。
- 对 query 的 token 集合 $Q$ ，在每组 $r$ 下严格按非对称规则编码：
  1. **非空桶求和**：

     $`\displaystyle \vec{q}_{(k)} = \sum_{q \in Q : \varphi(q) = k} q`$

  2. **空桶填 0**：没有任何 query token 落入的桶保持全 0，绝不做兜底填充。
  3. **桶内投影与拼接**：每个桶经 $\psi^{(r)}$ 压到 $d_{\text{proj}}$ 维，按桶号和重复次数 $r = 1, \dots, R_{\text{reps}}$ 拼成 1 个与文档同维的 query FDE 向量 $\vec{q}_{\text{FDE}}$ 。
- 这一步只涉及几十个 query token 的小矩阵乘和哈希分桶，纯 CPU 耗时亚毫秒级。

### 在线2-单向量内积ann粗召回
- 把这 1 个 $\vec{q}_{\text{FDE}}$ 送进单向量内积 ANN 索引（DiskANN / HNSW），**只查 1 次**，按内积降序取回 Top-N 候选文档 ID。
- 这也是整个架构最省事的地方：多向量检索的所有复杂工程（逐 token 查倒排、多路归并、多阶段质心剪枝）全部消失，直接复用现成的单向量 ANN 引擎，在线系统里几乎只需要调一个 ANN 搜索宽度（beam width / `efSearch`）。

### 在线3-原始maxsim精排
- 按粗召回拿到的 Top-N 文档 ID，从存储中读出它们的原始多向量 token 表示，计算精确 MaxSim：

  $`\displaystyle \mathrm{MaxSim}(Q, P) = \sum_{q \in Q} \max_{p \in P} \langle q, p \rangle`$

- 按精确分数重新排序，返回最终 Top-K。

---

## 三、对比与边界

### 补充-与plaid的对比及工程边界
- **与 ColBERTv2 / PLAID 的核心差异**：

  | 对比维度 | ColBERTv2 / PLAID（逐 token 启发式） | MUVERA（FDE 单向量代理） |
  | :--- | :--- | :--- |
  | **离线建库** | 需全库跑 k-means 建质心倒排 + 残差量化，数据强相关 | 随机 SimHash + $\pm 1$ 投影，**完全数据无关、免训练** |
  | **在线粗排** | 对每个 query token 分别查近邻质心 → 合并去重 → 多轮剪枝 | 1 个 query FDE 在单向量 ANN 里**只查 1 次** |
  | **根本瓶颈** | 单个 token 命中不代表整篇文档 Chamfer 高，必须过量召回再过滤 | 内积直接近似整篇 Chamfer，同召回所需候选数少 2.6～5 倍 |
  | **调参复杂度** | 多阶段剪枝阈值、质心数、nprobe 等超参敏感 | 几乎只调 1 个 ANN 搜索宽度（beam width） |

- **论文实测数据（供预期校准）**：
  - **离线候选效率（MS MARCO，以精确 Chamfer 为基准）**：10,240 维 FDE 达到与单向量启发式同等召回时，所需精排候选数仅为对照的 **1/2.6 ～ 1/5**（若对照不去重，差距超 20 倍），两者扫描的浮点总量相当。
  - **端到端系统（6 个 BEIR 数据集对比 PLAID）**：统一使用 10,240 维 FDE + PQ-256-8（1,280 字节/篇），平均召回高 **10%**、端到端延迟低 **90%**（最高提速 5.7 倍）。
  - **MS MARCO 端到端**：与 PLAID 基本持平（差距在 0.4% 以内），论文也明确说明 PLAID 在 MS MARCO 上做过专门调优。
- **真实工程边界（什么时候不该用）**：
  1. **只提效率，不提相关性上限**：MUVERA 不改变相关性定义，上限就是原始 MaxSim；如果粗排 Top-N 漏掉了相关文档，精排救不回来。如果全库穷举 MaxSim 或现有 PLAID 已经在延迟预算内，引入 MUVERA 没有质量收益，只会平添一套索引维护成本。
  2. **双份存储代价**：FDE 只是召回代理索引，精排必须保留原始 token 向量，规划内存和磁盘时两份开销要合在一起算（FDE 经 PQ-256-8 压完后每篇 1.28 KB 放内存做 ANN，原始 token 向量可放 SSD 按 Top-N 批量读）。
  3. **正确评测方式**：验证 MUVERA 时，应固定全库、以**全库穷举精确 MaxSim 的 Top-K**为参照测候选 Recall@N、P95 延迟与索引体积，而不是只看标注 qrels 或在已有小候选池里重排（后者测不出召回漏检）。
