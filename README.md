# Information Retrieval

## Description
本项目仓库记录检索方案可行性调研、方案梳理等。

## Index

### 一、多跳检索与图谱脉络
* [Sag2 多跳检索--无embedding](Sag2/method.md)  pipeline 式梳理版本
* [Sag2 多跳检索--无embedding](Sag2/summary.md) 总结版本
  * [HippoRAG 2 实体-段落混合图谱 + 个性化 PageRank 多跳检索](HippoRAG2/method.md)
  * [GAR 语料近邻图自适应重排（打破初召池上限）](GAR/method.md)
  * [LazyGraphRAG 零离线摘要的名词短语共现图按需检索](LazyGraphRAG/method.md)
  * [Baleen ColBERT + 逐跳事实压缩多跳检索](Baleen/method.md)
* [MedGraphRAG 三层医学图谱 + U 型检索](MedGraphRAG/method.md)
* [Gap-Relation-Retrieval 证据关联建边 + 缺口驱动多轮检索](Gap-Relation-Retrieval/method.md)

### 二、多向量与过滤向量索引
* [ColBERT + PLAID 晚交互多向量检索（MaxSim + 残差压缩 + 四阶段剪枝）](ColBERT-PLAID/method.md)
* [MUVERA 固定维编码（把多向量 MaxSim 近似转为单向量 ANN 召回）](MUVERA/method.md)
* [ACORN 结构化硬过滤下的 HNSW 向量召回](ACORN/method.md)

### 三、切分与结构化重排
* [GraLC-RAG 结构感知晚切分（Late Chunking）检索](GraLC-RAG/method.md)
* [Structured-AC-Fusion 实体与四元组抽取 + AC 自动机重排](Structured-AC-Fusion/method.md)
