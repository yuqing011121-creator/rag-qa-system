# 基于 RAG 的论文问答系统

**问题**:让大模型只根据指定的论文回答问题;资料里没有答案时,应该直说不知道,而不是自己编。

**数据**:3 篇经典论文(Transformer、BERT、Adam)的 PDF,共 46 页。

**方法**:用 LlamaIndex 把论文切成 116 个段落,在本地转成向量;提问时先按向量相似度找出 10 个候选段落,再用重排模型选出 3 个,交给 DeepSeek 生成回答。用 11 道题评估,包括 9 道论文里有答案的和 2 道没有的。

```mermaid
flowchart LR
    A[论文 PDF] --> B[切成 116 段] --> C[本地向量化]
    Q[问题] --> D[向量检索<br/>取前 10]
    C --> D --> E[重排<br/>留前 3] --> F[DeepSeek<br/>生成回答]
```

**关键结果**:

| 指标 | 结果 |
|---|---|
| 前 3 个段落里有正确论文(9 道题) | 9 / 9 |
| 回答的关键词覆盖率(9 道题平均) | 81.5% |
| 论文里没有答案时,明确说资料里没有 | 2 / 2 |

以上是 2026-09-15 运行 notebook 时保存的结果。之后在新环境里只重跑了不需要大模型的部分,需要 DeepSeek 的 02–04 没有重跑。

- 9 道题中有 1 道没答好:问 Transformer 怎么表示位置,回答没有提到正弦编码。
- 原因在重排模型:含公式的段落在向量检索里排第 2 到第 3,重排后掉到第 4 到第 9,没有交给大模型。把段落切小、把候选数加到 40 都没有解决。

**主要局限**:测试题只有 11 道,第一项指标只检查论文是否找对,没有检查段落是否真含答案。详见[局限](#局限)。

## 成果图

**9 道题中 6 道的关键词全部答到,1 道完全没答到**

![关键词覆盖率](images/keyword_coverage.png)

**含答案的段落本来找到了,却被重排模型挤出前 3**

![重排前后的名次](images/reranker_bottleneck.png)

## 问答示例

> **问**:How does the Adam optimizer combine ideas from AdaGrad and RMSProp?
>
> **答**:The Adam optimizer combines the strengths of two popular optimization methods: it adopts AdaGrad's ability to handle sparse gradients, and it incorporates RMSProp's ability to deal with non-stationary objectives. […]

> **问**:What is the capital city of Australia?(论文里没有答案)
>
> **答**:I don't have that information in the provided context.

## 目录结构

| 文件 | 内容 | 需要 DeepSeek |
|---|---|---|
| `notebooks/01_chunking` | 比较 3 种段落大小 | 否 |
| `notebooks/02_rag_pipeline` | 搭建检索、重排、生成的完整流程 | 是,1 次调用 |
| `notebooks/03_evaluation` | 11 道题的评估 | 是,11 次调用 |
| `notebooks/04_tuning` | 排查位置编码问题答不好的原因 | 是,2 次调用 |
| `scripts/retrieval_check.py` | 只重算检索和重排,结果写入 `reports/` | 否 |
| `scripts/make_figures.py` | 画 `images/` 里的图 | 否 |

`data/` 和 `.env` 不入库。

## 复现步骤

在 Windows 11、Python 3.13 上测试。`requirements.txt` 是 Windows 环境的完整锁定版本,其中 `pywinpty` 只支持 Windows。以下命令在 Git Bash 中、从项目根目录运行。

```bash
# 1. 环境(含 torch,下载较大)
python -m venv venv
source venv/Scripts/activate
python -m pip install -r requirements.txt

# 2. 下载论文(约 3.5 MB)
mkdir -p data/papers
curl -L --fail -o data/papers/attention_is_all_you_need.pdf https://arxiv.org/pdf/1706.03762
curl -L --fail -o data/papers/bert.pdf https://arxiv.org/pdf/1810.04805
curl -L --fail -o data/papers/adam_optimizer.pdf https://arxiv.org/pdf/1412.6980

# 3. 不需要 API key 的部分(首次运行会自动下载向量模型和重排模型)
python -m nbconvert --to notebook --execute --inplace notebooks/01_chunking.ipynb
python scripts/retrieval_check.py

# 4. 需要 DeepSeek 的部分:先在 .env 里填自己的 key,会产生少量费用
cp .env.example .env
python -m nbconvert --to notebook --execute --inplace \
  notebooks/02_rag_pipeline.ipynb notebooks/03_evaluation.ipynb notebooks/04_tuning.ipynb
```

- `scripts/make_figures.py` 需要 matplotlib,请装在另一个环境里,原因见脚本开头。
- notebook 使用的模型名是 `deepseek-chat`。DeepSeek 在 [2026-04-24 的公告](https://api-docs.deepseek.com/updates)里说这个名字会停用,如果调用失败,需要换成当前的模型名,回答也可能随之改变。
- LlamaIndex 默认把文件的完整路径写进送去向量化和重排的文本,并从每段的长度里扣掉路径占的 token。所以项目放在不同文件夹时,段落数、检索分数和部分排名会不同:换到另一个文件夹重跑,512 设置的段落数从 116 变成 120。`retrieval_check.py` 同时给出"notebook 原设置"和"去掉文件路径"两组结果,后者在两个文件夹里完全一致。
- 大模型的回答每次可能不同,关键词覆盖率也会随之变化。

## 详细结果

### 段落大小

| 设置(token) | 段落数 | 平均字符数 |
|---|---|---|
| 128,重叠 20 | 622 | 250 |
| **512,重叠 50** | **116** | **1,311** |
| 2048,重叠 100 | 46 | 3,152 |

`chunk_size` 的单位是 token,不是字符。段落数会随项目所在文件夹变化,原因见[复现步骤](#复现步骤)。128 会把公式和论证切断,2048 基本等于一页一段,所以选了 512。

### 每道题

| 问题 | 前 3 段中来自正确论文的 | 关键词覆盖率 |
|---|---|---|
| Transformer 的主要创新 | 3 | 100% |
| 多头注意力 | 3 | 100% |
| **位置编码** | **1** | **0%** |
| BERT 的"双向" | 3 | 100% |
| 掩码语言模型 | 3 | 100% |
| 下一句预测 | 3 | 100% |
| Adam 结合的两种方法 | 3 | 100% |
| Adam 的两个矩估计 | 3 | 67% |
| Adam 的偏差修正 | 3 | 67% |

### 位置编码问题的排查

表中是正弦编码公式所在段落的名次,只有重排后的前 3 名会交给大模型:

| 设置 | 段落大小 | 向量检索 | 重排(候选 10) | 重排(候选 20) | 重排(候选 40) |
|---|---|---|---|---|---|
| notebook 原设置 | 512 | 3 | 4 | 4 | 4 |
| notebook 原设置 | 256 | 2 | 9 | 16 | 24 |
| 去掉文件路径 | 512 | 3 | 6 | 7 | 11 |
| 去掉文件路径 | 256 | 3 | 8 | 13 | 18 |

增加候选数只会带来更多排在它前面的段落。更可能有效的做法是换更强的重排模型,或保留更多段落给大模型;这两种都还没有验证。

## 局限

- 只有 3 篇论文、11 道题,其中论文里没有答案的只有 2 道,不足以说明系统不会编造内容。
- "前 3 段里有正确论文"是宽松的指标:位置编码那道题也算对了,但找到的段落并不含答案。
- 关键词覆盖率只检查词是否出现,不等于回答正确。
- 位置编码问题找到了原因,但没有修好。

## 论文来源

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)(Vaswani et al., 2017)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)(Devlin et al., 2018)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)(Kingma & Ba, 2014)
