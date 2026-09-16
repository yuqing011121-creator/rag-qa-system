# 基于RAG的领域文献问答系统

检索增强生成(RAG)与向量检索,针对应用数学/机器学习领域经典论文的问答系统。

## 知识库

- Attention Is All You Need (Vaswani et al., 2017) — arXiv:1706.03762
- BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018) — arXiv:1810.04805
- Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014) — arXiv:1412.6980

PDF文件不纳入版本控制,运行前请自行从上述arXiv链接下载至 `data/papers/`。

## 架构

- 文档加载与分块(Chunking): LlamaIndex `SimpleDirectoryReader` + 语义分块策略
- 向量化: 本地开源embedding模型(HuggingFace,离线运行,无API费用)
- 检索(Retriever)与排序(Ranker): LlamaIndex内置模块
- 生成(Generator): DeepSeek API(OpenAI兼容接口)

## 环境

```
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`,填入自己的 `DEEPSEEK_API_KEY`。

## 运行

```
jupyter lab notebooks/
```
