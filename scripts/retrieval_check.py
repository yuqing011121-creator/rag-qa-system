"""只检查检索和重排,不调用大模型,也不需要 API key。

从项目根目录运行: python scripts/retrieval_check.py
测试题直接取自 notebook 03;模型和分块参数与 notebook 02-04 相同。结果写入 reports/。

每组结果都有两种口径:
- notebook: 与 notebook 完全相同。LlamaIndex 默认把文件的完整路径写进送去向量化和重排的文本,
  所以项目放在不同文件夹时,分数和排名会不同。
- no_path: 去掉路径,结果不受文件夹影响。
"""
import json
import logging
from pathlib import Path

import pandas as pd
import tiktoken
from llama_index.core import QueryBundle, Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.prompts.chat_prompts import CHAT_TEXT_QA_PROMPT
from llama_index.core.schema import MetadataMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

logging.disable(logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

Settings.llm = MockLLM()  # 防止误用默认的在线模型
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
reranker = SentenceTransformerRerank(model="cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=100)
encoder = tiktoken.get_encoding("cl100k_base")

notebook = json.loads((ROOT / "notebooks/03_evaluation.ipynb").read_text(encoding="utf-8"))
cell = next(s for s in map("".join, (c["source"] for c in notebook["cells"])) if s.startswith("test_set = ["))
scope = {"print": lambda *args: None}
exec(cell, scope)
test_set = scope["test_set"]


def build_index(mode, size, overlap):
    # notebook 里写的是 "../data/papers",展开后的路径含 "notebooks/..",这里保持一致
    documents = SimpleDirectoryReader(ROOT / "notebooks/../data/papers").load_data()
    if mode == "no_path":
        for d in documents:
            d.excluded_embed_metadata_keys.append("file_path")
            d.excluded_llm_metadata_keys.append("file_path")
    return VectorStoreIndex.from_documents(documents, transformations=[SentenceSplitter(chunk_size=size, chunk_overlap=overlap)])


def rerank(nodes, question):
    return reranker.postprocess_nodes([n.model_copy() for n in nodes], QueryBundle(question))


def describe(node):
    return f"{node.metadata['file_name']} p{node.metadata['page_label']} ({node.score:.4f})"


def formula_rank(nodes):
    """正弦位置编码公式所在的 chunk 排第几。"""
    return next((i for i, n in enumerate(nodes, 1) if "sin(" in n.text and "pos" in n.text.lower()), None)


questions, ranks = [], []
for mode in ("notebook", "no_path"):
    for size, overlap in ((512, 50), (256, 30)):
        index = build_index(mode, size, overlap)

        # 1. 原配置(512 / top_k 10 / top_n 3): 每道题的检索结果和提示词长度
        for item in test_set if size == 512 else []:
            top3 = rerank(index.as_retriever(similarity_top_k=10).retrieve(item["question"]), item["question"])[:3]
            context = "\n\n".join(n.node.get_content(MetadataMode.LLM) for n in top3)
            prompt = CHAT_TEXT_QA_PROMPT.format_messages(context_str=context, query_str=item["question"])
            expected, sources = item["expected_source"], [n.metadata["file_name"] for n in top3]
            questions.append({
                "mode": mode, "question": item["question"], "expected_source": expected,
                "source_in_top3": expected in sources if expected else None,
                "top3_from_expected": sources.count(expected) if expected else None,
                "best_rerank_score": round(float(top3[0].score), 4),
                "prompt_tokens": sum(len(encoder.encode(m.content)) for m in prompt),
                "top3": "; ".join(map(describe, top3)),
            })

        # 2. 失败案例(位置编码): 公式所在的 chunk 在检索和重排后各排第几
        question = test_set[2]["question"]
        found = index.as_retriever(similarity_top_k=40).retrieve(question)
        for top_k in (10, 20, 40):
            ranked = rerank(found[:top_k], question)
            ranks.append({"mode": mode, "chunk_size": size, "top_k": top_k, "retriever_rank": formula_rank(found[:top_k]),
                          "rerank_rank": formula_rank(ranked), "top3": "; ".join(map(describe, ranked[:3]))})

questions, ranks = pd.DataFrame(questions), pd.DataFrame(ranks)
questions.to_csv(REPORTS / "retrieval_by_question.csv", index=False, encoding="utf-8-sig")
ranks.to_csv(REPORTS / "position_question_ranks.csv", index=False, encoding="utf-8-sig")
print(questions.drop(columns=["top3", "expected_source"]).to_string())
print(ranks.to_string())
