import asyncio
import json
import pandas as pd
import random
import re
from pathlib import Path
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.evaluation import RetrieverEvaluator

from base_llm import llm, embed_model

# --- 配置区 ---
DATA_PATH = "../data_file/小说.txt"
SAVE_PATH = "小说_eval_dataset.json"
CSV_PATH = "检索评估结果.csv"
SAMPLE_NODE_COUNT = 10  # 抽样节点数，设为 None 则处理全量
TOP_K = 5  # 固定展示前 5 条检索结果


async def main():
    # 2. 加载与解析文档
    print("加载文档中...")
    documents = SimpleDirectoryReader(input_files=[DATA_PATH]).load_data()
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)

    eval_nodes = random.sample(nodes, min(SAMPLE_NODE_COUNT, len(nodes)))

    # 3. 自动化数据集处理
    print(f"开始生成评估数据集（节点数: {len(eval_nodes)}）...")
    # 优化提示词，确保生成质量
    qa_generate_prompt_tmpl = """
        你是检索评估数据集生成器。请只根据给定上下文生成 {num_questions_per_chunk} 个中文问题。
            严格要求：
            1. 每行只写一个问题。
            2. 不要写“根据上下文”“以下是问题”“生成的问题是”等前缀。
            3. 不要编号、不要解释、不要输出答案。
            4. 问题必须包含上下文中的具体人物、事件、地点、数字或概念，避免生成泛泛的问题。
            5. 问题必须能直接从上下文中找到答案。

            上下文：
            {context_str}

            问题：
        """

    qa_dataset = []
    for node in eval_nodes:
        prompt = qa_generate_prompt_tmpl.format(
            num_questions_per_chunk=1,
            context_str=node.get_content(),
        )
        response = await llm.acomplete(prompt)
        questions = [
            re.sub(r"^\s*\d+[).、\s]+", "", question).strip()
            for question in str(response).splitlines()
        ]
        for question in questions:
            if question:
                qa_dataset.append({"query": question, "expected_ids": [node.node_id]})

    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(qa_dataset, f, ensure_ascii=False, indent=2)
    print(f"数据集已保存至 {SAVE_PATH}")

    # 4. 构建索引（仅需一次）
    index = VectorStoreIndex(nodes, embed_model=embed_model)

    # 5. 评估 Top-5 检索结果
    metrics = ["hit_rate", "mrr"]
    print(f"开始异步评估检索器 (Top-{TOP_K})...")

    retriever = index.as_retriever(similarity_top_k=TOP_K)
    evaluator = RetrieverEvaluator.from_metric_names(metrics, retriever=retriever)
    eval_results = [
        await evaluator.aevaluate(
            query=item["query"],
            expected_ids=item["expected_ids"],
        )
        for item in qa_dataset
    ]

    # 6. 将每个问题的 Top-5 检索结果横向展开到同一行
    rows = []
    for eval_result in eval_results:
        retrieved_nodes = await retriever.aretrieve(eval_result.query)
        expected_ids = set(eval_result.expected_ids)
        row = {
            "问题": eval_result.query,
            "期望节点ID": "\n".join(eval_result.expected_ids),
            "hit_rate": eval_result.metric_vals_dict.get("hit_rate"),
            "mrr": eval_result.metric_vals_dict.get("mrr"),
        }

        for rank, node_with_score in enumerate(retrieved_nodes, start=1):
            node = node_with_score.node
            node_id = node.node_id
            row[f"检索{rank}节点ID"] = node_id
            row[f"检索{rank}是否命中"] = "是" if node_id in expected_ids else "否"
            row[f"检索{rank}得分"] = node_with_score.score
            row[f"检索{rank}内容"] = node.get_content()

        rows.append(row)

    pd.DataFrame(rows).to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 50)
    print("Top-5 检索评估结果")
    print(f"结果已保存至：{Path(CSV_PATH).resolve()}")


if __name__ == '__main__':
    asyncio.run(main())