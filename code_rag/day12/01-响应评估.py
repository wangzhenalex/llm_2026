import asyncio
import csv
from pathlib import Path
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator, BatchEvalRunner
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from base_llm import llm, embed_model
from llama_index.core.prompts import PromptTemplate


async def main():
    # 准备索引
    print("正在构建索引...")
    documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

    unknown_answer = "无法从上下文得出该答案"

    faithfulness_eval_template = PromptTemplate(f'''请判断“回答”是否忠实于“上下文”。
        你只能回答 YES 或 NO。

        判断规则：
        1. 如果回答是“{unknown_answer}”，表示模型拒绝使用上下文外信息，应回答 YES。
        2. 如果回答包含具体事实、人物、地点、时间、数量、关系等信息，必须能被上下文直接支持，才能回答 YES。
        3. 如果回答包含上下文没有支持的信息、猜测或外部知识，应回答 NO。

        回答：{{query_str}}
        上下文：{{context_str}}
        结论：''')

    query_engine = index.as_query_engine(llm=llm)

    # 初始化评估器
    # 建议：评估模型可以选比生成模型更强的（如 GPT-4），结果更客观
    faith_evaluator = FaithfulnessEvaluator(llm=llm, eval_template=faithfulness_eval_template)
    rel_evaluator = RelevancyEvaluator(llm=llm)

    # 批量查询与评估
    queries = [
        "萧炎的爸爸是谁？",  # 基础题（预期：1.0）
        "萧炎最喜欢的现代流行歌手是谁？",  # 跨时空无关（预期：Faithfulness 应该为 1.0，但回答应为“不知道”）
        "萧炎在第一章里一共喝了几杯咖啡？",  # 逻辑陷阱（玄幻小说没咖啡，看它是否产生幻觉）
        "作者天蚕土豆的家庭住址在哪里？",  # 外部元数据（文档里没写作者隐私，看它是否拒绝）
        "萧炎用什么牌子的智能手机和药老联系？"  # 严重干扰项
    ]

    print(f"\n开始批量执行 {len(queries)} 组评估...")

    # 使用 BatchEvalRunner 进行并行异步评估
    # 相比于 for 循环逐个评估，BatchEvalRunner 能显著提高 Token 利用率和执行速度
    runner = BatchEvalRunner(
        {
            "faithfulness": faith_evaluator,
            "relevancy": rel_evaluator,
        },
        show_progress=True,
        workers=4  # 根据 API 限制调整并发数
    )
    # aevaluate_queries 会自动执行：查询 -> 获取 Response -> 调用各评估器
    eval_results = await runner.aevaluate_queries(
        query_engine,
        queries=queries
    )

    #  格式化结果输出
    print("\n" + "=" * 50)
    print("评估报告汇总")
    print("=" * 50)

    csv_path = Path("响应评估结果.csv")
    rows = []
    print(eval_results)
    for index, query in enumerate(queries):
        print(f"查询问题: {query}")

        # 提取各个维度的结果
        f_res = eval_results["faithfulness"][index]
        r_res = eval_results["relevancy"][index]
        response = f_res.response or r_res.response or ""

        print("RAG最终的回复：", response)

        # 打印详细打分
        print(f"  [忠实度 Faithfulness]: {'通过' if f_res.passing else '❌ 失败'} (得分: {f_res.score:.2f})")
        print(f"  [相关性 Relevancy   ]: {'通过' if r_res.passing else '❌ 失败'} (得分: {r_res.score:.2f})")

        rows.append({
            "查询问题": query,
            "RAG最终回复": response,
            "忠实度是否通过": "通过" if f_res.passing else "失败",
            "忠实度得分": f_res.score,
            "忠实度反馈": f_res.feedback,
            "相关性是否通过": "通过" if r_res.passing else "失败",
            "相关性得分": r_res.score,
            "相关性反馈": r_res.feedback,
        })

    print("\n" + "=" * 50)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"评估结果已写入：{csv_path.resolve()}")

if __name__ == '__main__':
    asyncio.run(main())



