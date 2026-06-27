from llama_index.core import PromptTemplate
from base_llm import llm


class QueryOptimizer:

    def __init__(self):
        # 初始化 LLM
        self.llm = llm

        # 1. Query Rewrite Prompt
        self.rewrite_prompt = PromptTemplate(
            """
            你是一个专业的查询优化助手。

            请优化用户问题。

            要求：
            1. 保持原始语义
            2. 增强技术关键词
            3. 更适合向量检索
            4. 不要回答问题
            5. 只输出优化后的问题

            用户问题：
            {query}

            优化后的问题：
            """
        )

        # 3. Multi Query Prompt
        self.multi_query_prompt = PromptTemplate(
            """
            你是一个查询增强助手。

            请基于用户问题：

            生成5个不同表达方式的问题。

            要求：
            1. 保持语义一致
            2. 使用不同关键词
            3. 更适合搜索和向量检索
            4. 每行一个问题
            5. 不要解释

            用户问题：
            {query}

            生成的问题：
            """
        )

    # Query Rewrite
    def rewrite(self, query: str):
        result = self.llm.predict(
            self.rewrite_prompt,
            query=query
        )

        return result.strip()

    # Multi Query
    def multi_query(self, query: str):
        result = self.llm.predict(
            self.multi_query_prompt,
            query=query
        )

        queries = [
            line.strip("1234567890.- ").strip()
            for line in result.split("\n")
            if line.strip()
        ]

        return queries

    # Full Optimization Pipeline
    def optimize(self, query: str):
        print("=" * 60)
        print("原始问题:")
        print(query)

        # 1. Rewrite
        rewritten_query = self.rewrite(query)

        print("\n" + "=" * 60)
        print("Rewrite 后:")
        print(rewritten_query)

        # 3. Multi Query
        multi_queries = self.multi_query(rewritten_query)

        print("\n" + "=" * 60)
        print("Multi Query 结果:")

        for idx, q in enumerate(multi_queries, 1):
            print(f"{idx}. {q}")

        print("\n" + "=" * 60)

        return {
            "original_query": query,
            "rewritten_query": rewritten_query,
            "multi_queries": multi_queries,
        }


if __name__ == "__main__":
    optimizer = QueryOptimizer()

    query = "llamaindex 查询优化怎么做"

    result = optimizer.optimize(query)

    print("\n最终结果:")
    print(result)