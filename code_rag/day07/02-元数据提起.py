from llama_index.core import VectorStoreIndex
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline

from llama_index.core.extractors import (
    TitleExtractor,
    SummaryExtractor,
    QuestionsAnsweredExtractor,
    KeywordExtractor,
)

from base_llm import llm, embed_model


# 读取文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 为每一个节点生成问题-默认的提示词是英文，手动添加提示词
question_prompt_template = """
以下是参考内容：
{context_str}

请根据上述上下文信息，生成 {num_questions} 个该内容能够具体回答的问题，这些问题的答案最好是该内容独有的，不容易在其他地方找到。

你也可以参考上下文中可能提供的更高层次的总结信息，结合这些总结，尽可能生成更优质、更具有针对性的问题。请用中文输出！
"""


# 构建数据处理流水线
pipeline = IngestionPipeline(
    transformations=[
        # 文本切分
        SentenceSplitter(),
        # 提取标题利用前几个chunk
        # 通过LLM推断文档主题
        # 再把标题注入所有chunk metadata
        # 超长文档不适用效果下降
        TitleExtractor(
            llm=llm,
            nodes=5
        ),

        # 提取摘要  summaries对那些节点进行摘要
        SummaryExtractor(
            llm=llm,
            # summaries=["prev", "self",  "next"]
            summaries=["self"]
        ),

        # 提取当前chunk可回答的问题  默认生成是英文  需要自定义提示词
        QuestionsAnsweredExtractor(
            llm=llm,
            questions=3,
            prompt_template=question_prompt_template
        ),

        # 提取关键词
        KeywordExtractor(
            llm=llm,
            keywords=5
        ),
    ]
)


# 执行pipeline
nodes = pipeline.run(
    documents=documents
)


# 查看metadata
for node in nodes:
    print(node.model_dump_json(indent=2))
    print()


# 构建向量索引
index = VectorStoreIndex(
    nodes=nodes, embed_model=embed_model
)

# 查询测试
query_engine = index.as_query_engine(llm=llm)

response = query_engine.query(
    "萧炎斗气多少?"
)

print("\n最终回答:")
print(response)