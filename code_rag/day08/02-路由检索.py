from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
)
# 把检索器  封装成工具
from llama_index.core.tools import RetrieverTool
# 路由检索器
from llama_index.core.retrievers import RouterRetriever

from base_llm import llm, embed_model


# 加载 deepseek 文档
deep_docs = SimpleDirectoryReader(
    input_files=["../data_file/deepseek介绍.txt"]
).load_data()

deep_index = VectorStoreIndex.from_documents(
    deep_docs, embed_model=embed_model
)

# 加载 小说文档
doupo_docs = SimpleDirectoryReader(
    input_files=["../data_file/小说.txt"]
).load_data()

doupo_index = VectorStoreIndex.from_documents(
    doupo_docs, embed_model=embed_model
)

# 创建 Retriever
deep_retriever = deep_index.as_retriever(
    similarity_top_k=3
)

doupo_retriever = doupo_index.as_retriever(
    similarity_top_k=3
)

# 包装成 Tool   agent   mcp      {tool:{deep_tool:{description:xxxx}, doupo_tool:{description:xxxx}}
deep_tool = RetrieverTool.from_defaults(
    retriever=deep_retriever,
    description="""
    用于检索 DeepSeek 相关介绍资料。
    适合回答 DeepSeek 的背景、模型特点、技术能力、应用场景、人物评价等问题。
    """
)

doupo_tool = RetrieverTool.from_defaults(
    retriever=doupo_retriever,
    description="""
    用于检索小说相关内容。
    适合回答小说人物、剧情发展、章节情节、角色关系、功法设定等问题。
    """
)

# 创建 RouterRetriever
router_retriever = RouterRetriever.from_defaults(
    retriever_tools=[
        deep_tool,
        doupo_tool,
    ],
    llm=llm,
    # 能不能一次选择多个 Retriever
    select_multi=False,
)

# 开始检索
questions = [
    # "DeepSeek 为什么受到关注？",
    # "Alexander Wang 对 DeepSeek 的评价是什么？",
    # "萧炎和萧薰儿是什么关系？",
    '萧炎对deepseek的看法？'
]

for query in questions:
    nodes = router_retriever.retrieve(query)

    print(f"\n用户问题: {query}")
    print("=" * 50)

    for node in nodes:
        print(node.text)
        print()








