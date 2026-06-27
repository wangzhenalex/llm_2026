from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.response_synthesizers.type import ResponseMode
from base_llm import llm, embed_model



documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 创建索引
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
# 创建检索器
retriever = index.as_retriever(similarity_top_k=5)

# 创建响应合成器
synthesizer = get_response_synthesizer(
    llm=llm,
    # 模式
    response_mode=ResponseMode.COMPACT_ACCUMULATE,
)

nodes = retriever.retrieve('萧炎的父亲是谁?')
# print(nodes)
res = synthesizer.synthesize(query='萧炎的父亲是谁?', nodes=nodes)
print(res)


# REFINE    问题和第一个文档 拼接给大模型   给出答案  在拼接第二次   在给答案
# tree_summarize   9个文档   [a b c]  [d e f]   [g h i]
# simple_summarize 截取部分内容进行摘要，取决于大模型效果，如果不聪明，效果损失严重
# generation  用户是否启用知识库
# accumulate  每个分割之后的文档  和问题进行会   返回汇总
