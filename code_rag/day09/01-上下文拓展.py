from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import AutoPrevNextNodePostprocessor
from base_llm import llm, embed_model


# 读取文档
documents = SimpleDirectoryReader(
    input_files=["../data_file/公司规章制度.txt"]
).load_data()

# 切分文档为节点
parser = SentenceSplitter(
    chunk_size=300,
    chunk_overlap=50
)

nodes = parser.get_nodes_from_documents(documents)

# 构建索引
index = VectorStoreIndex(
    nodes,
    embed_model=embed_model
)

# 创建检索器
retriever = index.as_retriever(
    similarity_top_k=10   # 先召回10条
)


AutoPrevNextNode = AutoPrevNextNodePostprocessor(
    docstore=index.docstore,
    llm=llm,
    max_prev_nodes=1,
    max_next_nodes=1,
)

query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever,
    llm=llm,
    node_postprocessors=[
        AutoPrevNextNode
    ]
)

print('11111')
# 查询示例
query = "公司上下班时间"

response = query_engine.query(query)

print("===== LLM 回答 =====")
print(response)

# 查看最终被选中的节点
retrieved_nodes = retriever.retrieve(query)
print("===== 拓展前 =====")

for i, node in enumerate(retrieved_nodes):
    print(f"{i+1}. score={node.score:.4f}")
    print(node.text[:50])
    print()

processed_nodes = AutoPrevNextNode.postprocess_nodes(retrieved_nodes, query_str=query)

print("\n===== 扩展后的节点 =====")
for i, node in enumerate(processed_nodes):
    print(node)

