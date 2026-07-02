from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex
)

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import LongContextReorder

from base_llm import embed_model


# 读取文档
documents = SimpleDirectoryReader(
    input_files=["../data_file/公司规章制度.txt"]
).load_data()

# 切分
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

# 检索器
retriever = index.as_retriever(
    similarity_top_k=8
)


query = "公司上下班时间"

# 原始检索结果
retrieved_nodes = retriever.retrieve(query)

print("===== 重排前 =====")

for i, node in enumerate(retrieved_nodes):
    print(f"{i+1}. score={node.score:.4f}")
    print(node.text[:50])
    print()


# LongContextReorder
reorder = LongContextReorder()

reordered_nodes = reorder.postprocess_nodes(
    retrieved_nodes
)

print("===== 重排后 =====")

for i, node in enumerate(reordered_nodes):
    print(f"{i+1}. score={node.score:.4f}")
    print(node.text[:50])
    print()


