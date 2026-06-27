from llama_index.core.node_parser import SentenceSplitter

from base_llm import llm, embed_model
from llama_index.core import SimpleDirectoryReader
# SimpleVectorStore 默认的向量存储  存内容当中
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.core.vector_stores.types import VectorStoreQuery

from llama_index.core import StorageContext

# 加载文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
print("-------------------使用最基础的内存向量进行本地存储----------------------")
# # 创建一个最基础的内存向量
vector_store = SimpleVectorStore()
# # 创建一个存储容器
storage_context = StorageContext.from_defaults(vector_store=vector_store)
nodes = SentenceSplitter().get_nodes_from_documents(documents)

# print(nodes)

# 批量生成 embedding
for node in nodes:
    node.embedding = embed_model.get_text_embedding(node.text)

# print(nodes)
storage_context.vector_store.add(nodes)
storage_context.docstore.add_documents(nodes)

storage_context.persist('./storage')





