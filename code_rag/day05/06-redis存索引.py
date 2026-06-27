import chromadb
import redis

from llama_index.core import SimpleDirectoryReader, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import StorageContext
from llama_index.storage.index_store.redis import RedisIndexStore
from llama_index.storage.docstore.redis import RedisDocumentStore
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

from base_llm import llm, embed_model

#
# chroma_client = chromadb.PersistentClient("./chroma_test")  # 创建一个本地存储的对象
# chroma_collection = chroma_client.get_or_create_collection("test")
# # 设置ChromaVectorStore并加载数据
# vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
# # 重新加载文档（确保数据新鲜）
# documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# nodes = SentenceSplitter().get_nodes_from_documents(documents)
#
# # 创建存储组件
# storage_context = StorageContext.from_defaults(
#     index_store=RedisIndexStore.from_host_and_port(
#         host="127.0.0.1", port=6379, namespace="novel_index"
#     ),
#     docstore=RedisDocumentStore.from_host_and_port(
#         host="127.0.0.1", port=6379, namespace="novel_docs"
#     ),
#     vector_store=vector_store
# )
#
#
# # 创建索引
# index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
# index.storage_context.docstore.add_documents(nodes)
#
#
# # 创建检索器
# retriever_data = index.as_retriever(similarity_top_k=2).retrieve('古河是个什么样的人')
# print(retriever_data)
#
# #
# # 创建查询引擎
# res = index.as_query_engine(llm=llm).query('古河是个什么样的人')
# print(res)





# 重新加载修复
# 创建相同配置的存储上下文
chroma_client = chromadb.PersistentClient("./chroma_test")  # 创建一个本地存储的对象
chroma_collection_new = chroma_client.get_collection("test")
vector_store_new = ChromaVectorStore(chroma_collection=chroma_collection_new)
storage_context = StorageContext.from_defaults(
    index_store=RedisIndexStore.from_host_and_port(
        host="127.0.0.1", port=6379, namespace="novel_index"
    ),
    docstore=RedisDocumentStore.from_host_and_port(
        host="127.0.0.1", port=6379, namespace="novel_docs"
    ),
    vector_store=vector_store_new
)

# 加载索引
loaded_index = load_index_from_storage(storage_context, embed_model=embed_model)

# 测试查询
response = loaded_index.as_query_engine(llm=llm).query("萧炎父亲是谁?")
print(f"加载成功！查询结果: {response}")



# HMSET "novel_index/index" "5047f9af-3271-47e5-b519-44959b5960f1" "{\"__type__\": \"vector_store\", \"__data__\": \"{\\"index_id\\": \\"5047f9af-3271-47e5-b519-44959b5960f1\\", \\"summary\\": null, \\"nodes_dict\\": {}, \\"doc_id_dict\\": {}, \\"embeddings_dict\\": {}}\"}"

