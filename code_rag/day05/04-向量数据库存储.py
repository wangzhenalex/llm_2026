from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from base_llm import llm, embed_model
import chromadb
#
#
# # 加载文档
# documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
#
# print("---------------使用chroma进行存储向量--------------------")
# # 创建客户端和新的集合
# # chroma_client = chromadb.Ephem =eralClient()  # 创建一个内存对象
# chroma_client = chromadb.PersistentClient("./chroma_db")  # 创建一个本地存储的对象
# chroma_collection = chroma_client.get_or_create_collection("quickstart")
#
#
# # 设置ChromaVectorStore并加载数据
# vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
#
# Storage_Context = StorageContext.from_defaults(vector_store=vector_store)
#
# # 创建索引  VectorStoreIndex 默认的索引工具
# index = VectorStoreIndex.from_documents(documents, storage_context=Storage_Context, embed_model=embed_model)
#
# # 创建检索器   向量检索
# res = index.as_retriever().retrieve('萧炎妹妹是谁')
# print(res)



print("---------------使用chroma获取存储向量--------------------")
chroma_client = chromadb.PersistentClient("./chroma_db")  # 创建一个本地存储的对象
chroma_collection_new = chroma_client.get_collection("quickstart")
vector_store_new = ChromaVectorStore(chroma_collection=chroma_collection_new)
# 加载索引（只恢复索引结构，不重新写入）
index_new = VectorStoreIndex.from_vector_store(
    vector_store=vector_store_new,
    embed_model=embed_model  # 必须与原来用的一致
)

# 可以开始查询
query_retriever = index_new.as_retriever()
response = query_retriever.retrieve("萧炎的妹妹是谁？")
print(response)

