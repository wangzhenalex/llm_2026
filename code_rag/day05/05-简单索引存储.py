from llama_index.core import SimpleDirectoryReader
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core import VectorStoreIndex
from base_llm import llm, embed_model


#
#
# # 加载文档
# documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
#
# # 创建索引
# index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
#
#
# index.storage_context.persist('./index_data')
#
#
# # 创建检索器
# retriever = index.as_retriever()
# print(retriever.retrieve('萧炎父亲是谁?'))

# 从本地加载索引数据

Storage_Context = StorageContext.from_defaults(persist_dir='./index_data')
index = load_index_from_storage(Storage_Context, embed_model=embed_model)
print(index.as_retriever().retrieve('萧炎父亲是谁?'))









