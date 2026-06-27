from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from base_llm import llm, embed_model

documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
index.storage_context.persist('test')
res = index.as_query_engine(llm=llm).query('萧炎的父亲叫什么名字')
print(res)



