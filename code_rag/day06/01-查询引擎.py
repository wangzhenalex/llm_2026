from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from base_llm import llm, embed_model

# 加载文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 创建索引对象
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

index.storage_context.persist('test')


index.as_query_engine()

# 从本地加载已存储的索引数据
new_storage_context = StorageContext.from_defaults(persist_dir="test")
new_index = load_index_from_storage(new_storage_context, embed_model=embed_model)

# 查询引擎用来提问
# 检索对应的上下文->组合用户问题+检索的上下文交个LLM，去总结回复
res = new_index.as_query_engine(llm=llm, streaming=True).query("萧炎的爸爸叫什么名字？")
for i in res.response_gen:
    print(i)
print(repr(res))