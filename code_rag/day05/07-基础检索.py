from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
# 向量检索器 VectorIndexRetriever
from llama_index.core.retrievers import VectorIndexRetriever
from base_llm import embed_model

documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 创建索引   对文档进行分割   转换成向量   默认存5个内容  文档   向量  index   图结构   图片
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

# 默认使用的是VectorIndexRetriever   向量检索
retriever = index.as_retriever(similarity_top_k=6)
nodes = retriever.retrieve('萧炎的父亲是谁')
# 怎么确定  向量计算方法  llamaindex默认的SimpleVectorStore 用的是余弦相识度   chroma
for node in nodes:
    print('相识度比方:', node.score)
    print('文档内容:', node.text)


# 检索之后   拼接检索的内容   拼接 




