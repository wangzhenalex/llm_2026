import os

import chromadb
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

from base_llm import embed_model, llm

# 索引和 DocStore 的持久化路径
PERSIST_DIR = "./storage"
DOCSTORE_PATH = "./storage/docstore.json"

# 使用本地 Chroma 作为向量库
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("hybrid_demo")
vector_store = ChromaVectorStore(chroma_collection=collection)


# 本地没有索引时，读取文档并重新构建索引
if not os.path.exists(PERSIST_DIR):
    print("首次构建索引...")

    documents = SimpleDirectoryReader(
        input_files=["../data_file/deepseek介绍.txt"]
    ).load_data()

    # 将文档切分成节点，方便向量检索和关键词检索使用
    splitter = SentenceSplitter()
    # 为什么先分割成节点
    nodes = splitter.get_nodes_from_documents(documents)

    # DocStore 保存节点原文，BM25 检索依赖这里的数据
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    docstore.persist(persist_path=DOCSTORE_PATH)

    # StorageContext 统一管理向量库和文档存储
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )

    # 构建向量索引并写入本地存储
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    index.storage_context.persist(persist_dir=PERSIST_DIR)

    print("索引构建完成")

else:
    # 本地已有索引时，直接加载持久化数据
    print("检测到本地索引，直接加载...")

    docstore = SimpleDocumentStore.from_persist_path(DOCSTORE_PATH)
    storage_context = StorageContext.from_defaults(
        persist_dir=PERSIST_DIR,
        vector_store=vector_store,
        docstore=docstore,
    )

    index = load_index_from_storage(
        storage_context=storage_context,
        embed_model=embed_model,
    )


# 向量检索负责语义相似度召回
vector_retriever = index.as_retriever(similarity_top_k=7)


# BM25 检索负责关键词匹配召回   词频检索
bm25_retriever = BM25Retriever.from_defaults(
    docstore=docstore,
    similarity_top_k=7,
)

retriever = QueryFusionRetriever(
    retrievers=[
        vector_retriever,
        bm25_retriever
    ],
    llm=llm,
    num_queries=1,
    similarity_top_k=5,
    # rrf   重排
    mode='reciprocal_rerank',
    retriever_weights=[0.7, 0.3]
)


# 测试查询文本  Alexander     Wang     对    deepseek的     评价
query = "Alexander Wang 对ds的评价"

print("\nbm25检索" + "=" * 50)
# 适合检索   行业缩写   python    py  代码
vector_res = bm25_retriever.retrieve(query)
for vector_node in vector_res:
    print(f"score: {vector_node.score}")
    print(vector_node.text[:500])

print("\n向量检索" + "=" * 50)
vector_res = vector_retriever.retrieve(query)
for vector_node in vector_res:
    print(f"score: {vector_node.score}")
    print(vector_node.text[:500])

print("\n混合检索" + "=" * 50)
fusion_results = retriever.retrieve(query)
for node in fusion_results:
    print(f"score: {node.score}")
    print(node.text[:500])



# 使用融合检索结果作为上下文，让大模型生成最终回答
print("\n模型回复" + "=" * 50)
query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever,
    llm=llm,
)

res = query_engine.query(query)
print(res)

