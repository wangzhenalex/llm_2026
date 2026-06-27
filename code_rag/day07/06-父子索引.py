from llama_index.core import VectorStoreIndex,SimpleDirectoryReader,StorageContext,load_index_from_storage
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import HierarchicalNodeParser,get_leaf_nodes
from llama_index.core.storage.docstore import SimpleDocumentStore
# AutoMergingRetriever 自动合并检索器
from llama_index.core.retrievers import AutoMergingRetriever
# 检索问题查询引擎
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
import os

from base_llm import embed_model, llm

# 1. Chroma 向量数据库
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)
chroma_collection = chroma_client.get_or_create_collection(
    "parent_child_demo"
)

vector_store = ChromaVectorStore(
    chroma_collection=chroma_collection
)

# 2. 判断索引是否存在
if os.path.exists("./storage"):

    print("开始加载索引...")

    # 注意：
    # 不要自己重新 new docstore
    # 要从 persist_dir 自动恢复
    storage_context = StorageContext.from_defaults(
        persist_dir="./storage",
        vector_store=vector_store,
    )
    # 加载索引
    index = load_index_from_storage(
        storage_context=storage_context,
        embed_model=embed_model,
    )
    print("索引加载成功")

else:
    print("开始构建索引...")
    # 3. 加载文档
    documents = SimpleDirectoryReader(
        input_files=["../data_file/小说.txt"]
    ).load_data()
    # 4. 层级切分
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 1024, 512]
    )
    # 5. Ingestion Pipeline
    # 这里只做切分
    # 不提前做 embedding
    pipeline = IngestionPipeline(
        transformations=[
            node_parser,
        ]
    )


    # 6. 生成所有 nodes
    nodes = pipeline.run(
        documents=documents
    )

    # 7. 获取叶子节点
    # 只有 leaf nodes 参与向量化
    leaf_nodes = get_leaf_nodes(nodes)
    # 8. 创建 docstore
    # 保存所有层级节点
    docstore = SimpleDocumentStore()

    docstore.add_documents(nodes)

    # 9. StorageContext
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )

    # 10. 创建索引
    # 这里只会给 leaf_nodes 生成 embedding
    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    # 11. 持久化
    # 会保存：
    # - docstore
    # - index_store
    # - vector_store
    index.storage_context.persist(
        persist_dir="./storage"
    )

    print("索引构建完成")


# 创建检索器
base_retriever = index.as_retriever(
    similarity_top_k=5
)

# 13. AutoMergingRetriever
# 自动向上合并 parent nodes
retriever = AutoMergingRetriever(
    vector_retriever=base_retriever,
    storage_context=index.storage_context,
    verbose=True,
    # 设置阈值
    simple_ratio_thresh=0.5
)


# 14. QueryEngine
query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever,
    llm=llm,
)

# 15. 查询
query = "萧炎父亲是谁"

response = query_engine.query(query)

print("\n================== 回答 ==================\n")
print(response)


# 16. 查看检索结果
nodes = retriever.retrieve(query)

print("\n================== 检索结果 ==================\n")
for node in nodes:
    print(node.model_dump_json(indent=2))
    print()
