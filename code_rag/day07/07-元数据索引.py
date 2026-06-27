from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterCondition
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.extractors import (
    TitleExtractor,
    QuestionsAnsweredExtractor,
    KeywordExtractor,
)

import chromadb
import os

from base_llm import embed_model, llm

# ====================== Chroma 配置 ======================
chroma_client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = chroma_client.get_or_create_collection("parent_child_demo")

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# ====================== 索引加载或构建 ======================
if os.path.exists("./storage"):
    print("开始加载索引...")
    storage_context = StorageContext.from_defaults(
        persist_dir="./storage",
        vector_store=vector_store,
    )
    index = load_index_from_storage(
        storage_context=storage_context,
        embed_model=embed_model,
    )
    print("索引加载成功")

else:
    print("开始构建索引...")

    # 加载文档
    documents = SimpleDirectoryReader(
        input_files=["../data_file/小说.txt"]
    ).load_data()

    # 为文档添加基础元数据
    for doc in documents:
        doc.metadata.update({
            "file_name": "斗破苍穹",
            "doc_type": "novel",
            "language": "zh",
            "category": "玄幻"  # 可根据实际情况修改
        })

    # 层级节点解析器
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 512, 128]
    )
    question_prompt_template = """
    以下是参考内容：
    {context_str}

    请根据上述上下文信息，生成 {num_questions} 个该内容能够具体回答的问题，这些问题的答案最好是该内容独有的，不容易在其他地方找到。

    你也可以参考上下文中可能提供的更高层次的总结信息，结合这些总结，尽可能生成更优质、更具有针对性的问题。请用中文输出！
    """
    # 元数据提取器
    extractors = [
        TitleExtractor(nodes=5, llm=llm),  # 提取标题
        QuestionsAnsweredExtractor(questions=3, prompt_template=question_prompt_template, llm=llm),  # 提取可回答的问题
        KeywordExtractor(keywords=10, llm=llm),  # 提取关键词
    ]

    # Ingestion Pipeline
    pipeline = IngestionPipeline(
        transformations=[
            node_parser,
            *extractors,  # 自动添加 metadata
        ]
    )

    nodes = pipeline.run(documents=documents)

    # 获取叶子节点（用于向量索引）
    leaf_nodes = get_leaf_nodes(nodes)

    # Docstore 保存所有层级节点（含 metadata）
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    # StorageContext
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )

    # 创建索引（仅叶子节点向量化）
    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )

    # 持久化
    index.storage_context.persist(persist_dir="./storage")
    print("索引构建完成")



# ====================== 支持元数据过滤的 QueryEngine ======================
def create_query_engine(book_name):
    # 加上元数据过滤
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="file_name", value=book_name),
            MetadataFilter(key="doc_type", value="novel"),
        ],
        # 过滤条件  与或非
        condition=FilterCondition.AND
    )
    # ====================== 创建 Retriever ======================
    base_retriever = index.as_retriever(
        similarity_top_k=8,
        filters=filters  # 支持传入 metadata filters
    )

    retriever = AutoMergingRetriever(
        vector_retriever=base_retriever,
        storage_context=index.storage_context,
        verbose=True,
        simple_ratio_thresh=0.5
    )
    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=llm,
    )


query = "萧炎父亲是谁"
if "萧炎" in query:
    book_name = "斗破苍穹"

response_filtered = create_query_engine(book_name).query(query)
print("\n=== 带元数据过滤的回答 ===")
print(response_filtered)


print("\n=== 检索数据 ===")
ret_nodes = create_query_engine(book_name).retrieve("萧炎父亲是谁")
for no in ret_nodes:
    print(repr(no))
    print()
