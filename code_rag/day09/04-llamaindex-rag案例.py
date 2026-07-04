from pathlib import Path
import re
import chromadb
from base_llm import embed_model, llm
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.extractors import TitleExtractor
from llama_index.core.ingestion import IngestionCache, IngestionPipeline
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    MarkdownElementNodeParser,
    get_leaf_nodes,
)
from llama_index.core.schema import Document
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.storage.docstore.mongodb import MongoDocumentStore
from llama_index.storage.kvstore.redis import RedisKVStore
from llama_index.vector_stores.chroma import ChromaVectorStore



MD_PATH = Path(
    "output1/2020-03-17__厦门灿坤实业股份有限公司__200512__闽灿坤__2019年__年度报告.pdf/auto/2020-03-17__厦门灿坤实业股份有限公司__200512__闽灿坤__2019年__年度报告.pdf.md"
)
INDEX_ID = "tsannkuen_2019_auto_merging"
PERSIST_DIR = Path("./storage_auto_merging")
RERANK_MODEL_PATH = r"/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-reranker-large"
SIMILARITY_TOP_K = 8
RERANK_TOP_N = 4
AUTO_MERGE_RATIO = 0.5


def index_persisted():
    return (PERSIST_DIR / "index_store.json").exists()

# 创建向量存储
def build_vector_store():
    chroma_client = chromadb.PersistentClient(path="./merging_chroma")
    chroma_collection = chroma_client.get_or_create_collection(
        name="tsannkuen_2019_leaf_nodes"
    )
    return ChromaVectorStore(chroma_collection=chroma_collection)

# 创建存储上下文
def build_storage_context():
    return StorageContext.from_defaults(
        docstore=MongoDocumentStore.from_uri(
            uri="mongodb://127.0.0.1:27017",
            db_name="llama_md_report",
            namespace='merging_docstore',
        ),
        vector_store=build_vector_store(),
        persist_dir=str(PERSIST_DIR) if index_persisted() else None,
    )



def split_by_h1():
    text = MD_PATH.read_text(encoding="utf-8")
    sections = re.split(r"(?=^# )", text, flags=re.MULTILINE)
    results = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        # 提取 H1 标题
        match = re.match(r"^#\s+(.+)", section)
        h1_title = match.group(1).strip() if match else "未知标题"
        results.append(Document(
            text=section,
            metadata={"h1_title": h1_title},
        ))
    return results


def build_pipeline():
    hierarchical_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 512],
        chunk_overlap=20,
    )
    markdown_parser = MarkdownElementNodeParser(
        llm=llm,
        nested_node_parser=hierarchical_parser,
        num_workers=2,
        show_progress=True,
    )
    title_extractor = TitleExtractor(
        llm=llm,
        nodes=5,
        num_workers=2,
        show_progress=True,
    )
    return IngestionPipeline(
        transformations=[
            markdown_parser,
            title_extractor,
        ],
        cache=IngestionCache(
            cache=RedisKVStore(redis_uri="redis://127.0.0.1:6379"),
            collection='ingestion_cache',
        ),
        disable_cache=False,
    )

def parse_nodes():
    documents = split_by_h1()
    pipeline = build_pipeline()
    return list(pipeline.run(documents=documents, show_progress=True))

def build_or_load_index():
    Settings.llm = llm
    Settings.embed_model = embed_model

    storage_context = build_storage_context()
    if index_persisted():
        print(f"加载本地 index: {PERSIST_DIR}")
        index = load_index_from_storage(
            storage_context,
            index_id=INDEX_ID,
            embed_model=embed_model,
        )
        return index

    print("未发现本地 index，开始读取 Markdown 并摄取解析。")
    nodes = parse_nodes()
    leaf_nodes = get_leaf_nodes(nodes)
    # 默认不添加文档  是不会存储文档节点
    storage_context.docstore.add_documents(nodes, allow_update=True)
    print(f"父子全量 nodes 已写入 MongoDB: {len(nodes)}")
    print(f"用于向量索引的 leaf nodes: {len(leaf_nodes)}")
    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        store_nodes_override=True,
        show_progress=True,
    )
    index.set_index_id(INDEX_ID)
    index.storage_context.persist(persist_dir=str(PERSIST_DIR))
    print(f"index 已持久化到: {PERSIST_DIR}")
    return index

def build_auto_merging_retriever(index):
    vector_retriever = index.as_retriever(similarity_top_k=SIMILARITY_TOP_K)
    return AutoMergingRetriever(
        vector_retriever,
        index.storage_context,
        simple_ratio_thresh=AUTO_MERGE_RATIO,
        verbose=True,
    )


def build_reranker():
    return SentenceTransformerRerank(
        model=RERANK_MODEL_PATH,
        top_n=RERANK_TOP_N,
    )


def build_response_synthesizer():
    return get_response_synthesizer(
        llm=llm,
        response_mode="compact",
        verbose=True,
    )

def build_query_engine(retriever):
    reranker = build_reranker()
    response_synthesizer = build_response_synthesizer()
    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=[reranker],
    )


if __name__ == "__main__":
    # 创建索引
    index = build_or_load_index()
    # 创建检索器
    retriever = build_auto_merging_retriever(index)
    # 创建问题查询引擎
    query_engine = build_query_engine(retriever)
    questions = [
        "结合营业收入、净利润和现金流，评价公司2019年的经营质量。",
        "公司2019年的盈利能力变动主要受哪些因素影响？",
        "年报中哪些内容说明公司面临市场竞争风险？",
        "请对比公司2019年和2018年的主要财务指标。",
        "公司2019年的收入结构和业务重点是什么？",
        "从年报看，公司未来发展的主要挑战是什么？",
    ]
    for qa in questions:
        response = query_engine.query(qa)
        print('问题:', qa)
        print('回答:', response)
