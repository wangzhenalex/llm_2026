import asyncio
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.indices.property_graph import PropertyGraphIndex, DynamicLLMPathExtractor
from llama_index.core.ingestion import IngestionPipeline, IngestionCache
from llama_index.core.storage.kvstore import SimpleKVStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from base_llm import llm, embed_model

# 设置 LLM
Settings.llm = llm


# Neo4j 图存储
graph_store = Neo4jPropertyGraphStore(
    username="neo4j",
    password="12345678",
    url="bolt://localhost:7687",
)

# 文档读取
documents = SimpleDirectoryReader(
    input_files=["../data_file/小说.txt"]
).load_data()

path = "./cache/cache.json"

file_path = Path(path)

if file_path.is_file():
    print("缓存文件存在")
    kvstore = SimpleKVStore.from_persist_path(path)
    cache = IngestionCache(
        cache=kvstore
    )
else:
    print('缓存文件不存在')
    kvstore = SimpleKVStore()
    cache = IngestionCache(
        cache=kvstore
    )

# 摄取器 + 缓存（仅用于分块，提取器单独传给 PropertyGraphIndex）
pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=512, chunk_overlap=50),
    ],
    cache=cache  # 本地缓存，避免重复调用 LLM
)


# 使用摄取器生成节点（自动处理缓存/增量）
nodes = pipeline.run(documents=documents, show_progress=True)

print(f"共处理 {len(nodes)} 个节点")

# 构建 PropertyGraphIndex 并写入 Neo4j（动态提取交由 kg_extractors 处理）
index = PropertyGraphIndex(
    nodes=nodes,
    property_graph_store=graph_store,
    llm=llm,
    embed_model=embed_model,
    kg_extractors=[DynamicLLMPathExtractor(llm=llm)],
)
kvstore.persist(path)

print("图谱处理完成（含缓存增量机制）")

# 创建查询引擎
query_engine = index.as_query_engine(llm=llm)
res = query_engine.query("萧炎的父亲是谁?")
print("回答:", res)


# 使用检索器查看上下文节点
retriever = index.as_retriever()
nodes = retriever.retrieve("萧炎的父亲是谁?")
for node in nodes:
    print("="*50)
    print(node.text)
    print()


