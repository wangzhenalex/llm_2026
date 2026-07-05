import asyncio
from base_llm import llm, embed_model
from llama_index.core import Settings, SimpleDirectoryReader
from llama_index.core.indices.property_graph import (
    PropertyGraphIndex,
    ImplicitPathExtractor,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore


Settings.llm = llm


# Neo4j
graph_store = Neo4jPropertyGraphStore(
    username="neo4j",
    password="12345678",
    url="bolt://localhost:7687",
)


# 读取文档
documents = SimpleDirectoryReader(
    input_files=["../data_file/小说.txt"]
).load_data()


# 创建隐式路径提取器
kg_extractor = ImplicitPathExtractor()

splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=50,
    )

# 构建图索引
index = PropertyGraphIndex.from_documents(
    documents,
    embed_model=embed_model,
    property_graph_store=graph_store,
    transformations=[splitter],
    kg_extractors=[kg_extractor],
    show_progress=True,
    # 是否需要对数据进行Embedding
    embed_kg_nodes=True,
)
print("图谱构建完成")
