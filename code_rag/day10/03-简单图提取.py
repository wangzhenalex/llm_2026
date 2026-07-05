import asyncio
from llama_index.core import SimpleDirectoryReader
from llama_index.core.indices.property_graph import (
    PropertyGraphIndex,
    SimpleLLMPathExtractor,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from neo4j import GraphDatabase

from base_llm import llm, embed_model


# Neo4j
graph_store = Neo4jPropertyGraphStore(
    username="neo4j",
    password="12345678",
    url="bolt://localhost:7687",
)


# 判断 Neo4j 是否已有图数据
def graph_exists():
    driver = GraphDatabase.driver(
        "bolt://localhost:7687",
        auth=("neo4j", "12345678"),
    )
    with driver.session() as session:
        result = session.run(
            """
            MATCH (n)
            RETURN count(n) AS cnt
            """
        )
        count = result.single()["cnt"]

    driver.close()
    return count > 0


# 已存在图谱
if graph_exists():

    print("发现已有图谱，直接加载...")

    index = PropertyGraphIndex.from_existing(
        property_graph_store=graph_store,
        llm=llm,
        embed_model=embed_model,
    )

# 第一次构建图谱
else:

    print("未发现图谱，开始构建...")
    splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=50,
    )
    documents = SimpleDirectoryReader(
        input_files=["../data_file/小说.txt"]
    ).load_data()

    kg_extractor = SimpleLLMPathExtractor(
        llm=llm,
        max_paths_per_chunk=10,
    )
    # 创建索引
    index = PropertyGraphIndex.from_documents(
        documents,
        llm=llm,
        embed_model=embed_model,
        transformations=[splitter],
        property_graph_store=graph_store,
        kg_extractors=[kg_extractor],
        show_progress=True,
        embed_kg_nodes=True,

    )

    print("图谱构建完成")


# 创建查询引擎
question = '萧炎的父亲是谁?'
query_engine = index.as_query_engine(llm=llm)
res = query_engine.query(question)
print(res)


# 创建检索器
retriever = index.as_retriever()
nodes = retriever.retrieve(question)
for node in nodes:
    print(node.model_dump_json(indent=2))
    print()
