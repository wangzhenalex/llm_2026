import asyncio
from pathlib import Path
from typing import Literal

from llama_index.core import (
    SimpleDirectoryReader,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.indices.property_graph import (
    PropertyGraphIndex,
    SchemaLLMPathExtractor,
)
from llama_index.core.ingestion import (
    IngestionPipeline,
    IngestionCache,
)
from llama_index.core.storage.kvstore import SimpleKVStore
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.core.memory import ChatMemoryBuffer

from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore

from base_llm import llm, embed_model

# 全局配置
Settings.llm = llm
Settings.embed_model = embed_model

# Neo4j 配置
graph_store = Neo4jPropertyGraphStore(
    username="neo4j",
    password="12345678",
    url="bolt://localhost:7687",
)

# 文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()

# 摄取缓存
CACHE_PATH = "./cache/cache.json"
cache_file = Path(CACHE_PATH)

if cache_file.is_file():
    print("缓存文件存在")
    kvstore = SimpleKVStore.from_persist_path(CACHE_PATH)
else:
    print("缓存文件不存在")
    kvstore = SimpleKVStore()

cache = IngestionCache(cache=kvstore)


# 图谱约束
entities = Literal[
    "PERSON",
    "FAMILY",
    "PLACE",
    "SKILL",
]

relations = Literal[
    "FATHER_OF",
    "BROTHER_OF",
    "LIVES_IN",
    "HAS_SKILL",
]

validation_schema = [
    ("PERSON", "FATHER_OF", "PERSON"),
    ("PERSON", "BROTHER_OF", "PERSON"),
    ("PERSON", "LIVES_IN", "PLACE"),
    ("PERSON", "HAS_SKILL", "SKILL"),
]


# 图谱路径抽取器
kg_extractor = SchemaLLMPathExtractor(
    llm=llm,
    possible_entities=entities,
    possible_relations=relations,
    kg_validation_schema=validation_schema,
    # 没设定的关系丢弃   True 丢弃
    strict=True,
    # 每个切分的文本抽多少关系出来
    max_triplets_per_chunk=10,
    # 并发数
    num_workers=4,
)

# 文本切分 Pipeline，只缓存切分后的文本片段
split_pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(
            chunk_size=512,
            chunk_overlap=50,
        ),
    ],
    cache=cache,
)

# 图谱抽取 Pipeline，不缓存 EntityNode 和 Relation
kg_pipeline = IngestionPipeline(
    transformations=[
        kg_extractor,
    ],
)

# 文本切分
split_nodes = split_pipeline.run(
    documents=documents,
    show_progress=True
)
print('切分的文档数:', len(split_nodes))
# 保存切分缓存
kvstore.persist(CACHE_PATH)

# 节点生成
nodes = kg_pipeline.run(
    nodes=split_nodes,
    show_progress=True
)

print("节点数量:", len(nodes))

# 构建图索引
index = PropertyGraphIndex(
    nodes=nodes,
    property_graph_store=graph_store,
    llm=llm,
    embed_model=embed_model,
)

print("图谱构建完成")
#
#
# # 聊天记录存储
# CHAT_STORE_PATH = "./cache/chat_store.json"
#
# if Path(CHAT_STORE_PATH).exists():
#     chat_store = SimpleChatStore.from_persist_path(CHAT_STORE_PATH)
#     print("聊天记录恢复成功")
# else:
#     chat_store = SimpleChatStore()
#     print("创建新的聊天记录")
#
# # 聊天记忆
# memory = ChatMemoryBuffer.from_defaults(
#     token_limit=8000,
#     chat_store=chat_store,
#     chat_store_key="user_001"
# )
#
#
# # 聊天引擎
# chat_engine = index.as_chat_engine(
#     memory=memory,
#     similarity_top_k=5,
#     verbose=True,
# )
#
#
# # 多轮聊天
# while True:
#     query = input("\n用户：")
#     if query == "exit":
#         break
#     response = chat_engine.chat(query)
#     print("\nAI：")
#     print(response)
#
#     # 持久化聊天记录
#     chat_store.persist(persist_path=CHAT_STORE_PATH)
#
# # 查看历史记录
# history = memory.get()
# print("\n======聊天历史======")
#
# for msg in history:
#     print(msg.role)
#     print(msg.content)
#     print()
#
#
