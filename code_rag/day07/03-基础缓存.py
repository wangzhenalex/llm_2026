from llama_index.core import SimpleDirectoryReader
from llama_index.core.extractors import TitleExtractor
from llama_index.core.node_parser import SentenceSplitter

from llama_index.core.ingestion import (
    IngestionPipeline,
    IngestionCache
)

from llama_index.core.storage.kvstore import SimpleKVStore

from base_llm import llm
#
#
# # 创建KVStore
# kvstore = SimpleKVStore()
#
#
# # # 创建Cache
# cache = IngestionCache(
#     cache=kvstore
# )
#
# # # 创建Pipeline
# pipeline = IngestionPipeline(
#     transformations=[
#         SentenceSplitter(),
#         TitleExtractor(
#             llm=llm,
#             nodes=5
#         ),
#     ],
#     cache=cache
# )
#
#
# # 读取文档
# documents = SimpleDirectoryReader(
#     input_files=["../data_file/小说.txt"]
# ).load_data()
#
#
# # 第一次运行
# nodes = pipeline.run(
#     documents=documents
# )
#
# print("第一次运行完成")
#
#
# # 保存缓存
# kvstore.persist(
#     "./cache/cache.json"
# )
#
# print("缓存已保存")




# 加载本地缓存
kvstore = SimpleKVStore.from_persist_path(
    "./cache/cache.json"
)

cache = IngestionCache(
    cache=kvstore
)


# 创建Pipeline
pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(),
        TitleExtractor(
            llm=llm,
            nodes=5
        ),
    ],
    cache=cache
)
documents = SimpleDirectoryReader(
    input_files=["../data_file/小说.txt"]
).load_data()
print(documents)

nodes = pipeline.run(
    documents=documents
)

print("第二次运行完成")

#
# 哈希值  = Document_object  +  SentenceSplitter(
#             chunk_size=300,
#             chunk_overlap=50
#         )


# 哈希值 = node  + TitleExtractor(
#             llm=llm,
#             nodes=6
#         )