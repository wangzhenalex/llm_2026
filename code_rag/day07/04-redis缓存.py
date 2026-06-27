from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.extractors import SummaryExtractor
from llama_index.core.ingestion import IngestionPipeline, IngestionCache
from llama_index.storage.kvstore.redis import RedisKVStore
from base_llm import llm, embed_model


# # 创建 Redis KVStore
kvstore = RedisKVStore.from_host_and_port(
    host="localhost",
    port=6379
)
#
# # 创建 IngestionCache
cache = IngestionCache(
    cache=kvstore
)
#
#
# # 创建 Pipeline
pipeline = IngestionPipeline(
    transformations=[
        # 文本切分
        SentenceSplitter(),
        # 摘要提取
        SummaryExtractor(
            llm=llm,
            summaries=["self"]
        )
    ],
    cache=cache
)
#
# # 读取文档
documents = SimpleDirectoryReader(
    input_files=["../data_file/小说.txt"]
).load_data()


# 第一次运行
print("===== 第一次运行 =====")

nodes = pipeline.run(
    documents=documents
)

print(f"节点数量: {len(nodes)}")


# 查看metadata
for node in nodes[:2]:
    print(repr(node))
    print()


print("\n===== 第二次运行（命中缓存） =====")

nodes = pipeline.run(
    documents=documents
)

print(f"节点数量: {len(nodes)}")




# print("----------------------直接查询 Redis 数据库----------------------")
# import redis
#
# redis_client = redis.Redis(host='127.0.0.1', port=6379, decode_responses=True, charset="utf-8")
#
# # 查看所有 keys
# all_keys = redis_client.keys("llama_cache")
# print(f"Redis 中的所有相关 keys: {len(all_keys)} 个")
#
# # 查看前几个 key 的内容
# for key in all_keys[:3]:
#     value = redis_client.hgetall(key)
#     print(f"Key: {key}")
#     for k, v in value.items():
#         # 将存储的内容进行转义
#         print(f"Value: {v.encode('utf-8').decode('unicode_escape')}")
#     print("-" * 30)