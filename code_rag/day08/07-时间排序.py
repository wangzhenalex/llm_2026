from datetime import datetime, timedelta
from llama_index.core import VectorStoreIndex, Document
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import TimeWeightedPostprocessor
from base_llm import llm, embed_model

# 1. 构造带时间戳的文档数据
now = datetime.now()
documents = [
    Document(
        text="我们的退货政策是：在30天内可退货。",
        metadata={"created_at": (now - timedelta(days=40)).timestamp()}  # 较早
    ),
    Document(
        text="我们最近更新了退货政策，现在是15天内可退货。",
        metadata={"created_at": (now - timedelta(days=10)).timestamp()}  # 比较新
    ),
    Document(
        text="退货政策是，目前可以20天内可退货",
        metadata={"created_at": (now - timedelta(days=1)).timestamp()}  # 最新
    )
]

# 2. 构建索引和向量检索器
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
retriever = index.as_retriever(similarity_top_k=5)

Time_processor = TimeWeightedPostprocessor(
    time_decay=0.5,
    top_k=3,
    # 如果架构设计之前 就需要确认是否需要加时间排序  所有节点都需要当前键
    last_accessed_key='created_at'
)

query_engine = RetrieverQueryEngine.from_args(
    llm=llm,
    retriever=retriever,
    node_postprocessors=[
        Time_processor
    ]
)


# 5. 用户提问
query = "你们现在的退货政策是怎样的？"
response = query_engine.query(query)
print("回答：", response)

print('=======原始检索=======')
retrieved_nodes = retriever.retrieve(query)
for i, node in enumerate(retrieved_nodes):
    print(f"{i+1}. score={node.score:.4f}")
    print(node.text[:50])
    print()


processed_nodes = Time_processor.postprocess_nodes(retrieved_nodes)

print("\n===== 时间排序节点 =====")
for i, node in enumerate(processed_nodes):
    print(f"{i + 1}. score={node.score:.4f}")
    print(node.text[:50])
    print()
