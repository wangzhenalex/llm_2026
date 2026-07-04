from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from base_llm import embed_model, llm
from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker



documents = SimpleDirectoryReader(
    input_files=["../data_file/公司规章制度.txt"]
).load_data()

parser = SentenceSplitter(
    chunk_size=300,
    chunk_overlap=50
)

index = VectorStoreIndex(
    parser.get_nodes_from_documents(documents),
    embed_model=embed_model
)

retriever = index.as_retriever(similarity_top_k=15)  # 先多召回15条

# 重排序模型
reranker = FlagEmbeddingReranker(
    # 排序模型   
    model=r'/Users/zhenwang/Documents/LLM_2026/Local_model/BAAI/bge-reranker-large',
    top_n=5
)

query_engine = RetrieverQueryEngine.from_args(
    llm=llm,
    retriever=retriever,

    node_postprocessors=[
        reranker
    ]
)


query = "公司上下班时间"
response = query_engine.query(query)
print("==== LLM回答 ====")
print(response)


nodes = retriever.retrieve(query)
print("\n==== 检索节点分数 ====")
for node in nodes:
    print(f"Score: {node.score:.3f} | Text: {node.text[:100]}...")


print('==== 重排节点 ====')
rerank_nodes = reranker.postprocess_nodes(
    nodes,
    query_str=query
)
for i, node in enumerate(rerank_nodes):
    print(f"{i+1}. score={node.score}")
    print(node.text[:100])
    print()


