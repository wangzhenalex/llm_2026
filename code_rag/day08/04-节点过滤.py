from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from base_llm import embed_model, llm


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

# 检索多个内容
retriever = index.as_retriever(similarity_top_k=15)  # 先多召回15条

# 小于0.7分的   直接过滤   医学
similarity_processor = SimilarityPostprocessor(similarity_cutoff=0.7)

query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever,
    llm=llm,
    node_postprocessors=[
        similarity_processor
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

print("\n==== 节点后处理器处理后的 ====")
res = similarity_processor.postprocess_nodes(nodes)
print(res)





