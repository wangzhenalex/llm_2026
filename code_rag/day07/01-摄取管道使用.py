from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.extractors import (
    TitleExtractor,
)

from base_llm import embed_model, llm

# 定义数据连接器去读取数据
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 定义文本分割器
text_splitter = SentenceSplitter(chunk_size=256, chunk_overlap=30)


# 提取器  元数据添加一个标题   论文    书籍    前面5页     可以把元数据  进行转换向量
title_extractor = TitleExtractor(nodes=5, node_template="请为以下文档生成一个简洁的标题: {context_str}", num_workers=5, llm=llm)

# 封装成管道     按照管道顺序执行
Pipeline = IngestionPipeline(
    transformations=[text_splitter, embed_model, title_extractor]
)



nodes = Pipeline.run(documents=documents)
print(nodes)

for node in nodes:
    print(node.model_dump_json(indent=2))


index = VectorStoreIndex(nodes, embed_model=embed_model)
print(index.as_retriever().retrieve('萧炎的父亲是谁?'))

