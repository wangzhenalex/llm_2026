
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import SimpleDirectoryReader

# 加载文件
documents = SimpleDirectoryReader(input_files=['../data_file/公司规章制度.txt']).load_data()
# 进行切片
parse = SentenceSplitter()
nodes = parse.get_nodes_from_documents(documents)
# print(nodes)
for node in nodes:
    print(node.model_dump_json(indent=2))
    print('*' * 100)


# llamaindex  分割的节点   Textnode   imagesNode   indexnode



