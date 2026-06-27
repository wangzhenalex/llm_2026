from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core import StorageContext


# 加载文档
documents = SimpleDirectoryReader(input_files=["../data_file/小说.txt"]).load_data()
# 解析成节点
nodes = SentenceSplitter().get_nodes_from_documents(documents)
print(nodes)

doc_store = SimpleDocumentStore()
doc_store.add_documents(nodes)

Storage_Context = StorageContext.from_defaults(docstore=doc_store)

# 文件加载到本地
Storage_Context.persist('./doc')

Storage_Context = StorageContext.from_defaults(persist_dir='./doc')
print(Storage_Context.docstore.docs)















