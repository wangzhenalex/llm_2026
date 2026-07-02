from pymilvus import connections, utility, Collection, FieldSchema, DataType

# 本地Lite文件，无需端口，自动创建milvus_demo.db
connections.connect(
    alias="default",
    uri="./milvus_demo.db"
)

# 断开连接
connections.disconnect("default")