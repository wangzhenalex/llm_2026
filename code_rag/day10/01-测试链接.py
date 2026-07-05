from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore

NEO4J_URL = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"
# 测试链接
Neo4jPropertyGraphStore(
    url=NEO4J_URL,
    username=NEO4J_USER,
    password=NEO4J_PASSWORD,
    database="neo4j",
)
