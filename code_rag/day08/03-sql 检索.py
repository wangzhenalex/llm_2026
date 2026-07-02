from sqlalchemy import create_engine

from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from base_llm import llm, embed_model


# MySQL
engine = create_engine(
    "mysql+pymysql://root:root@localhost/spiders"
)

sql_database = SQLDatabase(engine)

# Query Engine
query_engine = NLSQLTableQueryEngine(
    sql_database=sql_database,
    tables=["ali"],
    llm=llm,
    context_query_kwargs={
            "ali": "存储阿里的公司招聘岗位信息，包括城市、岗位名称、公司等"
        },
    # 当表多了之后, 需要问题匹配表
    embed_model=embed_model,
    verbose=True
)


question = '西安有那些岗位?'
response = query_engine.query(question)

print("\n回答：")
print(response)

print("\nSQL：")
print(response.metadata)
