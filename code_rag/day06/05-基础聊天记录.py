from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.core.llms import ChatMessage, MessageRole

#
# # 默认的聊天存储对象  内存
# chat_store = SimpleChatStore()
#
#
# # 创建Memory
# memory = ChatMemoryBuffer(
#     token_limit=1500,   # memory.get() 最多返回约 1500 token 的历史记录，超出会裁剪旧消息
#     chat_store=chat_store,  # 指定聊天记录的存储后端；不指定时默认使用内存中的 SimpleChatStore
#     chat_store_key="user1"  # 在同一个 chat_store 中区分不同用户或不同会话的记忆
# )
#
# # 添加聊天记录
# memory.put(
#     ChatMessage(
#         role=MessageRole.USER,
#         content="我叫张三"
#     )
# )
#
# memory.put(
#     ChatMessage(
#         role=MessageRole.ASSISTANT,
#         content="你好张三"
#     )
# )
#
# # 查看历史
# print(memory.get())
# # 持久化保存
# chat_store.persist("./chat_store.json")


chat_store = SimpleChatStore.from_persist_path(
        "./chat_store.json"
    )
memory = ChatMemoryBuffer(
    token_limit=1500,
    chat_store=chat_store,
    chat_store_key="user1"
)
print(memory.get())
