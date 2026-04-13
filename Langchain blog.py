import os
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.tools import tool

# 1. LLMs and Chat Models 
model_id = "google/gemma-2b-it"
llm = HuggingFacePipeline.from_model_id(
    model_id=model_id,
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 512, "temperature": 0.7}
)

# 2. Document Loaders & Indexes (Vector Stores)
loader = TextLoader("./knowledge_base.txt") 
documents = loader.load()

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# 3. Tools
@tool
def get_system_time(query: str):
    """Returns the current system time. Use this when the user asks for time."""
    import datetime
    return str(datetime.datetime.now())

tools = [get_system_time]

# 4. Prompts and Prompt Templates
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use tools if necessary."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# 5. Memory
chat_history = [
    HumanMessage(content="Hi, I'm Gemini."),
    AIMessage(content="Hello Gemini! How can I help you today?")
]

# 6. Agents
from langchain.agents import 
agent = create_react_agent(llm, tools, prompt_template)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 7. Chains 
question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

response = agent_executor.invoke({
    "input": "What time is it, and what does my document say about AI?",
    "chat_history": chat_history
})

print(response["output"])