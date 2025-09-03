import os
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
from langchain_core.prompts import PromptTemplate

from langchain_community.document_loaders import TextLoader

from dotenv import load_dotenv
import os

load_dotenv()

llm = init_chat_model("gpt-4o-mini", model_provider="openai")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vector_store = InMemoryVectorStore(embeddings)

file_paths1 = [
   "cleaned/palio/cosa_e_palio.txt",
   "cleaned/palio/regolamento.txt",
   "cleaned/palio/orari.txt",
   "cleaned/palio/domande.txt",
   "cleaned/palio/sch2025.2.7.txt",
   "cleaned/palio/sch2024.16.8.txt",
    "cleaned/palio/sch2024.4.7.txt",
    "cleaned/palio/sch2023.16.8.txt",
    "cleaned/palio/sch2023.2.7.txt",
    "cleaned/palio/sch2022.17.8.txt"
]

file_paths = [
    "cleaned/cucina/Spaghetti-alla-Carbonara.txt",
    "cleaned/cucina/Polpette-al-sugo.txt",
    "cleaned/cucina/Tiramisu.txt",
    "cleaned/cucina/Impasto-per-pizza.txt",
    "cleaned/cucina/Insalata-di-riso-classica.txt",
    "cleaned/cucina/Spaghetti-all-Amatriciana.txt",
    "cleaned/cucina/Spaghetti-alle-vongole.txt",
    "cleaned/cucina/Filetto-al-pepe-verde.txt",
    "cleaned/cucina/Pollo-alle-mandorle.txt",
    "cleaned/cucina/Focaccia-fugassa-alla-genovese.txt"
]


docs = []
for file_path in file_paths1:
    loader = TextLoader(file_path, encoding="utf-8")
    docs.extend(loader.load())

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)

all_splits = text_splitter.split_documents(docs)

_ = vector_store.add_documents(documents=all_splits)

template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Use three sentences maximum and keep the answer as concise as possible.

{context}

Question: {question}

Helpful Answer:"""
prompt = PromptTemplate.from_template(template)

class State(TypedDict):
    question: str
    context: List[Document]
    answer: str


def retrieve(state: State):
    retrieved_docs = vector_store.similarity_search(state["question"],k=20)
    return {"context": retrieved_docs}


def generate(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    
    # print("=== Contesto passato al modello ===")
    # print(docs_content)
    # print("==================================")
    
    messages = prompt.invoke({"question": state["question"], "context": docs_content})
    response = llm.invoke(messages)
    return {"answer": response.content, 
            "context": state["context"]
            }

graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()