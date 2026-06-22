from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

import os
import streamlit as st
from dotenv import load_dotenv

from config.config import *
from config.read_docs import read_docs
from prompts import  *

load_dotenv()

if not os.path.exists(VECTORSTORE_PERSIST_DIRECTORY):
  read_docs()

@st.cache_resource
def inicialize_rag_system():
  vectorstore = Chroma(
    embedding_function=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL),
    persist_directory=VECTORSTORE_PERSIST_DIRECTORY
  )

  llm = ChatGroq(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

  # MMR (Maximal MArginal Relevance)
  base_retriever = vectorstore.as_retriever(
    search_type=RETRIEVER_SEARCH_TYPE, 
    search_kwargs={
      "k": RETRIEVER_SEARCH_K, 
      "lambda_mult": RETRIEVER_LAMBDA,
      "fetch_k": RETRIEVER_FETCH_K
    }
  )

  multi_query_prompt = PromptTemplate.from_template(MULTI_QUERY_PROMPT)
  multi_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever, 
    llm=llm,
    prompt=multi_query_prompt
  )

  prompt = PromptTemplate.from_template(RAG_TEMPLATE)

  def format_docs(docs):
    formatted = []
    for i, doc in enumerate(docs, 1):
      
      header = f"[Fragmento {i}]"
      
      if doc.metadata:
        if 'source' in doc.metadata:
          source = os.path.basename(doc.metadata['source'])
          header += f" - Fuente: {source}"
        if 'page' in doc.metadata:
          header += f" - Pagina: {doc.metadata['page']}"
      content = doc.page_content.strip()
      formatted.append(f"{header}\n{content}")
    return "\n\n".join(formatted)


  rag_chain = (
    {
      "context" : multi_retriever | format_docs,
      "question" : RunnablePassthrough()
    } 
    | prompt 
    | llm 
    | StrOutputParser()
  )

  return rag_chain, multi_retriever

def query_rag(question):
  try:
    rag_chain, retriever = inicialize_rag_system()

    docs = retriever.invoke(question)

    response = rag_chain.invoke(question)

    docs_info = []
    for i, doc in enumerate(docs[:RETRIEVER_SEARCH_K], 1):
      doc_info = {
        "fragmento" : i,
        "contenido" : f"{doc.page_content[:1000]}..." if len(doc.page_content) > 1000 else doc.page_content,
        "fuente" : os.path.basename(doc.metadata.get('source', 'Desconocido')),
        "pagina" : doc.metadata.get('page', 'N/A')
      }
      docs_info.append(doc_info)  
    
    return response, docs_info
  except Exception as e:
    error_msg = f"Error al realizar la consulta: \n{str(e)}"
    print(error_msg)
    return error_msg, []

def get_retriever_info():
  """Obtine informacion sobre la configuracion de retriever"""

  return{
    "tipo": f"{RETRIEVER_SEARCH_TYPE.upper()}",
    "documentos": RETRIEVER_SEARCH_K,
    "diversidad": RETRIEVER_LAMBDA,
    "candidatos": RETRIEVER_FETCH_K,
    "umbral": None,
  }
