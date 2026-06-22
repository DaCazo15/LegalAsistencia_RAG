# Archivo encargado de configurar los parámetros necesarios para la ejecución del proyecto

from pathlib import Path

#Embeddings
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

#LLMs
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0

#path vectorstore
VECTORSTORE_PERSIST_DIRECTORY = str(Path.cwd() / "db" / "chroma_db")

#retriever
RETRIEVER_SEARCH_TYPE = "mmr" # similarity
RETRIEVER_SEARCH_K = 2 # Cuantos documentos va a recuperar el retriever
RETRIEVER_LAMBDA = 0.7 # Cuanto peso le doy a la relevancia vs la diversidad. Si es 1, relevancia. Si es 0, diversidad. Si es 0.5, ambos factores.
RETRIEVER_FETCH_K = 20 # Cuantos documentos va a recuperar el retriever antes de aplicar MMR. Solo se usa si el search_type es MMR. 
