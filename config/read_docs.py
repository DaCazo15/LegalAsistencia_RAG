from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pathlib import Path

def read_docs():
    path_contratos = Path.cwd() / "contratos"
    if not path_contratos.exists():
        print(f"Error: La carpeta {path_contratos} no existe.")
        return
    loader = PyPDFDirectoryLoader(str(path_contratos)) 
    documentos = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000, 
        chunk_overlap=1000,
        length_function=len,
        separators=["\n\n", "\n", " ", ""] # Mantiene párrafos y cláusulas unidas
    )
    textos = text_splitter.split_documents(documentos)

    if len(textos) > 0: 
        print(f"Se crearon {len(textos)} chunks de texto.")
    else:
        print("No se encontraron documentos válidos para procesar.")
        return

    # Ruta de persistencia organizada
    persist_path = Path.cwd() / "db" / "chroma_db"

    # Inicialización y persistencia de Chroma
    vector_db = Chroma.from_documents(
        embedding=HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base"),
        documents=textos,
        persist_directory=str(persist_path)
    )
    
    print("Base de datos vectorial creada con éxito.")
