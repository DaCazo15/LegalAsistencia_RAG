# ⚖️ Sistema RAG — Asistente Legal

Asistente inteligente especializado en **contratos de arrendamiento**, construido con RAG (Retrieval-Augmented Generation). Permite hacer preguntas en lenguaje natural sobre tus contratos en PDF y obtener respuestas precisas basadas únicamente en el contenido de los documentos.

> 📚 Proyecto desarrollado en la **Lección 5** del curso *Crea apps profesionales con LLMs, IA Generativa y Agentes de IA con LangChain, LangGraph y Python* — Santiago Hernández (Udemy)

---

## 🖼️ Demo

```
Usuario: ¿Cuánto paga Juan García de renta mensual?

Asistente: Según el [Fragmento 1] - Fuente: contrato_juan.pdf - Página 2,
el arrendatario Juan García Pérez tiene establecido un importe mensual
de $8,500 MXN, pagaderos los primeros 5 días de cada mes...
```

---

## 🏗️ Arquitectura

```
PDFs de contratos
       │
       ▼
 PyPDFDirectoryLoader
       │
       ▼
RecursiveCharacterTextSplitter
  (chunks: 5000 chars / overlap: 1000)
       │
       ▼
HuggingFace Embeddings
(intfloat/multilingual-e5-base)
       │
       ▼
   ChromaDB ──────────────────────────────────────┐
       │                                           │
       ▼                                           │
 MMR Retriever                                     │
       │                                           │
       ▼                                           │
MultiQueryRetriever                                │
  (3 variaciones del query)                        │
       │                                           │
       ▼                                           │
  LLM Groq                              Contexto recuperado
(llama-3.3-70b-versatile)  ◄───────────────────────┘
       │
       ▼
   Respuesta
```

---

## 📁 Estructura del Proyecto

```
├── app.py                  # Interfaz de usuario (Streamlit)
├── rag_system.py           # Lógica principal del RAG
├── prompts.py              # Plantillas de prompts
├── .env                    # Variables de entorno (API keys)
├── config/
│   ├── config.py           # Parámetros y constantes
│   └── read_docs.py        # Indexación de documentos PDF
├── contratos/              # 📂 Coloca aquí tus PDFs
└── db/
    └── chroma_db/          # Base de datos vectorial (auto-generada)
```

---

## ⚙️ Tecnologías

| Tecnología | Uso |
|---|---|
| [LangChain](https://www.langchain.com/) | Orquestación del pipeline RAG |
| [ChromaDB](https://www.trychroma.com/) | Base de datos vectorial local |
| [HuggingFace](https://huggingface.co/) | Modelo de embeddings multilingüe |
| [Groq](https://groq.com/) | Proveedor del LLM (rápido y gratuito) |
| [Streamlit](https://streamlit.io/) | Interfaz web |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Gestión de variables de entorno |

---

## 🚀 Instalación y Uso

### 1. Clonar el repositorio

```bash
git clone <url-del-repositorio>
cd sistema-rag-legal
```

### 2. Crear entorno virtual

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto:

```env
GROQ_API_KEY="tu_api_key_de_groq"
```

> 🔑 Obtén tu API key gratuita en [console.groq.com](https://console.groq.com)

### 5. Agregar tus contratos

Coloca los archivos PDF de contratos de arrendamiento en la carpeta `/contratos`:

```
contratos/
├── contrato_juan.pdf
├── contrato_maria.pdf
└── ...
```

### 6. Ejecutar la aplicación

```bash
streamlit run app.py
```

> 💡 La primera vez que ejecutes la app, se generará automáticamente la base de datos vectorial en `/db/chroma_db`. Esto puede tardar unos minutos dependiendo de la cantidad de documentos.

---

## 🔍 Cómo funciona el Retriever

El sistema utiliza dos técnicas combinadas para maximizar la calidad de los fragmentos recuperados:

### MMR — Maximal Marginal Relevance
Balancea relevancia y diversidad al seleccionar fragmentos, evitando devolver información repetida.

| Parámetro | Valor | Descripción |
|---|---|---|
| `search_type` | `mmr` | Algoritmo de búsqueda |
| `k` | `2` | Fragmentos finales devueltos |
| `lambda_mult` | `0.7` | 70% relevancia / 30% diversidad |
| `fetch_k` | `20` | Candidatos evaluados antes del filtro MMR |

### MultiQueryRetriever
Genera automáticamente **3 variaciones** de la pregunta original para ampliar el recall de la búsqueda.

```
Query original: "¿Cuánto paga Juan de renta?"

Variaciones generadas:
  → "¿Cuál es el importe mensual de arrendamiento de Juan?"
  → "Monto a pagar por el arrendatario Juan"
  → "Precio del alquiler según contrato de Juan"
```

---

## 🤖 Modelos Utilizados

| Modelo | Proveedor | Uso |
|---|---|---|
| `intfloat/multilingual-e5-base` | HuggingFace | Generación de embeddings |
| `llama-3.3-70b-versatile` | Groq | Generación de respuestas |

---

## 📋 Requisitos

```
langchain
langchain-chroma
langchain-groq
langchain-huggingface
langchain-community
langchain-text-splitters
streamlit
python-dotenv
chromadb
pypdf
```

---

## ⚠️ Limitaciones Conocidas

- El sistema responde **únicamente** con información contenida en los PDFs cargados.
- No tiene **memoria conversacional** — cada pregunta es independiente del historial.
- `RETRIEVER_SEARCH_K = 2` puede ser insuficiente para preguntas complejas que requieran más contexto.

---

## 📄 Licencia

Proyecto educativo desarrollado con fines de aprendizaje en el marco del curso de Udemy.
