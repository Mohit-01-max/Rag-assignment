# RAG Assignment Template

## 1. Problem Statement

### Clear Problem Definition
**Example Problem Statement:**
"Develop a RAG-based system to answer questions about [Domain: e.g., company policies, technical documentation, research papers, etc.]. The system should retrieve relevant context from a knowledge base and generate accurate, contextual responses to user queries."

**Key Questions to Address:**
- What specific problem are you solving?
- Who are the end users?
- What type of questions will the system answer?
- What are the success criteria?

---

## 2. Dataset / Knowledge Source

### Type of Data
- [ ] PDF documents
- [ ] TXT files
- [ ] DOCX files
- [ ] Web pages
- [ ] JSON/CSV structured data
- [ ] Other: _______________

### Data Source
- **Source Type:** Public / Self-created / Organization-specific
- **Dataset Details:**
  - Number of documents: ___
  - Total size: ___ MB/GB
  - Domain: _______________
  - Example sources:
    - Research papers from ArXiv
    - Company documentation
    - Wikipedia articles
    - Product manuals
    - Legal documents

### Data Collection Method
```python
# Example: Web scraping, API calls, local files
# Document your data collection process
```

---

## 3. RAG Architecture

### Block Diagram Components

```
┌─────────────────────────────────────────────────────────────┐
│                     RAG PIPELINE ARCHITECTURE                │
└─────────────────────────────────────────────────────────────┘

INPUT PHASE:
┌──────────────┐
│ User Query   │
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│                    QUERY PROCESSING                          │
│  • Query preprocessing                                       │
│  • Query embedding (same model as documents)                 │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
KNOWLEDGE BASE (Offline):
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Documents   │───▶│   Chunking   │───▶│  Embedding   │
│  (PDF/TXT)   │    │   Strategy   │    │    Model     │
└──────────────┘    └──────────────┘    └──────┬───────┘
                                               │
                                               ▼
                                        ┌──────────────┐
                                        │   Vector DB  │
                                        │ (FAISS/Chroma)│
                                        └──────┬───────┘
                                               │
RETRIEVAL PHASE:                               │
       ┌───────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│              SIMILARITY SEARCH & RETRIEVAL                   │
│  • Cosine similarity / L2 distance                          │
│  • Top-K retrieval (K=3-5)                                  │
│  • (Optional) Reranking                                     │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                  CONTEXT PREPARATION                         │
│  • Retrieved chunks concatenation                           │
│  • Prompt engineering                                       │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
GENERATION PHASE:
┌──────────────────────────────────────────────────────────────┐
│                    LLM GENERATION                            │
│  • Model: GPT-4, Claude, Llama, etc.                        │
│  • Prompt: Query + Context                                  │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────┐
│   Response   │
└──────────────┘
```

### Architecture Details
- **Document Processing:** Loader → Chunker → Embedder
- **Vector Store:** FAISS/Chroma with index type
- **Retrieval:** Similarity search with top-k=5
- **Generation:** LLM with context-aware prompting

---

## 4. Text Chunking Strategy

### Chunking Parameters
```python
CHUNK_SIZE = 512  # tokens or characters
CHUNK_OVERLAP = 50  # tokens or characters
```

### Chunking Method
- [ ] Fixed-size chunking
- [ ] Recursive character splitting
- [ ] Semantic chunking
- [ ] Sentence-based chunking
- [ ] Document structure-aware chunking

### Reason for Chosen Strategy

**Example Justification:**
```
Selected chunk size: 512 tokens
Reason: 
- Balances context preservation with retrieval precision
- Fits within embedding model's context window (512 tokens)
- Small enough for specific retrieval, large enough for context
- Overlap of 50 tokens prevents information loss at chunk boundaries

Chunking method: Recursive Character Text Splitter
Reason:
- Respects document structure (paragraphs, sentences)
- Better semantic coherence than fixed splitting
- Handles various document formats consistently
```

### Chunking Code Example
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)
```

---

## 5. Embedding Details

### Embedding Model Used
**Model Name:** `sentence-transformers/all-MiniLM-L6-v2`
**Alternative options:** 
- OpenAI: `text-embedding-ada-002`
- HuggingFace: `all-mpnet-base-v2`
- Custom: Domain-specific fine-tuned model

### Model Specifications
- **Dimension:** 384 (for all-MiniLM-L6-v2)
- **Max Sequence Length:** 512 tokens
- **Performance:** 
  - Speed: Fast (local inference)
  - Quality: Good for general domain

### Reason for Selection

**Justification:**
```
Model: sentence-transformers/all-MiniLM-L6-v2

Reasons:
1. Open-source and free (no API costs)
2. Fast inference on CPU/GPU
3. Good performance on semantic similarity tasks
4. Lightweight (80MB model size)
5. Well-suited for general domain Q&A
6. 384-dimensional embeddings (good balance)
7. Strong community support and documentation

Trade-offs considered:
- vs OpenAI: Lower cost but slightly lower quality
- vs larger models: Faster but less nuanced
- Sufficient for the problem domain
```

### Embedding Code Example
```python
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embedding_model.encode(chunks)
```

---

## 6. Vector Database

### Vector Store Used
- [x] **FAISS** (Facebook AI Similarity Search)
- [ ] ChromaDB
- [ ] Pinecone
- [ ] Weaviate
- [ ] Qdrant

### Database Configuration
```python
import faiss

# Index type: Flat L2 (exact search)
dimension = 384
index = faiss.IndexFlatL2(dimension)

# Alternative: IVF for large-scale
# nlist = 100
# quantizer = faiss.IndexFlatL2(dimension)
# index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
```

### Justification
```
Selected: FAISS with IndexFlatL2

Reasons:
1. Fast similarity search with exact results
2. Works well offline (no cloud dependency)
3. Efficient memory usage
4. Mature library with good documentation
5. Easy integration with Python ecosystem
6. Suitable for dataset size (<10K documents)

Note: For production with >100K docs, consider IndexIVFFlat or cloud solutions
```

---

## 7. Notebook Implementation

### Required Sections

#### 7.1 Setup & Installation
```python
# Cell 1: Install dependencies
!pip install langchain sentence-transformers faiss-cpu pypdf python-docx

# Cell 2: Imports
import os
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
```

#### 7.2 Data Loading
```python
# Cell 3: Load documents
documents = []
for file in os.listdir('./data'):
    if file.endswith('.pdf'):
        loader = PyPDFLoader(f'./data/{file}')
        documents.extend(loader.load())

print(f"Loaded {len(documents)} documents")
```

#### 7.3 Text Chunking
```python
# Cell 4: Chunk documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")
```

#### 7.4 Embedding & Vector Store
```python
# Cell 5: Create embeddings and vector store
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("./vectorstore")
```

#### 7.5 RAG Pipeline
```python
# Cell 6: Setup retrieval chain
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

llm = OpenAI(temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
)
```

#### 7.6 Test Queries (Minimum 3)

```python
# Cell 7: Test Query 1
query1 = "What is the main topic of the document?"
response1 = qa_chain.run(query1)
print(f"Q: {query1}\nA: {response1}\n")

# Cell 8: Test Query 2
query2 = "Explain [specific concept from your domain]"
response2 = qa_chain.run(query2)
print(f"Q: {query2}\nA: {response2}\n")

# Cell 9: Test Query 3
query3 = "Compare [concept A] and [concept B]"
response3 = qa_chain.run(query3)
print(f"Q: {query3}\nA: {response3}\n")
```

#### 7.7 Evaluation
```python
# Cell 10: Show retrieved context for a query
def show_retrieval_process(query):
    docs = vectorstore.similarity_search(query, k=3)
    print(f"Query: {query}\n")
    print("Retrieved Chunks:")
    for i, doc in enumerate(docs):
        print(f"\nChunk {i+1}:")
        print(doc.page_content[:200] + "...")
        print(f"Source: {doc.metadata}")

show_retrieval_process("Your test query")
```

---

## 8. Future Improvements

### 8.1 Better Chunking
- **Semantic Chunking:** Use LLMs to identify logical boundaries
- **Document-Aware Chunking:** Respect headers, sections, tables
- **Adaptive Chunk Size:** Vary size based on content type
- **Implementation idea:**
  ```python
  from langchain.text_splitter import SemanticChunker
  # Use embeddings to determine semantic boundaries
  ```

### 8.2 Reranking / Hybrid Search
- **Cross-Encoder Reranking:** Re-score retrieved chunks
- **Hybrid Search:** Combine dense (vector) + sparse (BM25) retrieval
- **Implementation:**
  ```python
  from sentence_transformers import CrossEncoder
  reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
  # Score and reorder retrieved chunks
  ```

### 8.3 Metadata Filtering
- **Add Metadata:** Document type, date, author, section
- **Filtered Retrieval:** Search within specific document types
- **Example:**
  ```python
  vectorstore.similarity_search(
      query,
      filter={"document_type": "policy", "year": 2024}
  )
  ```

### 8.4 UI Integration
- **Streamlit/Gradio Interface:** User-friendly chat interface
- **Chat History:** Maintain conversation context
- **Source Display:** Show which documents were used
- **Feedback Loop:** Allow users to rate responses

### 8.5 Additional Improvements
- **Query Expansion:** Rephrase queries for better retrieval
- **Multi-Query Retrieval:** Generate multiple queries from one
- **Contextual Compression:** Remove irrelevant parts from retrieved chunks
- **Evaluation Metrics:** RAGAS, faithfulness, answer relevance
- **Caching:** Speed up repeated queries
- **Error Handling:** Graceful handling of edge cases

---

## 9. README / Report

### Project Overview
```markdown
# RAG System for [Your Domain]

## Overview
This project implements a Retrieval-Augmented Generation (RAG) system 
to answer questions about [domain]. The system combines document 
retrieval with large language models to provide accurate, 
context-aware responses.

## Problem Statement
[Your problem statement here]

## Features
- Document processing (PDF, TXT, DOCX)
- Semantic search using embeddings
- Context-aware answer generation
- [Additional features]

## Architecture
[Brief description or link to architecture diagram]
```

### Tools & Libraries Used
```markdown
## Technologies

### Core Libraries
- **LangChain**: RAG orchestration framework
- **FAISS**: Vector similarity search
- **Sentence-Transformers**: Embedding generation
- **PyPDF/python-docx**: Document loading

### LLM
- OpenAI GPT-4 / Claude / Llama 2
- Temperature: 0 (deterministic)

### Embeddings
- Model: sentence-transformers/all-MiniLM-L6-v2
- Dimension: 384

## Requirements
```
langchain==0.1.0
sentence-transformers==2.2.2
faiss-cpu==1.7.4
pypdf==3.17.0
python-docx==1.1.0
openai==1.0.0
```
```

### Instructions to Run

```markdown
## Setup Instructions

### 1. Clone Repository
```bash
git clone [your-repo-url]
cd rag-assignment
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare Data
- Place your documents in `./data/` folder
- Supported formats: PDF, TXT, DOCX

### 4. Set API Keys (if using OpenAI)
```bash
export OPENAI_API_KEY="your-key-here"
```

### 5. Run Notebook
```bash
jupyter notebook RAG_Implementation.ipynb
```

### 6. (Optional) Run Streamlit UI
```bash
streamlit run app.py
```

## Usage

### Query the System
```python
from rag_system import RAGPipeline

rag = RAGPipeline()
response = rag.query("Your question here")
print(response)
```

### Expected Output
The system will:
1. Retrieve relevant document chunks
2. Generate a context-aware answer
3. Cite source documents
```

---

## 10. Bonus: Streamlit/Gradio UI

### Streamlit App Template
```python
# app.py
import streamlit as st
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="RAG Q&A System", page_icon="🤖")

# Initialize RAG system
@st.cache_resource
def load_rag_system():
    return RAGPipeline()

rag = load_rag_system()

# UI Components
st.title("🤖 RAG-based Q&A System")
st.markdown("Ask questions about the documents in our knowledge base")

# Query input
query = st.text_input("Enter your question:", placeholder="What is...")

if st.button("Get Answer"):
    if query:
        with st.spinner("Searching knowledge base..."):
            response = rag.query(query)
            
            st.subheader("Answer:")
            st.write(response['answer'])
            
            st.subheader("Sources:")
            for i, doc in enumerate(response['source_documents']):
                with st.expander(f"Source {i+1}"):
                    st.write(doc.page_content)
                    st.caption(f"Metadata: {doc.metadata}")
    else:
        st.warning("Please enter a question")

# Sidebar
with st.sidebar:
    st.header("System Info")
    st.write(f"Documents indexed: {rag.get_doc_count()}")
    st.write(f"Embedding model: {rag.embedding_model_name}")
    st.write(f"Vector store: FAISS")
```

### Gradio App Template
```python
# app_gradio.py
import gradio as gr
from rag_pipeline import RAGPipeline

rag = RAGPipeline()

def answer_question(query):
    response = rag.query(query)
    answer = response['answer']
    sources = "\n\n".join([
        f"Source {i+1}: {doc.page_content[:200]}..."
        for i, doc in enumerate(response['source_documents'])
    ])
    return answer, sources

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 RAG Q&A System")
    
    with gr.Row():
        with gr.Column():
            query_input = gr.Textbox(
                label="Your Question",
                placeholder="Enter your question here..."
            )
            submit_btn = gr.Button("Get Answer", variant="primary")
        
    with gr.Row():
        answer_output = gr.Textbox(label="Answer", lines=5)
        sources_output = gr.Textbox(label="Sources", lines=5)
    
    submit_btn.click(
        fn=answer_question,
        inputs=query_input,
        outputs=[answer_output, sources_output]
    )

if __name__ == "__main__":
    demo.launch()
```

---

## Submission Checklist

- [ ] Clear problem statement documented
- [ ] Dataset described with source information
- [ ] RAG architecture diagram created
- [ ] Chunking strategy explained with reasoning
- [ ] Embedding model selected and justified
- [ ] Vector database implemented
- [ ] Jupyter notebook with step-wise code
- [ ] Minimum 3 test queries with outputs
- [ ] Future improvements section completed
- [ ] README with setup instructions
- [ ] (Bonus) UI implementation
- [ ] Code properly commented
- [ ] All outputs visible in notebook

---

## Evaluation Criteria

1. **Completeness** (30%)
   - All required sections present
   - Thorough documentation

2. **Technical Implementation** (40%)
   - Working RAG pipeline
   - Proper chunking and embedding
   - Effective retrieval

3. **Code Quality** (15%)
   - Clean, readable code
   - Proper comments
   - Good organization

4. **Documentation** (15%)
   - Clear explanations
   - Justified design choices
   - Complete README

**Bonus Points:**
- UI implementation (+10%)
- Advanced features (reranking, hybrid search) (+5%)
- Comprehensive evaluation (+5%)

---

## Resources & References

### Documentation
- [LangChain Docs](https://python.langchain.com/)
- [FAISS Documentation](https://faiss.ai/)
- [Sentence Transformers](https://www.sbert.net/)

### Tutorials
- [RAG Tutorial - LangChain](https://python.langchain.com/docs/use_cases/question_answering/)
- [Building RAG Applications](https://www.pinecone.io/learn/retrieval-augmented-generation/)

### Papers
- "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020)

---

**Good luck with your RAG assignment! 🚀**
