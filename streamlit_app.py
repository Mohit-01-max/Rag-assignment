# Streamlit RAG Application
# app.py

import streamlit as st
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os

# Page configuration
st.set_page_config(
    page_title="RAG Q&A System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stTextInput>div>div>input {
        font-size: 1.1rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Configuration
CONFIG = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
    'top_k': 3,
    'temperature': 0
}

@st.cache_resource
def load_embedding_model():
    """Load and cache the embedding model"""
    return HuggingFaceEmbeddings(
        model_name=CONFIG['embedding_model'],
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

def process_documents(uploaded_files):
    """Process uploaded documents and create vector store"""
    
    with st.spinner("Processing documents..."):
        # Save uploaded files temporarily
        docs = []
        for uploaded_file in uploaded_files:
            file_path = f"./temp_{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Load document based on type
            if uploaded_file.name.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            elif uploaded_file.name.endswith('.txt'):
                loader = TextLoader(file_path)
            else:
                st.warning(f"Unsupported file type: {uploaded_file.name}")
                continue
            
            docs.extend(loader.load())
            os.remove(file_path)  # Clean up
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CONFIG['chunk_size'],
            chunk_overlap=CONFIG['chunk_overlap'],
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(docs)
        
        # Create embeddings and vector store
        embeddings = load_embedding_model()
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        return vectorstore, len(docs), len(chunks)

def create_qa_chain(vectorstore):
    """Create the QA chain"""
    
    # Custom prompt
    prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer: """
    
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Initialize LLM
    llm = OpenAI(temperature=CONFIG['temperature'])
    
    # Create chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": CONFIG['top_k']}),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )
    
    return qa_chain

# Main UI
st.markdown("<h1 class='main-header'>🤖 RAG-based Q&A System</h1>", unsafe_allow_html=True)
st.markdown("Upload documents and ask questions to get AI-powered answers with source citations.")

# Sidebar
with st.sidebar:
    st.header("📚 Document Upload")
    
    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="Upload PDF or TXT files to create your knowledge base"
    )
    
    if uploaded_files:
        if st.button("Process Documents", type="primary"):
            vectorstore, num_docs, num_chunks = process_documents(uploaded_files)
            st.session_state.vectorstore = vectorstore
            st.session_state.qa_chain = create_qa_chain(vectorstore)
            
            st.success(f"✅ Processed {num_docs} documents into {num_chunks} chunks!")
    
    st.divider()
    
    # System Info
    st.header("⚙️ System Configuration")
    st.write(f"**Chunk Size:** {CONFIG['chunk_size']}")
    st.write(f"**Overlap:** {CONFIG['chunk_overlap']}")
    st.write(f"**Top-K Retrieval:** {CONFIG['top_k']}")
    st.write(f"**Embedding Model:** {CONFIG['embedding_model'].split('/')[-1]}")
    
    if st.session_state.vectorstore:
        st.success("🟢 Knowledge Base Ready")
    else:
        st.warning("🔴 Upload documents to start")
    
    st.divider()
    
    # Clear history
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content area
if st.session_state.qa_chain is None:
    st.info("👈 Please upload documents from the sidebar to begin")
else:
    # Chat interface
    st.subheader("💬 Ask Questions")
    
    # Display chat history
    for i, (q, a) in enumerate(st.session_state.chat_history):
        with st.container():
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Assistant:** {a}")
            st.divider()
    
    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="What would you like to know?",
        key="query_input"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("Ask", type="primary", use_container_width=True)
    
    if ask_button and query:
        with st.spinner("Searching knowledge base..."):
            result = st.session_state.qa_chain({"query": query})
            
            # Display answer
            st.markdown("### 📝 Answer")
            st.write(result['result'])
            
            # Display sources
            st.markdown("### 📚 Sources")
            for i, doc in enumerate(result['source_documents'], 1):
                with st.expander(f"Source {i}"):
                    st.markdown(f"**Content:**")
                    st.text(doc.page_content[:500] + "...")
                    st.markdown(f"**Metadata:** {doc.metadata}")
            
            # Add to history
            st.session_state.chat_history.append((query, result['result']))

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Built with LangChain, FAISS, and Streamlit | "
    "Embedding Model: sentence-transformers/all-MiniLM-L6-v2"
    "</div>",
    unsafe_allow_html=True
)
