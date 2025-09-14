#!/usr/bin/env python3
"""
NetCDF RAG Chatbot Project Generator
Creates complete project structure with all necessary files for Gemini API
Run: python create_netcdf_rag_project.py
"""

import os
from pathlib import Path

def create_project_structure():
    """Create the complete project directory structure"""

    project_name = "netcdf-rag-chatbot"
    project_path = Path(project_name)
    project_path.mkdir(exist_ok=True)

    directories = [
        "config", "src", "src/data_processing", "src/vector_db",
        "src/rag", "src/ui", "data", "data/netcdf_files", 
        "data/processed", "vector_db", "tests", "notebooks", "docs"
    ]

    for directory in directories:
        (project_path / directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")

    return project_path

def get_all_file_contents():
    """Get all file contents"""
    files = {}

    # requirements.txt
    files["requirements.txt"] = """langchain-google-genai==2.1.10
google-generativeai==0.8.0
chromadb==0.4.15
gradio==4.0.0
xarray==2023.8.0
pandas==2.0.3
numpy==1.24.3
python-dotenv==1.0.0
sentence-transformers==2.2.2
faiss-cpu==1.7.4"""

    # .env
    files[".env"] = """# Gemini API Key (replace with your actual key)
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: Enable verbose logging
LANGCHAIN_VERBOSE=true"""

    # .gitignore
    files[".gitignore"] = """# Environment variables
.env

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Data and databases
data/netcdf_files/*.nc
vector_db/
*.db
*.sqlite3

# Jupyter Notebooks
.ipynb_checkpoints
notebooks/*.ipynb

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Logs
*.log
logs/"""

    # README.md
    files["README.md"] = """# NetCDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for exploring NetCDF scientific datasets using Google Gemini API.

## Features

- 📊 Process NetCDF files and extract metadata
- 🔍 Vector-based similarity search
- 🤖 Gemini-powered conversational AI
- 💬 User-friendly Gradio interface
- 📁 Source attribution for answers

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add your Gemini API key to `.env`:
```bash
GEMINI_API_KEY=your_api_key_here
```

3. Place your NetCDF files in `data/netcdf_files/`

4. Run the application:
```bash
python main.py
```

## Usage

Ask questions like:
- "What variables are in my dataset?"
- "Describe the temperature variable"
- "What are the file dimensions?"
- "Show me global attributes"
"""

    # main.py
    files["main.py"] = """#!/usr/bin/env python3
\"""
Main application entry point for NetCDF RAG Chatbot with Gemini
\"""
import os
from pathlib import Path
from dotenv import load_dotenv

from src.data_processing.netcdf_processor import NetCDFProcessor
from src.vector_db.vector_store import VectorStoreManager  
from src.rag.rag_chain import RAGChain
from src.ui.gradio_interface import ChatbotInterface
from config.settings import Settings

def main():
    \"""Main application function\"""
    # Load environment variables
    load_dotenv()

    # Initialize settings
    settings = Settings()

    # Check for Gemini API key
    if not settings.GEMINI_API_KEY:
        print("❌ Error: GEMINI_API_KEY not found in environment variables!")
        print("Please add your Gemini API key to the .env file:")
        print("GEMINI_API_KEY=your_api_key_here")
        return

    print("🔄 Initializing NetCDF RAG Chatbot with Gemini...")

    # Step 1: Process NetCDF files
    print("📊 Processing NetCDF files...")
    processor = NetCDFProcessor(settings.NETCDF_DATA_PATH)
    all_chunks = processor.process_all_files()

    if not all_chunks:
        print("❌ No NetCDF files found or processed successfully!")
        print(f"Please add .nc files to: {settings.NETCDF_DATA_PATH}")
        return

    # Step 2: Build vector database
    print("🗄️ Building vector database...")
    vector_manager = VectorStoreManager(settings.VECTOR_DB_PATH, settings.GEMINI_API_KEY)
    vectorstore = vector_manager.create_vectorstore(all_chunks)

    # Step 3: Create RAG chain
    print("🔗 Creating RAG chain...")
    rag_chain = RAGChain(vectorstore, settings.GEMINI_API_KEY)
    qa_chain = rag_chain.create_chain()

    # Step 4: Launch interface  
    print("🚀 Launching chatbot interface...")
    interface = ChatbotInterface(qa_chain)
    interface.launch()

if __name__ == "__main__":
    main()"""

    # config/settings.py
    files["config/settings.py"] = """\"""
Configuration settings for the RAG chatbot with Gemini API
\"""
import os
from pathlib import Path

class Settings:
    \"""Application settings\"""

    def __init__(self):
        self.BASE_DIR = Path(__file__).parent.parent

        # Data paths
        self.NETCDF_DATA_PATH = self.BASE_DIR / "data" / "netcdf_files"
        self.PROCESSED_DATA_PATH = self.BASE_DIR / "data" / "processed"
        self.VECTOR_DB_PATH = self.BASE_DIR / "vector_db"

        # Gemini API key
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

        # Model settings
        self.EMBEDDING_MODEL = "models/text-embedding-004"
        self.LLM_MODEL = "gemini-2.0-flash"
        self.LLM_TEMPERATURE = 0.1

        # Vector database settings
        self.CHUNK_SIZE = 1000
        self.CHUNK_OVERLAP = 200
        self.RETRIEVAL_K = 5

        # Gradio settings
        self.GRADIO_SHARE = False
        self.GRADIO_DEBUG = True

        # Create directories if they don't exist
        self._create_directories()

    def _create_directories(self):
        \"""Create necessary directories\"""
        for path in [self.PROCESSED_DATA_PATH, self.VECTOR_DB_PATH]:
            path.mkdir(parents=True, exist_ok=True)"""

    return files

def get_source_files():
    """Get source code file contents"""
    files = {}

    # NetCDF Processor
    files["src/data_processing/netcdf_processor.py"] = """\"""
NetCDF file processing module
\"""
import xarray as xr
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import json

class NetCDFProcessor:
    \"""Process NetCDF files and extract metadata\"""

    def __init__(self, data_path: Path):
        self.data_path = Path(data_path)

    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        \"""Extract metadata from a single NetCDF file\"""
        try:
            with xr.open_dataset(file_path) as ds:
                metadata = {
                    'filename': file_path.name,
                    'file_path': str(file_path),
                    'variables': list(ds.variables.keys()),
                    'dimensions': dict(ds.dims),
                    'global_attributes': dict(ds.attrs),
                    'variable_descriptions': {},
                    'coordinate_variables': [],
                    'data_variables': []
                }

                # Extract variable metadata
                for var in ds.variables:
                    var_attrs = dict(ds[var].attrs) if hasattr(ds[var], 'attrs') else {}
                    metadata['variable_descriptions'][var] = {
                        'attributes': var_attrs,
                        'dimensions': list(ds[var].dims),
                        'shape': ds[var].shape,
                        'dtype': str(ds[var].dtype)
                    }

                    # Categorize variables
                    if var in ds.coords:
                        metadata['coordinate_variables'].append(var)
                    else:
                        metadata['data_variables'].append(var)

                return metadata

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None

    def create_text_chunks(self, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        \"""Convert NetCDF metadata to searchable text chunks\"""
        chunks = []

        if not metadata:
            return chunks

        # File overview chunk
        overview = self._create_overview_chunk(metadata)
        chunks.append(overview)

        # Variable-specific chunks
        for var, var_info in metadata['variable_descriptions'].items():
            var_chunk = self._create_variable_chunk(metadata['filename'], var, var_info)
            chunks.append(var_chunk)

        return chunks

    def _create_overview_chunk(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        \"""Create file overview chunk\"""
        content = f"NetCDF File: {metadata['filename']}\\n\\n"
        content += f"Data Variables: {', '.join(metadata['data_variables'])}\\n"
        content += f"Coordinate Variables: {', '.join(metadata['coordinate_variables'])}\\n"
        content += f"Dimensions: {metadata['dimensions']}\\n\\n"

        # Add global attributes
        content += "Global Attributes:\\n"
        for attr, value in metadata['global_attributes'].items():
            content += f"  {attr}: {value}\\n"

        return {
            'content': content,
            'metadata': {
                'source': metadata['filename'],
                'file_path': metadata['file_path'],
                'type': 'overview',
                'variables': metadata['variables']
            }
        }

    def _create_variable_chunk(self, filename: str, var_name: str, var_info: Dict) -> Dict[str, Any]:
        \"""Create variable-specific chunk\"""
        content = f"Variable: {var_name}\\n"
        content += f"File: {filename}\\n"
        content += f"Dimensions: {var_info['dimensions']}\\n"
        content += f"Shape: {var_info['shape']}\\n"
        content += f"Data Type: {var_info['dtype']}\\n\\n"

        # Add variable attributes
        if var_info['attributes']:
            content += "Attributes:\\n"
            for attr, value in var_info['attributes'].items():
                content += f"  {attr}: {value}\\n"

        return {
            'content': content,
            'metadata': {
                'source': filename,
                'type': 'variable',
                'variable_name': var_name,
                'dimensions': var_info['dimensions'],
                'shape': var_info['shape']
            }
        }

    def process_all_files(self) -> List[Dict[str, Any]]:
        \"""Process all NetCDF files in the data directory\"""
        all_chunks = []
        nc_files = list(self.data_path.glob("*.nc"))

        print(f"Found {len(nc_files)} NetCDF files to process")

        for file_path in nc_files:
            print(f"Processing: {file_path.name}")
            metadata = self.extract_metadata(file_path)
            if metadata:
                chunks = self.create_text_chunks(metadata)
                all_chunks.extend(chunks)

        print(f"Generated {len(all_chunks)} text chunks")
        return all_chunks"""

    return files

def create_all_files():
    """Create all project files"""

    print("🚀 Starting NetCDF RAG Chatbot Project Generation...")

    # Create project structure
    project_path = create_project_structure()

    # Get all basic file contents
    files = get_all_file_contents()
    source_files = get_source_files()
    files.update(source_files)

    print("\n📝 Creating files...")

    # Create all files
    for file_path, content in files.items():
        full_path = project_path / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)

        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✅ Created: {file_path}")

    # Create additional source files with full content
    additional_files = {
        "src/vector_db/vector_store.py": create_vector_store_content(),
        "src/rag/rag_chain.py": create_rag_chain_content(),
        "src/ui/gradio_interface.py": create_gradio_content()
    }

    for file_path, content in additional_files.items():
        full_path = project_path / file_path
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✅ Created: {file_path}")

    # Create __init__.py files
    init_files = [
        "src/__init__.py", "src/data_processing/__init__.py", 
        "src/vector_db/__init__.py", "src/rag/__init__.py",
        "src/ui/__init__.py", "tests/__init__.py", "config/__init__.py"
    ]

    for init_file in init_files:
        with open(project_path / init_file, 'w') as f:
            f.write('"""Package initialization"""\n')
        print(f"✅ Created: {init_file}")

    print(f"\n🎉 Project '{project_path}' created successfully!")
    print("\n📋 Next steps:")
    print(f"1. cd {project_path}")
    print("2. pip install -r requirements.txt")  
    print("3. Edit .env file with your Gemini API key")
    print("4. Add your NetCDF files to data/netcdf_files/")
    print("5. python main.py")

def create_vector_store_content():
    return """\"""
Vector database management module with Gemini embeddings
\"""
from typing import List, Dict, Any
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.docstore.document import Document
from pathlib import Path

class VectorStoreManager:
    \"""Manage vector database operations with Gemini embeddings\"""

    def __init__(self, db_path: Path, api_key: str):
        self.db_path = Path(db_path)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key
        )

    def create_vectorstore(self, chunks: List[Dict[str, Any]]) -> Chroma:
        \"""Create vector store from text chunks\"""
        documents = self._chunks_to_documents(chunks)

        print(f"Creating vector store with {len(documents)} documents...")

        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.db_path)
        )

        print("Vector store created successfully!")
        return vectorstore

    def _chunks_to_documents(self, chunks: List[Dict[str, Any]]) -> List[Document]:
        \"""Convert text chunks to LangChain documents\"""
        documents = []

        for chunk in chunks:
            doc = Document(
                page_content=chunk['content'],
                metadata=chunk['metadata']
            )
            documents.append(doc)

        return documents"""

def create_rag_chain_content():
    return """\"""
RAG chain implementation module with Gemini API
\"""
from langchain.chains import ConversationalRetrievalChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.vectorstores import Chroma
from langchain.memory import ConversationBufferMemory
from typing import Dict, Any, List
import google.generativeai as genai

class RAGChain:
    \"""RAG chain for NetCDF data queries using Gemini\"""

    def __init__(self, vectorstore: Chroma, gemini_api_key: str):
        self.vectorstore = vectorstore

        # Configure Gemini
        genai.configure(api_key=gemini_api_key)

        # Initialize Gemini LLM
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=gemini_api_key,
            temperature=0.1,
            convert_system_message_to_human=True
        )

    def create_chain(self):
        \"""Create the conversational RAG chain\"""

        # Custom prompt template for scientific data
        template = \"\"\"
        You are a scientific data assistant specializing in NetCDF datasets. 
        Your role is to help users understand and explore NetCDF files containing scientific data.

        Use the following context from NetCDF files to answer the user's question.
        Be specific about variable names, dimensions, attributes, and file sources.

        If you cannot find the answer in the provided context, say:
        "I don't have information about that in the current NetCDF datasets."

        Always cite which file(s) and variable(s) your information comes from.

        Context from NetCDF files:
        {context}

        User Question: {question}

        Helpful Answer:
        \"\"\"

        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

        # Memory for conversation history
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )

        # Create the chain
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 5}
            ),
            memory=memory,
            combine_docs_chain_kwargs={"prompt": prompt},
            return_source_documents=True,
            verbose=True
        )

        return qa_chain"""

def create_gradio_content():
    return """\"""
Gradio chat interface module
\"""
import gradio as gr
from typing import List, Tuple, Any

class ChatbotInterface:
    \"""Gradio interface for the RAG chatbot\"""

    def __init__(self, qa_chain):
        self.qa_chain = qa_chain

    def chat_response(self, message: str, history: List[List[str]]) -> Tuple[str, List[List[str]]]:
        \"""Generate chat response\"""
        if not message.strip():
            return "", history

        # Get response from RAG chain
        try:
            result = self.qa_chain({"question": message})
            response = result["answer"]

            # Add source information
            if "source_documents" in result and result["source_documents"]:
                sources = list(set([
                    doc.metadata.get('source', 'Unknown') 
                    for doc in result["source_documents"]
                ]))
                if sources and sources != ['Unknown']:
                    response += f"\\n\\n📁 **Sources:** {', '.join(sources)}"

        except Exception as e:
            response = f"❌ Sorry, I encountered an error: {str(e)}"

        # Update history
        history.append([message, response])
        return "", history

    def create_interface(self) -> gr.Blocks:
        \"""Create the Gradio interface\"""

        with gr.Blocks(
            title="NetCDF Data Chatbot",
            theme=gr.themes.Soft()
        ) as interface:

            # Header
            gr.Markdown(
                \"\"\"
                # 🔬 NetCDF Scientific Data Chatbot

                Ask questions about your NetCDF datasets! I can help you explore:
                - Variable descriptions and attributes
                - Data dimensions and shapes
                - File contents and metadata
                - Relationships between variables
                \"\"\"
            )

            # Chat interface
            chatbot = gr.Chatbot(height=500)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask about variables, dimensions, or data descriptions...",
                    label="Your Question",
                    scale=4
                )
                submit_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("Clear", variant="secondary", scale=1)

            # Example questions
            gr.Examples(
                examples=[
                    "What variables are available in the dataset?",
                    "Describe the temperature variable",
                    "What are the dimensions of the data?",
                    "Show me the global attributes"
                ],
                inputs=msg
            )

            # Event handlers
            msg.submit(self.chat_response, [msg, chatbot], [msg, chatbot])
            submit_btn.click(self.chat_response, [msg, chatbot], [msg, chatbot])
            clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])

        return interface

    def launch(self, share: bool = False, debug: bool = True):
        \"""Launch the Gradio interface\"""
        interface = self.create_interface()

        print("🚀 Launching Gradio interface...")
        print("💡 Example questions you can ask:")
        print("   - 'What variables are in my dataset?'")
        print("   - 'Describe the temperature data'")  
        print("   - 'What are the file dimensions?'")

        interface.launch(share=share, debug=debug, server_port=7860)"""

if __name__ == "__main__":
    create_all_files()
