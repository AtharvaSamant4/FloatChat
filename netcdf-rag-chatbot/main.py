#!/usr/bin/env python3
"""
Main application entry point for NetCDF RAG Chatbot with Gemini
"""
import os
from pathlib import Path
from dotenv import load_dotenv

from src.data_processing.netcdf_processor import NetCDFProcessor
from src.vector_db.vector_store import VectorStoreManager  
from src.rag.rag_chain import RAGChain
from src.ui.gradio_interface import ChatbotInterface
from config.settings import Settings

def main():
    """Main application function"""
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
    main()