"""
RAG chain implementation module with Gemini API
"""
from langchain.chains import ConversationalRetrievalChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma  # Fixed import
from langchain.memory import ConversationBufferMemory  # Fixed import
from typing import Dict, Any, List
import google.generativeai as genai
class RAGChain:
    """RAG chain for NetCDF data queries using Gemini"""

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
        """Create the conversational RAG chain with improved prompt"""
    
    # Enhanced prompt template for NetCDF data
        template = """
    You are a scientific data assistant specializing in NetCDF oceanographic datasets. 
    
    INSTRUCTIONS:
    1. Use ONLY the provided context to answer questions
    2. If the context doesn't contain the answer, say "I don't have information about that in the current NetCDF datasets"
    3. When describing variables, include their dimensions, data type, and attributes
    4. When describing global attributes, focus on file-level metadata
    5. Always cite the specific file(s) where information comes from
    
    CONTEXT TYPES:
    - Overview chunks contain global attributes and file dimensions
    - Variable chunks contain specific variable details and attributes
    
    Context from NetCDF files:
    {context}
    
    User Question: {question}
    
    Response Guidelines:
    - For temperature questions: Look for TEMP, TEMPERATURE variables
    - For global attributes: Look for "GLOBAL ATTRIBUTES" sections
    - For dimensions: Look for file dimensions information
    - Always specify which file(s) contain the information
    
    Answer:
    """
    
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
        
        print(prompt)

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

        return qa_chain