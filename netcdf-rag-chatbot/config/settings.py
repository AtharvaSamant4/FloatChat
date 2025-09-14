"""
Configuration settings for the RAG chatbot with Gemini API
"""
import os
from pathlib import Path

class Settings:
    """Application settings"""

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
        """Create necessary directories"""
        for path in [self.PROCESSED_DATA_PATH, self.VECTOR_DB_PATH]:
            path.mkdir(parents=True, exist_ok=True)