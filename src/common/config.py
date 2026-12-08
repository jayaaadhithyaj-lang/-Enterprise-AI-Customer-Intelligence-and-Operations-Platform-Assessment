import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]


ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)


class Config:
    
    BASE_DIR = BASE_DIR
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    OUTPUTS_DIR = BASE_DIR / "outputs"

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

    QDRANT_DIR = DATA_DIR / "qdrant"
    QDRANT_COLLECTION = "company_documents"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

    DATABASE_URL = os.getenv("DATABASE_URL")

    API_KEY = os.getenv("API_KEY")

    @classmethod
    def check_openrouter_key(cls):
        if not cls.OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY is missing from the .env file")

        return True

    @classmethod
    def check_database_url(cls):
        if not cls.DATABASE_URL:
            raise ValueError("DATABASE_URL is missing from the .env file")

        return True

