import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # Vector Database
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")

    # Evaluation history
    EVALUATION_DB_PATH = os.getenv(
        "EVALUATION_DB_PATH", "./data/evaluations.db"
    )

    # Application Settings
    APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT = int(os.getenv("APP_PORT", "8000"))

    # Scoring Configuration
    MAX_SCORE = 10
    MIN_SCORE = 0

    @classmethod
    def validate(cls):
        """Validate configuration without forcing an LLM key for offline/demo usage."""
        if not cls.OPENAI_API_KEY:
            return False
        return True

    @classmethod
    def is_llm_configured(cls):
        return bool(cls.OPENAI_API_KEY)


config = Config()
