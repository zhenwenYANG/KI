import os
from dataclasses import dataclass
from dotenv import load_dotenv  # type: ignore

# Load .env if present
load_dotenv()


@dataclass
class Settings:
    STORAGE_DIR: str = os.path.abspath(os.getenv("STORAGE_DIR", os.path.join(os.path.dirname(__file__), "..", "storage")))
    UPLOADS_DIR: str = os.path.abspath(os.getenv("UPLOADS_DIR", os.path.join(os.path.dirname(__file__), "..", "uploads")))
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    MODEL_ENABLE_TITLE_INFER: bool = os.getenv("MODEL_ENABLE_TITLE_INFER", "true").lower() == "true"
    INCLUDE_ALL_HEADINGS: bool = os.getenv("INCLUDE_ALL_HEADINGS", "true").lower() == "true"
    MODEL_ENABLE_VALIDATION: bool = os.getenv("MODEL_ENABLE_VALIDATION", "true").lower() == "true"
    VALIDATION_MODEL: str = os.getenv("VALIDATION_MODEL", "")


settings = Settings()

# Ensure storage directory exists
os.makedirs(settings.STORAGE_DIR, exist_ok=True)
os.makedirs(settings.UPLOADS_DIR, exist_ok=True)


