"""Configuration management for the Commercial Cleaning Business OS."""

import os
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Supabase Configuration
    supabase_url: str
    supabase_key: str
    supabase_db_url: str  # Direct PostgreSQL connection string
    
    # OpenAI Configuration
    openai_api_key: str
    
    # Application Configuration
    app_name: str = "Commercial Cleaning Business OS"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Memory Configuration
    memory_similarity_threshold: float = 0.7
    memory_max_results: int = 5
    
    # LangGraph Configuration
    checkpoint_table: str = "checkpoints"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()
