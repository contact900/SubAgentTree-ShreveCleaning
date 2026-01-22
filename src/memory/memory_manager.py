"""Memory Manager for long-term semantic memory using OpenAI embeddings and Supabase pgvector."""

import asyncpg
from typing import List, Dict, Optional, Any
from openai import AsyncOpenAI
from src.config import settings


class MemoryManager:
    """Manages long-term semantic memory using OpenAI embeddings and Supabase pgvector."""
    
    def __init__(self):
        """Initialize MemoryManager with OpenAI client and database connection."""
        self.openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.db_pool: Optional[asyncpg.Pool] = None
        self.embedding_model = "text-embedding-3-small"  # 1536 dimensions
    
    async def initialize(self):
        """Initialize database connection pool."""
        if self.db_pool is None:
            self.db_pool = await asyncpg.create_pool(
                settings.supabase_db_url,
                min_size=1,
                max_size=10
            )
    
    async def close(self):
        """Close database connection pool."""
        if self.db_pool:
            await self.db_pool.close()
            self.db_pool = None
    
    async def _get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using OpenAI."""
        response = await self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return response.data[0].embedding
    
    async def save_memory(
        self,
        user_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save a memory to the long-term memory store.
        
        Args:
            user_id: User identifier for multi-tenant support
            content: The memory content to store (e.g., "Client X prefers eco-friendly soap")
            metadata: Optional metadata dictionary (e.g., {"client_id": "X", "category": "preference"})
        
        Returns:
            The UUID of the saved memory
        """
        if self.db_pool is None:
            await self.initialize()
        
        # Generate embedding
        embedding = await self._get_embedding(content)
        
        # Store in database
        async with self.db_pool.acquire() as conn:
            memory_id = await conn.fetchval(
                """
                INSERT INTO long_term_memory (user_id, content, embedding, metadata)
                VALUES ($1, $2, $3::vector, $4)
                RETURNING id
                """,
                user_id,
                content,
                embedding,
                metadata or {}
            )
        
        return str(memory_id)
    
    async def recall_memory(
        self,
        user_id: str,
        query: str,
        limit: int = None,
        similarity_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """
        Recall relevant memories using semantic similarity search.
        
        Args:
            user_id: User identifier to filter memories
            query: Query text to search for similar memories
            limit: Maximum number of results (defaults to config value)
            similarity_threshold: Minimum similarity score (defaults to config value)
        
        Returns:
            List of dictionaries containing:
            - id: Memory UUID
            - content: Memory content
            - metadata: Memory metadata
            - created_at: When the memory was created
            - similarity: Similarity score (0-1, higher is more similar)
        """
        if self.db_pool is None:
            await self.initialize()
        
        # Use defaults from settings if not provided
        limit = limit or settings.memory_max_results
        similarity_threshold = similarity_threshold or settings.memory_similarity_threshold
        
        # Generate query embedding
        query_embedding = await self._get_embedding(query)
        
        # Search for similar memories
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT 
                    id,
                    user_id,
                    content,
                    metadata,
                    created_at,
                    similarity
                FROM search_memories($1::vector, $2, $3, $4)
                """,
                query_embedding,
                user_id,
                similarity_threshold,
                limit
            )
        
        # Convert to list of dictionaries
        memories = []
        for row in rows:
            memories.append({
                "id": str(row["id"]),
                "user_id": row["user_id"],
                "content": row["content"],
                "metadata": row["metadata"],
                "created_at": row["created_at"].isoformat() if row["created_at"] else None,
                "similarity": float(row["similarity"])
            })
        
        return memories
    
    async def delete_memory(self, memory_id: str, user_id: str) -> bool:
        """
        Delete a memory by ID (with user_id verification for security).
        
        Args:
            memory_id: UUID of the memory to delete
            user_id: User identifier for verification
        
        Returns:
            True if deleted, False if not found or unauthorized
        """
        if self.db_pool is None:
            await self.initialize()
        
        async with self.db_pool.acquire() as conn:
            deleted = await conn.execute(
                """
                DELETE FROM long_term_memory
                WHERE id = $1 AND user_id = $2
                """,
                memory_id,
                user_id
            )
        
        return deleted == "DELETE 1"
