-- Supabase Database Setup for LangGraph Hierarchical Agent System
-- Commercial Cleaning Business OS

-- Enable pgvector extension for semantic search
CREATE EXTENSION IF NOT EXISTS vector;

-- Table for LangGraph checkpoints (thread persistence)
-- This table is managed by langgraph-checkpoint-postgres
-- We create it here for reference, but the library will handle schema
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    checkpoint JSONB NOT NULL,
    parent_checkpoint_id TEXT,
    metadata JSONB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

-- Index for efficient checkpoint retrieval
CREATE INDEX IF NOT EXISTS idx_checkpoints_thread_id 
ON checkpoints(thread_id, checkpoint_ns);

-- Table for long-term semantic memory
CREATE TABLE IF NOT EXISTS long_term_memory (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(1536) NOT NULL,  -- OpenAI embedding dimension
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Index for efficient user-based queries
CREATE INDEX IF NOT EXISTS idx_long_term_memory_user_id 
ON long_term_memory(user_id);

-- Index for efficient timestamp-based queries
CREATE INDEX IF NOT EXISTS idx_long_term_memory_created_at 
ON long_term_memory(created_at DESC);

-- Vector similarity index using HNSW for fast semantic search
-- This enables cosine similarity search on embeddings
CREATE INDEX IF NOT EXISTS idx_long_term_memory_embedding 
ON long_term_memory 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Function to search similar memories by embedding
-- Returns memories ordered by cosine similarity
CREATE OR REPLACE FUNCTION search_memories(
    query_embedding vector(1536),
    p_user_id TEXT,
    match_threshold FLOAT DEFAULT 0.7,
    match_count INT DEFAULT 5
)
RETURNS TABLE (
    id UUID,
    user_id TEXT,
    content TEXT,
    metadata JSONB,
    created_at TIMESTAMP WITH TIME ZONE,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        ltm.id,
        ltm.user_id,
        ltm.content,
        ltm.metadata,
        ltm.created_at,
        1 - (ltm.embedding <=> query_embedding) AS similarity
    FROM long_term_memory ltm
    WHERE ltm.user_id = p_user_id
        AND 1 - (ltm.embedding <=> query_embedding) > match_threshold
    ORDER BY ltm.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- Comments for documentation
COMMENT ON TABLE long_term_memory IS 'Stores long-term semantic memories with vector embeddings for similarity search';
COMMENT ON TABLE checkpoints IS 'Stores LangGraph checkpoint states for thread persistence';
COMMENT ON FUNCTION search_memories IS 'Performs cosine similarity search on memory embeddings for a given user';
