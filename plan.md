# Implementation Plan: LangGraph Hierarchical Agent System with Supabase Memory

## Architecture Overview

This system implements a hierarchical multi-agent architecture for a Commercial Cleaning Business OS in Northwest Arkansas. The architecture follows a CEO → Directors pattern where:

- **CEO Agent**: Orchestrates workflows, recalls long-term memory, and routes tasks to specialized directors
- **Director Agents**: Specialized sub-agents (Marketing, Finance, HR, Sales, Strategy) that handle domain-specific tasks
- **Memory System**: Dual-layer memory using Supabase
  - Short-term: LangGraph checkpoints for thread persistence
  - Long-term: pgvector-based semantic search for facts from months ago

## Component Breakdown

### 1. Database Layer (Supabase/PostgreSQL)

**File**: `database/setup.sql`

**Tables**:
- `checkpoints`: Managed by `langgraph-checkpoint-postgres` for thread state persistence
- `long_term_memory`: Custom table for semantic memory storage
  - `id` (uuid, primary key)
  - `user_id` (text, for multi-tenant support)
  - `content` (text, the memory content)
  - `embedding` (vector(1536), OpenAI embedding vector)
  - `metadata` (jsonb, flexible metadata storage)
  - `created_at` (timestamp)

**Extensions**:
- `vector` (pgvector) for embedding storage and similarity search

**Indexes**:
- Vector similarity index on `embedding` column for fast semantic search
- Index on `user_id` for efficient filtering

### 2. Memory Manager Module

**File**: `src/memory/memory_manager.py`

**Class**: `MemoryManager`

**Responsibilities**:
- Initialize OpenAI embeddings client
- Connect to Supabase PostgreSQL
- `save_memory(user_id, content, metadata)`: 
  - Generate embedding using OpenAI
  - Store in `long_term_memory` table
- `recall_memory(user_id, query, limit=5)`: 
  - Generate query embedding
  - Perform cosine similarity search using pgvector
  - Return relevant memories with similarity scores
  - Filter by user_id for multi-tenant support

**Dependencies**:
- `openai` (for embeddings)
- `asyncpg` or `supabase-py` (for async database access)
- `pgvector` (via Supabase)

### 3. Director Sub-Agents

**Pattern**: Each director is a standalone `StateGraph` that can be compiled and added as a node to the CEO graph.

#### 3.1 Director of Marketing

**File**: `src/agents/directors/director_marketing.py`

**State Schema**:
- `messages`: List of messages
- `task`: Current task description
- `context`: Additional context from CEO

**System Prompt**: Focused on:
- Northwest Arkansas commercial cleaning market
- Local demographics (Bentonville, Fayetteville, Rogers, Springdale)
- Target clients (offices, retail, medical facilities)
- Marketing channels (local ads, social media, referrals)
- Lead generation strategies

**Nodes**:
- `marketing_agent`: Main agent node that processes marketing tasks

#### 3.2 Director of Finance

**File**: `src/agents/directors/director_finance.py`

**State Schema**:
- `messages`: List of messages
- `task`: Current task description
- `context`: Additional context from CEO

**System Prompt**: Focused on:
- Invoice management
- Expense tracking
- Profitability analysis
- Financial reporting
- Budget planning

**Nodes**:
- `finance_agent`: Main agent node that processes finance tasks

### 4. CEO Agent (Supervisor)

**File**: `src/agents/ceo_agent.py`

**State Schema** (Pydantic):
```python
class CEOState(TypedDict):
    messages: List[BaseMessage]
    user_id: str
    memory_context: List[dict]  # Retrieved memories
    current_task: str
    director_response: Optional[str]
```

**Graph Structure**:
1. **recall_context** node:
   - Takes user input
   - Queries MemoryManager for relevant past memories
   - Injects memories into state as `memory_context`
   - Formats memories for inclusion in CEO prompt

2. **ceo_agent** node:
   - Receives user input + memory context
   - System prompt includes:
     - Role as CEO orchestrator
     - Available directors and their capabilities
     - Retrieved memory context
   - Decides which director to route to (or responds directly)

3. **Conditional Routing**:
   - Routes to `director_marketing` if task is marketing-related
   - Routes to `director_finance` if task is finance-related
   - Routes to `director_hr` if task is HR-related (future)
   - Routes to `director_sales` if task is sales-related (future)
   - Routes to `director_strategy` if task is strategy-related (future)
   - Routes to `final_response` if no director needed

4. **Director Nodes**:
   - Each director is a compiled subgraph
   - Receives task and context
   - Returns response to CEO

5. **final_response** node:
   - Formats and returns final answer to user

**Memory Integration**:
- Before CEO acts, `recall_context` queries MemoryManager
- Relevant memories (e.g., "Client X prefers eco-friendly soap") are injected into CEO's system prompt
- CEO can use this context to make informed decisions

### 5. API Interface

**File**: `src/api/main.py`

**FastAPI Application**:
- Endpoint: `POST /chat`
  - Request body: `{ "user_id": str, "message": str, "thread_id": Optional[str] }`
  - Response: `{ "response": str, "thread_id": str }`
- Endpoint: `POST /memory/save` (optional, for explicit memory storage)
  - Request body: `{ "user_id": str, "content": str, "metadata": dict }`
- Endpoint: `GET /health` (health check)

**Checkpointer Setup**:
- Initialize `PostgresSaver` from `langgraph-checkpoint-postgres`
- Use thread_id from request for conversation persistence
- Each conversation thread maintains its own state

### 6. Configuration

**File**: `src/config.py`
- Environment variables for:
  - Supabase connection (URL, key, database credentials)
  - OpenAI API key
  - Database connection string

**File**: `.env.example`
- Template for environment variables

**File**: `requirements.txt`
- All Python dependencies

## Implementation Order

1. ✅ Create implementation plan (this document)
2. Database setup SQL script
3. Configuration and requirements
4. MemoryManager implementation
5. Director sub-agents (Marketing, Finance)
6. CEO agent with memory recall
7. FastAPI wrapper
8. Integration testing

## Key Design Decisions

1. **Memory Recall Timing**: Memory is recalled BEFORE the CEO processes the request, ensuring context is available for decision-making.

2. **Subgraph Pattern**: Directors are compiled as separate graphs and added as nodes to the CEO graph, following LangGraph best practices.

3. **State Management**: Using Pydantic TypedDict for type safety and validation.

4. **Async/Await**: All database operations are async for performance.

5. **Multi-tenant**: Memory is filtered by `user_id` to support multiple users/businesses.

6. **Vector Search**: Using cosine similarity on OpenAI embeddings (1536 dimensions) for semantic search.

## Future Enhancements

- Additional directors (HR, Sales, Strategy)
- Automatic memory extraction from conversations
- Memory importance scoring
- Memory expiration/archival
- Director-to-director communication
- Workflow orchestration for complex multi-step tasks
