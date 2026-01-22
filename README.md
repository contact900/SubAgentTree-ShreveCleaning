# Commercial Cleaning Business OS - Backend

A Hierarchical Multi-Agent System built with LangGraph, FastAPI, and Supabase for managing a commercial cleaning business in Northwest Arkansas.

## Architecture

This system implements a CEO → Directors pattern:

- **CEO Agent**: Orchestrates workflows, recalls long-term memory, and routes tasks to specialized directors
- **Director Agents**: Specialized sub-agents (Marketing, Finance, HR, Sales, Strategy) that handle domain-specific tasks
- **Memory System**: Dual-layer memory using Supabase
  - Short-term: LangGraph checkpoints for thread persistence
  - Long-term: pgvector-based semantic search for facts from months ago

## Tech Stack

- **Backend**: Python (FastAPI), LangGraph, LangChain
- **Database**: Supabase (PostgreSQL with pgvector)
- **Memory**: LangGraph Checkpointers (Thread persistence) + LangGraph Store (Long-term semantic memory via pgvector)
- **LLM**: OpenAI GPT-4

## Setup

### 1. Prerequisites

- Python 3.10+
- Supabase account and project
- OpenAI API key

### 2. Database Setup

1. Connect to your Supabase PostgreSQL database
2. Run the SQL script to set up tables and extensions:

```bash
psql -h db.[YOUR-PROJECT-REF].supabase.co -U postgres -d postgres -f database/setup.sql
```

Or use the Supabase SQL Editor to execute `database/setup.sql`.

### 3. Environment Variables

Create a `.env` file in the root directory:

```env
# Supabase Configuration
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-supabase-anon-key
SUPABASE_DB_URL=postgresql://postgres:[YOUR-PASSWORD]@db.[YOUR-PROJECT-REF].supabase.co:5432/postgres

# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-api-key

# Application Configuration
DEBUG=false

# Memory Configuration (optional)
MEMORY_SIMILARITY_THRESHOLD=0.7
MEMORY_MAX_RESULTS=5
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the API

```bash
uvicorn src.api.main:app --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### POST /chat

Main chat endpoint that processes user messages through the CEO agent.

**Request:**
```json
{
  "user_id": "user123",
  "message": "I need help with marketing for my cleaning business",
  "thread_id": "optional-thread-id"
}
```

**Response:**
```json
{
  "response": "I'll route this to our Director of Marketing...",
  "thread_id": "thread-uuid"
}
```

### POST /memory/save

Explicitly save a memory to long-term storage.

**Request:**
```json
{
  "user_id": "user123",
  "content": "Client X prefers eco-friendly soap",
  "metadata": {"client_id": "X", "category": "preference"}
}
```

**Response:**
```json
{
  "memory_id": "uuid",
  "success": true
}
```

### GET /memory/recall

Recall memories for a given query (for testing/debugging).

**Query Parameters:**
- `user_id`: User identifier
- `query`: Search query
- `limit`: Maximum number of results (optional)

### GET /health

Health check endpoint.

## Project Structure

```
.
├── database/
│   └── setup.sql              # Database schema and setup
├── src/
│   ├── api/
│   │   └── main.py            # FastAPI application
│   ├── agents/
│   │   ├── ceo_agent.py      # CEO agent with routing
│   │   └── directors/
│   │       ├── director_marketing.py
│   │       └── director_finance.py
│   ├── memory/
│   │   └── memory_manager.py # Long-term memory management
│   └── config.py             # Configuration management
├── plan.md                   # Detailed implementation plan
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## How It Works

1. **User sends a message** via `/chat` endpoint
2. **CEO Agent recalls context**: The `recall_context` node queries the MemoryManager for relevant past memories
3. **CEO processes request**: With memory context, the CEO decides which Director should handle the task
4. **Routing**: If a Director is needed, the task is routed to the appropriate sub-agent
5. **Response**: The Director's response (or CEO's direct response) is returned to the user

## Memory System

The system uses two types of memory:

1. **Short-term (Checkpoints)**: Managed by `langgraph-checkpoint-postgres`, maintains conversation thread state
2. **Long-term (Semantic Memory)**: Stored in `long_term_memory` table with vector embeddings for semantic search

Memories can be:
- Automatically extracted from conversations (future enhancement)
- Explicitly saved via `/memory/save` endpoint
- Recalled automatically before each CEO decision via semantic similarity search

## Adding New Directors

To add a new Director (e.g., HR, Sales, Strategy):

1. Create a new file in `src/agents/directors/` (e.g., `director_hr.py`)
2. Follow the pattern from `director_marketing.py`:
   - Define a StateGraph
   - Create a system prompt specific to the domain
   - Export the compiled graph
3. Import and add to `ceo_agent.py`:
   - Import the director
   - Add a node to call it
   - Update routing logic

## Development

### Running Tests

```bash
# Add tests as needed
pytest
```

### Code Style

- Follow PEP 8
- Use type hints
- Use async/await for database operations
- Use Pydantic for validation

## Future Enhancements

- Additional directors (HR, Sales, Strategy)
- Automatic memory extraction from conversations
- Memory importance scoring
- Memory expiration/archival
- Director-to-director communication
- Workflow orchestration for complex multi-step tasks

## License

[Your License Here]
