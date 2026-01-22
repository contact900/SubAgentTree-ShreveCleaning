"""FastAPI application for the Commercial Cleaning Business OS."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uuid
import asyncio
import os

from src.config import settings
from src.agents.ceo_agent import create_ceo_agent_with_checkpointer
from src.memory import MemoryManager
from langchain_core.messages import HumanMessage


# Initialize FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API for Commercial Cleaning Business OS with Hierarchical Agent System"
)

# CORS middleware for React Native app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global CEO agent instance (initialized on startup)
ceo_agent = None
memory_manager = MemoryManager()


# Request/Response models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    user_id: str
    message: str
    thread_id: Optional[str] = None


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    response: str
    thread_id: str


class SaveMemoryRequest(BaseModel):
    """Request model for saving memory."""
    user_id: str
    content: str
    metadata: Optional[Dict[str, Any]] = None


class SaveMemoryResponse(BaseModel):
    """Response model for saving memory."""
    memory_id: str
    success: bool


@app.get("/")
async def read_root():
    """Serve the chat interface."""
    # Get the project root directory (3 levels up from src/api/main.py)
    # __file__ is src/api/main.py, so:
    # os.path.dirname(__file__) = src/api
    # os.path.dirname(os.path.dirname(__file__)) = src
    # os.path.dirname(os.path.dirname(os.path.dirname(__file__))) = project root
    current_file = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
    html_path = os.path.join(project_root, "index.html")
    
    # Debug: print paths
    print(f"Current file: {current_file}")
    print(f"Project root: {project_root}")
    print(f"HTML path: {html_path}")
    print(f"HTML exists: {os.path.exists(html_path)}")
    
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    else:
        # Try alternative path
        alt_path = os.path.join(os.getcwd(), "index.html")
        print(f"Trying alternative path: {alt_path}")
        if os.path.exists(alt_path):
            return FileResponse(alt_path, media_type="text/html")
        return {"message": f"Chat interface not found. Looked for: {html_path} and {alt_path}"}


@app.on_event("startup")
async def startup_event():
    """Initialize CEO agent and memory manager on startup."""
    global ceo_agent
    await memory_manager.initialize()
    ceo_agent = await create_ceo_agent_with_checkpointer()
    print("CEO Agent and Memory Manager initialized")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown."""
    await memory_manager.close()
    print("Memory Manager closed")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "app_name": settings.app_name,
        "version": settings.app_version
    }


@app.get("/debug")
async def debug_info():
    """Debug endpoint to check configuration."""
    return {
        "ceo_agent_initialized": ceo_agent is not None,
        "memory_manager_initialized": memory_manager.db_pool is not None,
        "openai_key_set": bool(settings.openai_api_key),
        "database_url_set": bool(settings.supabase_db_url),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint that processes user messages through the CEO agent.
    
    The CEO agent will:
    1. Recall relevant long-term memories
    2. Route to appropriate Director if needed
    3. Return a response
    """
    if ceo_agent is None:
        raise HTTPException(status_code=503, detail="CEO Agent not initialized")
    
    # Generate thread_id if not provided
    thread_id = request.thread_id or str(uuid.uuid4())
    
    # Prepare initial state
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "memory_context": [],
        "current_task": request.message,
        "director_response": None,
        "next_director": None
    }
    
    try:
        # Invoke CEO agent (async)
        result = await ceo_agent.ainvoke(initial_state, config)
        
        # Extract response from messages
        response_text = ""
        if result.get("messages"):
            # Get the last AI message (prefer AIMessage, fallback to any message with content)
            ai_messages = []
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage) and hasattr(msg, 'content') and msg.content:
                    ai_messages.append(msg)
                elif hasattr(msg, 'content') and msg.content and not isinstance(msg, HumanMessage):
                    ai_messages.append(msg)
            
            if ai_messages:
                response_text = ai_messages[0].content
            else:
                # Fallback: get any message with content
                for msg in reversed(result["messages"]):
                    if hasattr(msg, 'content') and msg.content and not isinstance(msg, HumanMessage):
                        response_text = msg.content
                        break
                
                if not response_text:
                    response_text = "I'm here to help with your commercial cleaning business needs."
        else:
            response_text = "I'm here to help with your commercial cleaning business needs."
        
        return ChatResponse(
            response=response_text,
            thread_id=thread_id
        )
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error processing chat request: {error_details}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat request: {str(e)}"
        )


@app.post("/memory/save", response_model=SaveMemoryResponse)
async def save_memory(request: SaveMemoryRequest):
    """
    Explicitly save a memory to long-term storage.
    
    This endpoint allows you to save important facts that should be
    recalled in future conversations (e.g., "Client X prefers eco-friendly soap").
    """
    try:
        memory_id = await memory_manager.save_memory(
            user_id=request.user_id,
            content=request.content,
            metadata=request.metadata
        )
        
        return SaveMemoryResponse(
            memory_id=memory_id,
            success=True
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error saving memory: {str(e)}"
        )


@app.get("/memory/recall")
async def recall_memory(
    user_id: str,
    query: str,
    limit: Optional[int] = None
):
    """
    Recall memories for a given query (for testing/debugging).
    """
    try:
        memories = await memory_manager.recall_memory(
            user_id=user_id,
            query=query,
            limit=limit
        )
        
        return {
            "memories": memories,
            "count": len(memories)
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error recalling memory: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
