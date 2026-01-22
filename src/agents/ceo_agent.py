"""CEO Agent - Orchestrates workflows and routes tasks to Director sub-agents."""

from typing import TypedDict, Annotated, Sequence, Optional, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.postgres import PostgresSaver
import asyncpg

from src.config import settings
from src.memory import MemoryManager
from src.agents.directors.director_marketing import marketing_director
from src.agents.directors.director_finance import finance_director


class CEOState(TypedDict):
    """State schema for CEO Agent."""
    messages: Annotated[Sequence[BaseMessage], "add_messages"]
    user_id: str
    memory_context: list  # Retrieved memories from long-term storage
    current_task: str
    director_response: Optional[str]
    next_director: Optional[str]  # Which director to route to


# Global memory manager instance
memory_manager = MemoryManager()


def create_ceo_agent(checkpointer: Optional[PostgresSaver] = None) -> StateGraph:
    """
    Create and return the CEO Agent StateGraph.
    
    The CEO agent:
    1. Recalls relevant long-term memories before processing
    2. Routes tasks to appropriate Director sub-agents
    3. Orchestrates the overall workflow
    """
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="gpt-4-turbo-preview",
        temperature=0.7,
        api_key=settings.openai_api_key
    )
    
    # Base system prompt for CEO
    ceo_base_prompt = """You are the CEO of a Commercial Cleaning Business operating in Northwest Arkansas.
You orchestrate the business operations and route tasks to specialized Directors.

**Available Directors:**
1. **Director of Marketing**: Handles marketing, lead generation, social media, local advertising
2. **Director of Finance**: Handles invoices, expenses, profitability analysis, financial reporting
3. **Director of HR**: Handles staffing, shifts, payroll, hiring (coming soon)
4. **Director of Sales**: Handles bid creation, CRM updates, contract negotiations (coming soon)
5. **Director of Strategy**: Handles long-term planning, market expansion (coming soon)

**Your Responsibilities:**
- Understand the user's request and determine which Director should handle it
- Route tasks to the appropriate Director when specialized expertise is needed
- Provide direct responses for general inquiries or when no Director is needed
- Use the provided memory context to make informed decisions
- Ensure all responses are professional and aligned with business goals

**Memory Context:**
You have access to long-term memories that may contain important information about:
- Client preferences and history
- Past decisions and their outcomes
- Business relationships and partnerships
- Operational insights and lessons learned

Use this context to provide personalized, informed responses."""

    async def recall_context(state: CEOState) -> CEOState:
        """
        Recall relevant memories from long-term storage based on user input.
        This node runs BEFORE the CEO processes the request.
        
        LangGraph supports async nodes, so this will work with ainvoke.
        """
        # Get the latest user message
        user_messages = [msg for msg in state["messages"] if isinstance(msg, HumanMessage)]
        if not user_messages:
            return {**state, "memory_context": []}
        
        # Try to recall memories, but continue even if it fails
        try:
            # Initialize memory manager if needed
            if memory_manager.db_pool is None:
                await memory_manager.initialize()
            
            # Use the most recent user message as the query
            query = user_messages[-1].content if hasattr(user_messages[-1], 'content') else str(user_messages[-1])
            
            # Recall relevant memories
            memories = await memory_manager.recall_memory(
                user_id=state["user_id"],
                query=query,
                limit=settings.memory_max_results
            )
            
            return {**state, "memory_context": memories}
        except Exception as e:
            # Log error but continue without memory context
            print(f"Warning: Could not recall memories: {str(e)}")
            return {**state, "memory_context": []}
    
    def ceo_agent(state: CEOState) -> CEOState:
        """
        CEO agent node that processes requests and decides routing.
        """
        messages = list(state["messages"])
        
        # Build system prompt with memory context
        system_prompt = ceo_base_prompt
        
        # Add memory context if available
        if state.get("memory_context"):
            memory_text = "\n\n**Relevant Memories from Past Interactions:**\n"
            for i, memory in enumerate(state["memory_context"], 1):
                memory_text += f"{i}. {memory['content']}"
                if memory.get('metadata'):
                    memory_text += f" (Metadata: {memory['metadata']})"
                memory_text += "\n"
            system_prompt += memory_text
        
        # Add system message
        messages.insert(0, SystemMessage(content=system_prompt))
        
        # Add routing instruction
        routing_instruction = """\n\nBased on the user's request, determine:
1. Which Director should handle this (marketing, finance, hr, sales, strategy, or none)
2. If no Director is needed, respond directly

Respond with your decision and reasoning. If routing to a Director, clearly state which one."""
        
        # Add routing instruction to the last message
        if messages:
            last_msg = messages[-1]
            if isinstance(last_msg, HumanMessage):
                messages[-1] = HumanMessage(content=last_msg.content + routing_instruction)
        
        # Get response from LLM
        response = llm.invoke(messages)
        
        # Parse response to determine routing
        response_text = response.content if hasattr(response, 'content') else str(response)
        next_director = None
        
        response_lower = response_text.lower()
        if "marketing" in response_lower and ("director" in response_lower or "route" in response_lower):
            next_director = "marketing"
        elif "finance" in response_lower and ("director" in response_lower or "route" in response_lower):
            next_director = "finance"
        elif "hr" in response_lower or "human resources" in response_lower:
            next_director = "hr"  # Future implementation
        elif "sales" in response_lower:
            next_director = "sales"  # Future implementation
        elif "strategy" in response_lower:
            next_director = "strategy"  # Future implementation
        
        # Add AI response to messages
        messages.append(response)
        
        return {
            **state,
            "messages": messages,
            "current_task": state.get("current_task", ""),
            "next_director": next_director
        }
    
    def route_to_director(state: CEOState) -> Literal["marketing", "finance", "final_response"]:
        """
        Conditional routing function to determine next step.
        """
        next_director = state.get("next_director")
        
        if next_director == "marketing":
            return "marketing"
        elif next_director == "finance":
            return "finance"
        else:
            return "final_response"
    
    def call_marketing_director(state: CEOState) -> CEOState:
        """Call the Marketing Director subgraph."""
        # Prepare director state
        director_state = {
            "messages": [HumanMessage(content=state.get("current_task", ""))],
            "task": state.get("current_task", ""),
            "context": {
                "user_id": state["user_id"],
                "memory_context": state.get("memory_context", [])
            }
        }
        
        # Invoke director
        result = marketing_director.invoke(director_state)
        
        # Extract director response
        director_response = ""
        if result.get("messages"):
            last_msg = result["messages"][-1]
            director_response = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
        
        return {
            **state,
            "director_response": director_response,
            "messages": state["messages"] + [AIMessage(content=f"[Marketing Director] {director_response}")]
        }
    
    def call_finance_director(state: CEOState) -> CEOState:
        """Call the Finance Director subgraph."""
        # Prepare director state
        director_state = {
            "messages": [HumanMessage(content=state.get("current_task", ""))],
            "task": state.get("current_task", ""),
            "context": {
                "user_id": state["user_id"],
                "memory_context": state.get("memory_context", [])
            }
        }
        
        # Invoke director
        result = finance_director.invoke(director_state)
        
        # Extract director response
        director_response = ""
        if result.get("messages"):
            last_msg = result["messages"][-1]
            director_response = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
        
        return {
            **state,
            "director_response": director_response,
            "messages": state["messages"] + [AIMessage(content=f"[Finance Director] {director_response}")]
        }
    
    def final_response(state: CEOState) -> CEOState:
        """Format final response for the user."""
        # If we have a director response, use it
        if state.get("director_response"):
            final_msg = state["director_response"]
        else:
            # Otherwise, use the CEO's response
            if state["messages"]:
                last_msg = state["messages"][-1]
                final_msg = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
            else:
                final_msg = "I'm here to help with your commercial cleaning business needs."
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=final_msg)]
        }
    
    # Create graph
    workflow = StateGraph(CEOState)
    
    # Add nodes
    workflow.add_node("recall_context", recall_context)
    workflow.add_node("ceo_agent", ceo_agent)
    workflow.add_node("marketing", call_marketing_director)
    workflow.add_node("finance", call_finance_director)
    workflow.add_node("final_response", final_response)
    
    # Set entry point
    workflow.set_entry_point("recall_context")
    
    # Add edges
    workflow.add_edge("recall_context", "ceo_agent")
    workflow.add_conditional_edges(
        "ceo_agent",
        route_to_director,
        {
            "marketing": "marketing",
            "finance": "finance",
            "final_response": "final_response"
        }
    )
    workflow.add_edge("marketing", "final_response")
    workflow.add_edge("finance", "final_response")
    workflow.add_edge("final_response", END)
    
    # Compile with checkpointer if provided
    if checkpointer:
        return workflow.compile(checkpointer=checkpointer)
    else:
        return workflow.compile()


# Factory function to create CEO agent with checkpointer
async def create_ceo_agent_with_checkpointer() -> StateGraph:
    """Create CEO agent with Postgres checkpointer for thread persistence."""
    try:
        # Try to create database pool for checkpointer
        pool = await asyncpg.create_pool(settings.supabase_db_url)
        
        # Create checkpointer
        checkpointer = PostgresSaver(pool)
        
        # Create and return CEO agent with checkpointer
        print("CEO Agent initialized with database checkpointer")
        return create_ceo_agent(checkpointer=checkpointer)
    except Exception as e:
        # If database connection fails, create agent without checkpointer
        print(f"Warning: Could not initialize database checkpointer: {str(e)}")
        print("Continuing without thread persistence (conversation history won't be saved)")
        return create_ceo_agent(checkpointer=None)
