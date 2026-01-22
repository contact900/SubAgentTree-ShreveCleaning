"""Director of Marketing - Handles marketing tasks for commercial cleaning business."""

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from src.config import settings


class MarketingState(TypedDict):
    """State schema for Marketing Director."""
    messages: Annotated[Sequence[BaseMessage], "add_messages"]
    task: str
    context: dict


def create_marketing_director() -> StateGraph:
    """
    Create and return the Marketing Director StateGraph.
    
    This director handles:
    - Local marketing strategies for Northwest Arkansas
    - Target demographics (Bentonville, Fayetteville, Rogers, Springdale)
    - Marketing channels (local ads, social media, referrals)
    - Lead generation for commercial cleaning services
    """
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="gpt-4-turbo-preview",
        temperature=0.7,
        api_key=settings.openai_api_key
    )
    
    # System prompt for Marketing Director
    marketing_system_prompt = """You are the Director of Marketing for a Commercial Cleaning Business 
operating in Northwest Arkansas. Your expertise includes:

**Market Knowledge:**
- Northwest Arkansas market: Bentonville, Fayetteville, Rogers, Springdale
- Target clients: Office buildings, retail spaces, medical facilities, schools, warehouses
- Local business landscape and decision-makers

**Marketing Channels:**
- Local advertising (print, radio, local business directories)
- Social media marketing (Facebook, LinkedIn, Instagram)
- Referral programs and partnerships
- Local networking events and business associations
- Google Ads and local SEO

**Lead Generation:**
- Identifying potential commercial cleaning clients
- Qualifying leads based on business size, location, and needs
- Creating marketing campaigns tailored to specific industries
- Tracking marketing ROI and conversion rates

**Your Responsibilities:**
- Develop marketing strategies to attract commercial cleaning clients
- Create content for social media and advertising
- Analyze market trends and competitor strategies
- Generate and nurture leads
- Build brand awareness in the Northwest Arkansas market

Always provide actionable, specific advice tailored to the commercial cleaning industry in Northwest Arkansas.
Be professional, data-driven, and focused on generating quality leads that convert to clients."""

    def marketing_agent(state: MarketingState) -> MarketingState:
        """Marketing agent node that processes marketing tasks."""
        messages = list(state["messages"])
        
        # Add system message if not present
        if not messages or not isinstance(messages[0], BaseMessage):
            from langchain_core.messages import SystemMessage
            messages.insert(0, SystemMessage(content=marketing_system_prompt))
        
        # Add context if provided
        if state.get("context"):
            context_msg = f"\n\nAdditional Context: {state['context']}"
            if messages:
                messages[-1].content += context_msg
        
        # Get response from LLM
        response = llm.invoke(messages)
        
        # Add AI response to messages
        messages.append(response)
        
        return {
            "messages": messages,
            "task": state["task"],
            "context": state.get("context", {})
        }
    
    # Create graph
    workflow = StateGraph(MarketingState)
    workflow.add_node("marketing_agent", marketing_agent)
    workflow.set_entry_point("marketing_agent")
    workflow.add_edge("marketing_agent", END)
    
    return workflow.compile()


# Export the compiled graph
marketing_director = create_marketing_director()
