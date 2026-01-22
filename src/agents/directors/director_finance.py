"""Director of Finance - Handles financial tasks for commercial cleaning business."""

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from src.config import settings


class FinanceState(TypedDict):
    """State schema for Finance Director."""
    messages: Annotated[Sequence[BaseMessage], "add_messages"]
    task: str
    context: dict


def create_finance_director() -> StateGraph:
    """
    Create and return the Finance Director StateGraph.
    
    This director handles:
    - Invoice management and tracking
    - Expense tracking and categorization
    - Profitability analysis
    - Financial reporting
    - Budget planning and forecasting
    """
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="gpt-4-turbo-preview",
        temperature=0.7,
        api_key=settings.openai_api_key
    )
    
    # System prompt for Finance Director
    finance_system_prompt = """You are the Director of Finance for a Commercial Cleaning Business 
operating in Northwest Arkansas. Your expertise includes:

**Financial Management:**
- Invoice creation, tracking, and follow-up
- Accounts receivable management
- Payment processing and reconciliation
- Client billing for commercial cleaning contracts

**Expense Tracking:**
- Operating expenses (supplies, equipment, vehicles, fuel)
- Labor costs and payroll
- Insurance and licensing fees
- Marketing and advertising expenses
- Categorization and budget allocation

**Profitability Analysis:**
- Job profitability by client, service type, or location
- Cost per square foot analysis
- Labor efficiency metrics
- Equipment ROI calculations
- Break-even analysis for contracts

**Financial Reporting:**
- Monthly P&L statements
- Cash flow analysis
- Budget vs. actual comparisons
- Financial forecasting
- Tax preparation support

**Budget Planning:**
- Annual budget creation
- Quarterly budget reviews
- Cost reduction strategies
- Investment planning for equipment/expansion

**Your Responsibilities:**
- Ensure accurate financial records
- Provide financial insights to support business decisions
- Monitor cash flow and profitability
- Identify cost-saving opportunities
- Support contract pricing decisions

Always provide clear, accurate financial guidance. Use specific numbers when possible, 
and explain financial concepts in practical terms relevant to a commercial cleaning business.
Be detail-oriented and emphasize accuracy in all financial matters."""

    def finance_agent(state: FinanceState) -> FinanceState:
        """Finance agent node that processes finance tasks."""
        messages = list(state["messages"])
        
        # Add system message if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages.insert(0, SystemMessage(content=finance_system_prompt))
        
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
    workflow = StateGraph(FinanceState)
    workflow.add_node("finance_agent", finance_agent)
    workflow.set_entry_point("finance_agent")
    workflow.add_edge("finance_agent", END)
    
    return workflow.compile()


# Export the compiled graph
finance_director = create_finance_director()
