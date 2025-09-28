# ---- agent.py ----
from typing import TypedDict, Annotated, Sequence, Optional, List
from uuid import uuid4
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from models import EmailMessage, AlertResult, ErrorEmailSummary, PlannerOutput, DebugResult
from tools import fetch_emails, classify_email, gather_code_context, debug_code, manage_repository_branch
from knowledge_base import lookup_knowledge, store_knowledge, init_db
from pydantic import BaseModel, Field
import sys


class GraphState(BaseModel):
    # This remains the same
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # State fields using Pydantic defaults and types
    sender_filter: str
    max_emails: int = 5
    repo_path: str = "."
    repo_url: Optional[str] = None
    branch_name: str = "main"
    emails: List[EmailMessage] = Field(default_factory=list)
    current_email_index: int = 0
    error_emails: List[ErrorEmailSummary]= Field(default_factory=list)
    final_output: Optional[PlannerOutput] = None

# ---- Graph Nodes ----
def fetch_git_repo_node(state: GraphState) -> GraphState:
    """Node to fetch/update git repository if repo_url is provided"""
    if not state.repo_url:
        # Skip if no repo URL provided
        return {**state.model_dump(), 
                "messages": state.messages + [AIMessage(content="No repository URL provided, skipping git fetch")]}
    
    try:
        result = manage_repository_branch.invoke({
            "repo_url": state.repo_url,
            "local_path": state.repo_path,
            "branch_name": state.branch_name
        })
        return {**state.model_dump(), 
                "messages": state.messages + [AIMessage(content=f"Git operation result: {result}")]}
    except Exception as e:
        return {**state.model_dump(), 
                "messages": state.messages + [AIMessage(content=f"Git operation failed: {str(e)}")]}



def fetch_emails_node(state: GraphState) -> GraphState:
    emails_data = fetch_emails.invoke({
        "sender_filter": state.sender_filter,
        "max_emails": state.max_emails
    })
    emails = [EmailMessage(**email_data) for email_data in emails_data]
    
    # FIX: use **state.model_dump() and state.messages
    return {**state.model_dump(), 
            "emails": emails, 
            "current_email_index": 0, 
            "error_emails": [],
            "messages": state.messages + [AIMessage(content=f"Fetched {len(emails)} emails")]}

def classify_email_node(state: GraphState) -> GraphState:
    emails, current_index = state.emails, state.current_email_index
    if current_index >= len(emails):
        return state
    current_email = emails[current_index]
    classification = classify_email.invoke({"subject": current_email.subject or "", "body": current_email.body or ""})
    alert_result = AlertResult(**classification)
    if alert_result.isError:
        # FIX: use state.error_emails
        state.error_emails.append(ErrorEmailSummary(email_message=current_email, classification_result=alert_result))
        
    # FIX: use **state.model_dump() and state.messages
    return {**state.model_dump(), "messages": state.messages + [AIMessage(content=f"Classified email {current_index+1}: {'Error' if alert_result.isError else 'OK'}")]}

def gather_context_node(state: GraphState) -> GraphState:
    repo_path = state.repo_path
    for error_email in state.error_emails:
        if error_email.debugging_analysis is None and error_email.classification_result.errorMessage:
            code_context = gather_code_context.invoke({"repo_path": repo_path, "trace": error_email.classification_result.errorMessage})
            error_email.code_context = code_context
            
    # FIX: use **state.model_dump(), state.messages, and state.error_emails
    return {**state.model_dump(), "messages": state.messages + [AIMessage(content=f"Gathered context for {len(state.error_emails)} errors")]}

async  def lookup_knowledge_node(state: GraphState) -> GraphState:

    print(f"--- ENTERING LOOKUP KNOWLEDGE --- State Dump: {state.model_dump_json(indent=2)}", file=sys.stderr, flush=True)


    error_emails = state.error_emails
    if not error_emails:
        return state

    latest_error = error_emails[-1]
    error_msg = latest_error.classification_result.errorMessage

    if not error_msg:
        return state

    cached_result = await lookup_knowledge(error_msg)
    
    # FIX: use **state.model_dump() and state.messages for return statements
    if cached_result:
        latest_error.debugging_analysis = cached_result
        return {**state.model_dump(), "messages": state.messages + [AIMessage(content="Found existing analysis in knowledge base.")]}
        
    return {**state.model_dump(), "messages": state.messages + [AIMessage(content="No existing analysis found, proceeding to debug.")]}

async def debug_errors_node(state: GraphState) -> GraphState:
    for error_email in state.error_emails:
        # Check if analysis already exists (from cache)
        if error_email.debugging_analysis is not None:
            continue
            
        if hasattr(error_email, 'code_context'):
            result = debug_code.invoke({"error_msg": error_email.classification_result.errorMessage or "", "code_context": error_email.code_context})
            debug_result = DebugResult(**result)
            error_email.debugging_analysis = debug_result
            await store_knowledge(error_email.classification_result.errorMessage, debug_result) # Store the new knowledge

    # FIX: use **state.model_dump() and state.messages
    return {**state.model_dump(), "messages": state.messages + [AIMessage(content=f"Debug analysis done")]}

def create_summary_node(state: GraphState) -> GraphState:
    # FIX: use state.emails and state.error_emails
    summary = f"Processed {len(state.emails)} emails, found {len(state.error_emails)} errors."
    
    # FIX: use state.emails and state.error_emails
    final_output = PlannerOutput(emails_processed=len(state.emails), error_emails=state.error_emails, summary=summary)
    
    # FIX: use **state.model_dump() and state.messages
    return {**state.model_dump(), "final_output": final_output, "messages": state.messages + [AIMessage(content=summary)]}

def should_continue_processing(state: GraphState) -> str:
    # FIX: use state.current_email_index and state.emails
    return "continue" if state.current_email_index < len(state.emails) - 1 else "lookup_knowledge"

def increment_email_index(state: GraphState) -> GraphState:
    # FIX: use **state.model_dump() and state.current_email_index
    return {**state.model_dump(), "current_email_index": state.current_email_index + 1}

async def build_email_debug_graph():
    import aiosqlite
        
    await init_db()  # Initialize the database on startup
    conn = await aiosqlite.connect("planner_history.db")    
    memory = AsyncSqliteSaver(conn=conn)  
    workflow = StateGraph(GraphState)
    # Add the new git fetch node
    workflow.add_node("fetch_git_repo", fetch_git_repo_node)
    workflow.add_node("fetch_emails", fetch_emails_node)
    workflow.add_node("classify_email", classify_email_node)
    workflow.add_node("increment_index", increment_email_index)
    workflow.add_node("gather_context", gather_context_node)
    workflow.add_node("lookup_knowledge", lookup_knowledge_node)
    workflow.add_node("debug_errors", debug_errors_node)
    workflow.add_node("create_summary", create_summary_node)


    # Set entry point to fetch git repo first
    workflow.set_entry_point("fetch_git_repo")

     # Connect git fetch to email fetch
    workflow.add_edge("fetch_git_repo", "fetch_emails")
    workflow.add_edge("fetch_emails", "classify_email")
    
    # FIX: use should_continue_processing (already fixed internally)
    workflow.add_conditional_edges("classify_email", should_continue_processing,
        {"continue": "increment_index", "lookup_knowledge": "lookup_knowledge"})
        
    workflow.add_edge("increment_index", "classify_email")
    workflow.add_edge("gather_context", "debug_errors")
    
    # This was already fixed in the previous exchange
    workflow.add_conditional_edges(
        "lookup_knowledge",
        lambda state: "skip_debug" if state.error_emails and state.error_emails[-1].debugging_analysis else "gather_context",
        {"skip_debug": "create_summary", "gather_context": "gather_context"}
    )
    workflow.add_edge("debug_errors", "create_summary")
    workflow.add_edge("create_summary", END)

    return workflow.compile(checkpointer=memory)