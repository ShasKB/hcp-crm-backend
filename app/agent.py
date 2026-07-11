
import os
import json
from typing import Annotated, TypedDict, List

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app import models

load_dotenv()

PRIMARY_MODEL = os.getenv("GROQ_PRIMARY_MODEL", "gemma2-9b-it")
CONTEXT_MODEL = os.getenv("GROQ_CONTEXT_MODEL", "llama-3.3-70b-versatile")

# gemma2-9b-it is fast/cheap and does the turn-by-turn tool routing.
# llama-3.3-70b-versatile is used only when we need stronger multi-step
# reasoning, e.g. summarizing a long free-text voice note before extraction.
llm = ChatGroq(model=PRIMARY_MODEL, temperature=0, api_key=os.getenv("GROQ_API_KEY"))
context_llm = ChatGroq(model=CONTEXT_MODEL, temperature=0, api_key=os.getenv("GROQ_API_KEY"))


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

@tool
def search_hcp(name: str) -> str:
    """Look up a Healthcare Professional by name. Returns the matching HCP's
    id/specialty/hospital as JSON, or a not_found flag if no match exists."""
    db: Session = SessionLocal()
    try:
        match = db.query(models.HCP).filter(models.HCP.name.ilike(f"%{name}%")).first()
        if not match:
            return json.dumps({"found": False, "query": name})
        return json.dumps({
            "found": True,
            "id": match.id,
            "name": match.name,
            "specialty": match.specialty,
            "hospital": match.hospital,
        })
    finally:
        db.close()


@tool
def log_interaction(
    hcp_name: str,
    interaction_type: str = "Meeting",
    topics_discussed: str = "",
    sentiment: str = "neutral",
    outcomes: str = "",
    materials: List[str] = [],
    samples: List[str] = [],
) -> str:
    """Create a new logged HCP interaction. `sentiment` must be one of
    positive/neutral/negative. `materials` and `samples` are lists of plain
    names (e.g. ["OncoBoost Phase III PDF"], ["OncoBoost 50mg x2"]). Use this
    whenever the rep describes a visit/call/email that hasn't been saved yet."""
    db: Session = SessionLocal()
    try:
        hcp = db.query(models.HCP).filter(models.HCP.name.ilike(f"%{hcp_name}%")).first()
        if not hcp:
            hcp = models.HCP(name=hcp_name)
            db.add(hcp)
            db.flush()

        interaction = models.Interaction(
            hcp_id=hcp.id,
            interaction_type=interaction_type,
            topics_discussed=topics_discussed,
            sentiment=sentiment,
            outcomes=outcomes,
            source="chat",
        )
        db.add(interaction)
        db.flush()

        for m in materials:
            db.add(models.Material(interaction_id=interaction.id, name=m))
        for s in samples:
            db.add(models.Sample(interaction_id=interaction.id, product_name=s))

        db.commit()
        return json.dumps({"status": "logged", "interaction_id": interaction.id, "hcp_id": hcp.id})
    finally:
        db.close()


@tool
def edit_interaction(interaction_id: str, field: str, new_value: str) -> str:
    """Modify a single field on an already-logged interaction. Valid fields:
    interaction_type, topics_discussed, sentiment, outcomes,
    follow_up_actions. Use when the rep corrects or adds detail to something
    already saved (e.g. 'change sentiment to positive')."""
    db: Session = SessionLocal()
    try:
        interaction = db.query(models.Interaction).get(interaction_id)
        if not interaction:
            return json.dumps({"status": "error", "reason": "interaction_not_found"})
        if not hasattr(interaction, field):
            return json.dumps({"status": "error", "reason": f"unknown_field:{field}"})
        setattr(interaction, field, new_value)
        db.commit()
        return json.dumps({"status": "updated", "interaction_id": interaction_id, "field": field})
    finally:
        db.close()


@tool
def log_sample(interaction_id: str, product_name: str, quantity: str = "1", lot_number: str = "") -> str:
    """Record a product sample distributed during a specific interaction.
    Kept separate from log_interaction so samples can be audited/added
    after the fact for compliance tracking."""
    db: Session = SessionLocal()
    try:
        interaction = db.query(models.Interaction).get(interaction_id)
        if not interaction:
            return json.dumps({"status": "error", "reason": "interaction_not_found"})
        sample = models.Sample(
            interaction_id=interaction_id,
            product_name=product_name,
            quantity=quantity,
            lot_number=lot_number or None,
        )
        db.add(sample)
        db.commit()
        return json.dumps({"status": "sample_logged", "sample_id": sample.id})
    finally:
        db.close()


@tool
def schedule_followup(interaction_id: str, description: str, due_date: str = "", ai_suggested: bool = True) -> str:
    """Create a follow-up action tied to an interaction, e.g. 'schedule
    follow-up meeting in 2 weeks' or 'send OncoBoost Phase III PDF'. due_date
    is an ISO date string, optional."""
    db: Session = SessionLocal()
    try:
        followup = models.FollowUp(
            interaction_id=interaction_id,
            description=description,
            ai_suggested=ai_suggested,
        )
        db.add(followup)
        db.commit()
        return json.dumps({"status": "followup_created", "followup_id": followup.id})
    finally:
        db.close()


TOOLS = [search_hcp, log_interaction, edit_interaction, log_sample, schedule_followup]
llm_with_tools = llm.bind_tools(TOOLS)


# --------------------------------------------------------------------------
# Graph state + nodes
# --------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]


SYSTEM_PROMPT = SystemMessage(content=(
    "You are the AI Assistant embedded in a pharma CRM's 'Log HCP Interaction' "
    "screen. Field reps describe visits/calls in plain English; you extract "
    "structured data and call the right tool(s) to persist it. Always resolve "
    "the HCP with search_hcp before log_interaction if you're unsure the HCP "
    "already exists. Infer sentiment (positive/neutral/negative) from tone "
    "when not stated explicitly. When a rep mentions a next step ('follow up "
    "in 2 weeks', 'send the brochure'), call schedule_followup for it. Keep "
    "replies short and confirm exactly what was saved."
))


def agent_node(state: AgentState):
    response = llm_with_tools.invoke([SYSTEM_PROMPT, *state["messages"]])
    return {"messages": [response]}


def tools_node(state: AgentState):
    last = state["messages"][-1]
    outputs = []
    tool_map = {t.name: t for t in TOOLS}
    for call in last.tool_calls:
        result = tool_map[call["name"]].invoke(call["args"])
        outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": outputs}


def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tools_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

hcp_agent = graph.compile()


def run_agent(messages: List[AnyMessage]) -> AgentState:
    """Entry point used by the FastAPI /api/chat route."""
    return hcp_agent.invoke({"messages": messages})
