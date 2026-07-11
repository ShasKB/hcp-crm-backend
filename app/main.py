from datetime import datetime
from typing import List

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage, AIMessage
from sqlalchemy.orm import Session

from app.database import Base, engine, get_db
from app import models, schemas
from app.agent import run_agent

Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI-First CRM — HCP Module")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory per-session chat history for the demo. Swap for the ChatMessage
# table (already modeled) if you need history to survive a server restart.
_SESSION_HISTORY: dict[str, list] = {}


# ---------------------------------------------------------------- structured form

@app.post("/api/interactions", response_model=schemas.InteractionOut)
def create_interaction(payload: schemas.InteractionCreate, db: Session = Depends(get_db)):
    hcp = db.query(models.HCP).filter(models.HCP.name.ilike(f"%{payload.hcp_name}%")).first()
    if not hcp:
        hcp = models.HCP(name=payload.hcp_name)
        db.add(hcp)
        db.flush()

    interaction = models.Interaction(
        hcp_id=hcp.id,
        interaction_type=payload.interaction_type,
        interaction_date=payload.interaction_date or datetime.utcnow(),
        attendees=payload.attendees,
        topics_discussed=payload.topics_discussed,
        sentiment=payload.sentiment,
        outcomes=payload.outcomes,
        follow_up_actions=payload.follow_up_actions,
        source=payload.source,
    )
    db.add(interaction)
    db.flush()

    for m in payload.materials:
        db.add(models.Material(interaction_id=interaction.id, name=m.name))
    for s in payload.samples:
        db.add(models.Sample(interaction_id=interaction.id, product_name=s.product_name,
                              quantity=s.quantity, lot_number=s.lot_number))

    db.commit()
    db.refresh(interaction)
    return interaction


@app.get("/api/interactions", response_model=List[schemas.InteractionOut])
def list_interactions(db: Session = Depends(get_db)):
    return db.query(models.Interaction).order_by(models.Interaction.created_at.desc()).all()


@app.get("/api/interactions/{interaction_id}", response_model=schemas.InteractionOut)
def get_interaction(interaction_id: str, db: Session = Depends(get_db)):
    interaction = db.query(models.Interaction).get(interaction_id)
    if not interaction:
        raise HTTPException(404, "Interaction not found")
    return interaction


@app.patch("/api/interactions/{interaction_id}", response_model=schemas.InteractionOut)
def update_interaction(interaction_id: str, payload: schemas.InteractionUpdate, db: Session = Depends(get_db)):
    interaction = db.query(models.Interaction).get(interaction_id)
    if not interaction:
        raise HTTPException(404, "Interaction not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(interaction, field, value)
    db.commit()
    db.refresh(interaction)
    return interaction


# ---------------------------------------------------------------- AI chat (LangGraph agent)

@app.post("/api/chat", response_model=schemas.ChatResponse)
def chat(payload: schemas.ChatRequest):
    history = _SESSION_HISTORY.setdefault(payload.session_id, [])
    history.append(HumanMessage(content=payload.message))

    result = run_agent(history)
    _SESSION_HISTORY[payload.session_id] = result["messages"]

    final_ai_msgs = [m for m in result["messages"] if isinstance(m, AIMessage) and m.content]
    reply = final_ai_msgs[-1].content if final_ai_msgs else "Done."

    tool_calls_made = [
        tc["name"] for m in result["messages"]
        if isinstance(m, AIMessage) for tc in (m.tool_calls or [])
    ]

    return schemas.ChatResponse(reply=reply, tool_calls=tool_calls_made)


@app.get("/api/health")
def health():
    return {"status": "ok"}
