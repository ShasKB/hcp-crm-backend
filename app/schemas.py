from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel


class MaterialIn(BaseModel):
    name: str


class SampleIn(BaseModel):
    product_name: str
    quantity: str = "1"
    lot_number: Optional[str] = None


class FollowUpIn(BaseModel):
    description: str
    due_date: Optional[datetime] = None
    ai_suggested: bool = False


class InteractionCreate(BaseModel):
    hcp_name: str                       # resolved/created server-side into an hcp_id
    interaction_type: str = "Meeting"
    interaction_date: Optional[datetime] = None
    attendees: Optional[str] = None
    topics_discussed: Optional[str] = None
    sentiment: str = "neutral"
    outcomes: Optional[str] = None
    follow_up_actions: Optional[str] = None
    materials: List[MaterialIn] = []
    samples: List[SampleIn] = []
    source: str = "form"                # "form" or "chat"


class InteractionUpdate(BaseModel):
    interaction_type: Optional[str] = None
    interaction_date: Optional[datetime] = None
    attendees: Optional[str] = None
    topics_discussed: Optional[str] = None
    sentiment: Optional[str] = None
    outcomes: Optional[str] = None
    follow_up_actions: Optional[str] = None


class InteractionOut(BaseModel):
    id: str
    hcp_id: str
    interaction_type: str
    interaction_date: datetime
    attendees: Optional[str]
    topics_discussed: Optional[str]
    sentiment: str
    outcomes: Optional[str]
    follow_up_actions: Optional[str]
    source: str

    class Config:
        from_attributes = True


class ChatRequest(BaseModel):
    session_id: str
    message: str
    rep_id: Optional[str] = "demo-rep"


class ChatResponse(BaseModel):
    reply: str
    tool_calls: List[str] = []
    interaction_id: Optional[str] = None
