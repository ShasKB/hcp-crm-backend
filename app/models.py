
import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Column, String, DateTime, Text, ForeignKey, Enum, Boolean
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.database import Base


def gen_uuid():
    return str(uuid.uuid4())


class SentimentEnum(str, enum.Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class InteractionTypeEnum(str, enum.Enum):
    meeting = "Meeting"
    call = "Call"
    email = "Email"
    conference = "Conference"


class HCP(Base):
    __tablename__ = "hcps"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    name = Column(String(255), nullable=False, index=True)
    specialty = Column(String(255))
    hospital = Column(String(255))
    email = Column(String(255))
    phone = Column(String(50))

    interactions = relationship("Interaction", back_populates="hcp")


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    hcp_id = Column(String(36), ForeignKey("hcps.id"), nullable=False)
    interaction_type = Column(Enum(InteractionTypeEnum), default=InteractionTypeEnum.meeting)
    interaction_date = Column(DateTime, default=datetime.utcnow)
    attendees = Column(Text)                 # comma separated free text
    topics_discussed = Column(Text)
    sentiment = Column(Enum(SentimentEnum), default=SentimentEnum.neutral)
    outcomes = Column(Text)
    follow_up_actions = Column(Text)
    source = Column(String(20), default="form")   # "form" or "chat"
    created_by = Column(String(255))          # rep id / name, set by auth layer
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    hcp = relationship("HCP", back_populates="interactions")
    materials = relationship("Material", back_populates="interaction", cascade="all, delete-orphan")
    samples = relationship("Sample", back_populates="interaction", cascade="all, delete-orphan")
    follow_ups = relationship("FollowUp", back_populates="interaction", cascade="all, delete-orphan")


class Material(Base):
    __tablename__ = "materials"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    interaction_id = Column(String(36), ForeignKey("interactions.id"), nullable=False)
    name = Column(String(255), nullable=False)

    interaction = relationship("Interaction", back_populates="materials")


class Sample(Base):
    __tablename__ = "samples"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    interaction_id = Column(String(36), ForeignKey("interactions.id"), nullable=False)
    product_name = Column(String(255), nullable=False)
    quantity = Column(String(50), default="1")
    lot_number = Column(String(100))

    interaction = relationship("Interaction", back_populates="samples")


class FollowUp(Base):
    __tablename__ = "follow_ups"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    interaction_id = Column(String(36), ForeignKey("interactions.id"), nullable=False)
    description = Column(Text, nullable=False)
    due_date = Column(DateTime, nullable=True)
    ai_suggested = Column(Boolean, default=False)
    completed = Column(Boolean, default=False)

    interaction = relationship("Interaction", back_populates="follow_ups")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    session_id = Column(String(36), nullable=False, index=True)   # groups one chat draft
    role = Column(String(20))          # "user" | "assistant" | "tool"
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
