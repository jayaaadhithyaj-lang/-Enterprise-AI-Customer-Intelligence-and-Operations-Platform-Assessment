from datetime import datetime, timezone
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    Float,
)
from sqlalchemy.orm import declarative_base, sessionmaker
from src.common.config import Config

Config.check_database_url()

engine = create_engine(Config.DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class ChatMessage(Base):
    __tablename__ = "conversation_history"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), index=True, nullable=False)
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), nullable=False, unique=True, index=True)
    summary = Column(Text, nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class PendingAction(Base):
    __tablename__ = "pending_actions"

    id = Column(Integer, primary_key=True, index=True)
    action_id = Column(String(100), unique=True, index=True, nullable=False)
    session_id = Column(String(100), index=True, nullable=False)
    action_type = Column(String(100), nullable=False)
    payload = Column(Text, nullable=False)
    status = Column(String(30), default="pending", nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    approved_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)


class AgentAuditLog(Base):
    __tablename__ = "agent_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(100), index=True, nullable=False)
    session_id = Column(String(100), index=True, nullable=False)
    event_type = Column(String(100), nullable=False)
    details = Column(Text, nullable=True)
    cost = Column(Float, default=0.0, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

def create_tables():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def save_message(db, session_id, role, content):
    message = ChatMessage(session_id=session_id, role=role, content=content)
    try:
        db.add(message)
        db.commit()
        db.refresh(message)
        return message
    except Exception:
        db.rollback()
        raise


def get_conversation_history(db, session_id, limit=20):
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(limit)
        .all()
    )
    return list(reversed(messages))


def get_messages_to_summarize(db, session_id, keep_last=20):
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .all()
    )
    if len(messages) <= keep_last:
        return []

    older_messages = messages[keep_last:]
    return list(reversed(older_messages))


def get_conversation_summary(db, session_id):
    return (
        db.query(ConversationSummary)
        .filter(ConversationSummary.session_id == session_id)
        .first()
    )


def save_conversation_summary(db, session_id, summary_text):
    summary_record = get_conversation_summary(db, session_id)

    try:
        if summary_record:
            summary_record.summary = summary_text
            summary_record.updated_at = datetime.now(timezone.utc)
        else:
            summary_record = ConversationSummary(
                session_id=session_id,
                summary=summary_text,
            )
            db.add(summary_record)

        db.commit()
        db.refresh(summary_record)
        return summary_record
    except Exception:
        db.rollback()
        raise


def delete_summarized_messages(db, message_ids):
    if not message_ids:
        return

    try:
        (
            db.query(ChatMessage)
            .filter(ChatMessage.id.in_(message_ids))
            .delete(synchronize_session=False)
        )
        db.commit()
    except Exception:
        db.rollback()
        raise


def create_pending_action(db, action_id, session_id, action_type, payload):
    action = PendingAction(
        action_id=action_id,
        session_id=session_id,
        action_type=action_type,
        payload=payload,
        status="pending",
    )

    try:
        db.add(action)
        db.commit()
        db.refresh(action)
        return action
    except Exception:
        db.rollback()
        raise


def get_pending_action(db, action_id):
    return db.query(PendingAction).filter(PendingAction.action_id == action_id).first()


def update_pending_action(db, action_id, status):
    action = get_pending_action(db, action_id)

    if action is None:
        return None
    try:
        action.status = status

        if status == "approved":
            action.approved_at = datetime.now(timezone.utc)

        if status in ("completed", "rejected", "failed"):
            action.completed_at = datetime.now(timezone.utc)

        db.commit()
        db.refresh(action)
        return action
    except Exception:
        db.rollback()
        raise

def save_audit_log(db, run_id, session_id, event_type, details=None, cost=0.0):
    log = AgentAuditLog(
        run_id=run_id,
        session_id=session_id,
        event_type=event_type,
        details=details,
        cost=cost,
    )
    try:
        db.add(log)
        db.commit()
        db.refresh(log)
        return log
    except Exception:
        db.rollback()
        raise

def get_audit_logs(db, run_id):
    return (
        db.query(AgentAuditLog)
        .filter(AgentAuditLog.run_id == run_id)
        .order_by(AgentAuditLog.created_at.asc(), AgentAuditLog.id.asc())
        .all()
    )

def close_database():
    engine.dispose()


if __name__ == "__main__":
    print("Checking database connection and creating tables...")
    create_tables()
    print("Database tables are ready.")
