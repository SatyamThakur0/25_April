"""
================================================================================
PROJECT 3: Intelligent Customer Support Chatbot
================================================================================
Author      : MLOps Assessment
Description : NLP-powered customer support chatbot with intent classification,
              context-aware responses, mock CRM integration, and a ticketing
              system — all served via a FastAPI REST endpoint.
Dataset     : customer_support_data.csv
              Columns: Query, Intent, Response
Requirements: pip install fastapi uvicorn scikit-learn pandas numpy
Run API     : uvicorn project3_customer_support_chatbot:app --reload
              OR python project3_customer_support_chatbot.py  (demo mode)
================================================================================
"""

from __future__ import annotations

import json
import logging
import re
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CustomerSupportChatbot")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = Path("customer_support_data.csv")
CONFIDENCE_THRESHOLD = 0.20   # min confidence for intent match (low due to small training set)
MAX_CONTEXT_TURNS = 5         # conversational history window


# ============================================================================
# STEP 1 — DATA INGESTION
# ============================================================================

class ChatDataIngestion:
    """Loads and validates the customer support Q&A dataset."""

    # Built-in fallback intents in case the CSV only has 4 rows
    FALLBACK_DATA = [
        {"Query": "Where is my order?", "Intent": "Order_Status",
         "Response": "Your order is on the way."},
        {"Query": "Track my shipment", "Intent": "Order_Status",
         "Response": "You can track your shipment via the tracking link."},
        {"Query": "Cancel my order", "Intent": "Cancel_Order",
         "Response": "Your order has been cancelled."},
        {"Query": "I want to cancel", "Intent": "Cancel_Order",
         "Response": "We have initiated the cancellation of your order."},
        {"Query": "Refund status", "Intent": "Refund_Query",
         "Response": "Refund will be processed soon."},
        {"Query": "When will I get my money back?", "Intent": "Refund_Query",
         "Response": "Your refund should appear within 5-7 business days."},
        {"Query": "I have a complaint", "Intent": "Complaint",
         "Response": "We apologize for the inconvenience. Let me raise a ticket."},
        {"Query": "This product is defective", "Intent": "Complaint",
         "Response": "Sorry to hear that. We will arrange a replacement."},
        {"Query": "Talk to a human agent", "Intent": "Human_Handoff",
         "Response": "Connecting you to a live agent now."},
        {"Query": "I need help from a person", "Intent": "Human_Handoff",
         "Response": "Transferring you to a support representative."},
        {"Query": "What are your business hours?", "Intent": "General_Inquiry",
         "Response": "We are available 24/7 for online support."},
        {"Query": "How do I reset my password?", "Intent": "General_Inquiry",
         "Response": "Click Forgot Password on the login page."},
    ]

    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)

    def load(self) -> pd.DataFrame:
        logger.info("Loading chat dataset from: %s", self.data_path)
        if not self.data_path.exists():
            logger.warning("Dataset not found; using built-in fallback data.")
            return pd.DataFrame(self.FALLBACK_DATA)

        df = pd.read_csv(self.data_path)
        self._validate(df)

        # Augment tiny datasets with fallback samples
        if len(df) < 10:
            logger.info(
                "Dataset has only %d rows. Augmenting with built-in samples.", len(df)
            )
            df = pd.concat(
                [df, pd.DataFrame(self.FALLBACK_DATA)], ignore_index=True
            ).drop_duplicates(subset="Query")

        logger.info("Dataset ready: %d query-intent-response pairs.", len(df))
        return df

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        required = {"Query", "Intent", "Response"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")


# ============================================================================
# STEP 2 — NLP INTENT CLASSIFIER
# ============================================================================

class IntentClassifier:
    """
    TF-IDF + Logistic Regression pipeline for intent classification.
    Provides confidence scores for threshold-based fallback handling.
    """

    def __init__(self) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True,
                stop_words="english",
                strip_accents="unicode",
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                C=1.5,
                solver="lbfgs",
                random_state=42,
            )),
        ])
        self.classes_: list[str] = []

    def fit(self, X: pd.Series, y: pd.Series) -> "IntentClassifier":
        self.pipeline.fit(X, y)
        self.classes_ = list(self.pipeline.classes_)
        logger.info("Intent classifier trained on %d samples, %d intents.",
                    len(X), len(self.classes_))
        return self

    def predict(self, query: str) -> tuple[str, float]:
        """
        Returns (predicted_intent, confidence_score).
        Falls back to 'Unknown' if confidence < threshold.
        """
        query_clean = self._preprocess(query)
        proba = self.pipeline.predict_proba([query_clean])[0]
        max_idx = int(np.argmax(proba))
        confidence = float(proba[max_idx])
        intent = self.classes_[max_idx] if confidence >= CONFIDENCE_THRESHOLD else "Unknown"
        return intent, confidence

    def evaluate(self, X_test: pd.Series, y_test: pd.Series) -> dict:
        """Evaluate classifier and return a classification report dict."""
        X_clean = X_test.map(self._preprocess)
        y_pred = self.pipeline.predict(X_clean)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        logger.info(
            "Classifier accuracy: %.3f  macro-F1: %.3f",
            report["accuracy"],
            report["macro avg"]["f1-score"],
        )
        return report

    @staticmethod
    def _preprocess(text: str) -> str:
        """Lowercase, remove punctuation, normalize whitespace."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text


# ============================================================================
# STEP 3 — RESPONSE GENERATOR
# ============================================================================

class ResponseGenerator:
    """
    Maps classified intents to responses using the training corpus.
    Handles context-aware multi-turn conversation and fallback responses.
    """

    FALLBACK_RESPONSES = {
        "Unknown": (
            "I'm sorry, I didn't quite understand that. Could you please "
            "rephrase? Alternatively, I can connect you with a human agent."
        ),
        "Human_Handoff": (
            "Let me connect you with one of our support specialists right away."
        ),
    }

    def __init__(self, df: pd.DataFrame) -> None:
        # Build intent → list of possible responses mapping
        self.intent_responses: dict[str, list[str]] = (
            df.groupby("Intent")["Response"].apply(list).to_dict()
        )

    def generate(
        self,
        intent: str,
        confidence: float,
        context: list[dict],
    ) -> str:
        """
        Generate a context-aware response for the given intent.

        Parameters
        ----------
        intent     : Classified intent label
        confidence : Classifier confidence (0–1)
        context    : Recent conversation turns [{role, content}]
        """
        # Low-confidence or unknown → ask for clarification
        if intent == "Unknown" or confidence < CONFIDENCE_THRESHOLD:
            return self.FALLBACK_RESPONSES["Unknown"]

        # Check if user previously requested human handoff
        if self._context_contains(context, "Human_Handoff"):
            return "You are already in the queue for a human agent. Please hold."

        # Retrieve best response for the intent
        responses = self.intent_responses.get(intent)
        if not responses:
            return self.FALLBACK_RESPONSES["Unknown"]

        # Simple round-robin selection based on conversation length
        idx = len(context) % len(responses)
        return responses[idx]

    @staticmethod
    def _context_contains(context: list[dict], intent_keyword: str) -> bool:
        """Check if a specific intent keyword appears in recent context."""
        for turn in context[-MAX_CONTEXT_TURNS:]:
            if intent_keyword.lower() in str(turn.get("intent", "")).lower():
                return True
        return False


# ============================================================================
# STEP 4 — MOCK CRM SYSTEM
# ============================================================================

class MockCRMSystem:
    """
    Simulates a CRM backend with customer lookup and order history.
    In production, replace with actual CRM API calls.
    """

    MOCK_CUSTOMERS: dict[str, dict] = {
        "C001": {
            "name": "Ananya Sharma",
            "email": "ananya@example.com",
            "tier": "Gold",
            "orders": [
                {"order_id": "ORD-2024-001", "status": "Delivered", "amount": 4599},
                {"order_id": "ORD-2024-002", "status": "In Transit", "amount": 1299},
            ],
            "open_tickets": 0,
        },
        "C002": {
            "name": "Rohan Mehta",
            "email": "rohan@example.com",
            "tier": "Silver",
            "orders": [
                {"order_id": "ORD-2024-010", "status": "Processing", "amount": 799},
            ],
            "open_tickets": 1,
        },
    }

    def get_customer(self, customer_id: str) -> dict | None:
        """Fetch customer data by ID. Returns None if not found."""
        customer = self.MOCK_CUSTOMERS.get(customer_id)
        if customer:
            logger.info("CRM lookup: customer %s found.", customer_id)
        else:
            logger.warning("CRM lookup: customer %s not found.", customer_id)
        return customer

    def get_latest_order(self, customer_id: str) -> dict | None:
        """Return the most recent order for a customer."""
        customer = self.get_customer(customer_id)
        if customer and customer["orders"]:
            return customer["orders"][-1]
        return None


# ============================================================================
# STEP 5 — TICKETING SYSTEM
# ============================================================================

@dataclass
class Ticket:
    """Represents a support ticket."""
    ticket_id: str
    customer_id: str
    query: str
    intent: str
    priority: str
    status: str
    created_at: str
    assigned_to: str = "Unassigned"

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "customer_id": self.customer_id,
            "query": self.query,
            "intent": self.intent,
            "priority": self.priority,
            "status": self.status,
            "created_at": self.created_at,
            "assigned_to": self.assigned_to,
        }


class TicketingSystem:
    """
    In-memory ticketing system. In production, integrate with
    Zendesk, ServiceNow, or Jira Service Management APIs.
    """

    HIGH_PRIORITY_INTENTS = {"Complaint", "Human_Handoff", "Refund_Query"}

    def __init__(self) -> None:
        self._tickets: dict[str, Ticket] = {}

    def raise_ticket(self, customer_id: str, query: str, intent: str) -> Ticket:
        """Create and store a new support ticket."""
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        priority = "HIGH" if intent in self.HIGH_PRIORITY_INTENTS else "NORMAL"
        ticket = Ticket(
            ticket_id=ticket_id,
            customer_id=customer_id,
            query=query,
            intent=intent,
            priority=priority,
            status="OPEN",
            created_at=datetime.utcnow().isoformat(),
        )
        self._tickets[ticket_id] = ticket
        logger.info(
            "Ticket raised: %s | Intent: %s | Priority: %s",
            ticket_id, intent, priority,
        )
        return ticket

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        return self._tickets.get(ticket_id)

    def list_tickets(self, customer_id: str | None = None) -> list[dict]:
        tickets = list(self._tickets.values())
        if customer_id:
            tickets = [t for t in tickets if t.customer_id == customer_id]
        return [t.to_dict() for t in tickets]


# ============================================================================
# STEP 6 — CHATBOT ORCHESTRATOR
# ============================================================================

class ChatbotOrchestrator:
    """
    Ties together intent classification, response generation,
    CRM lookups, and ticket creation for a full conversation turn.
    """

    TICKET_TRIGGER_INTENTS = {"Complaint", "Human_Handoff", "Refund_Query"}

    def __init__(
        self,
        classifier: IntentClassifier,
        response_generator: ResponseGenerator,
        crm: MockCRMSystem,
        ticketing: TicketingSystem,
    ) -> None:
        self.classifier = classifier
        self.response_generator = response_generator
        self.crm = crm
        self.ticketing = ticketing
        # Per-session context: session_id → list of turns
        self._sessions: dict[str, list[dict]] = {}

    # ------------------------------------------------------------------
    def chat(
        self,
        query: str,
        session_id: str,
        customer_id: str | None = None,
    ) -> dict:
        """
        Process a single user message and return a structured response.

        Parameters
        ----------
        query       : Raw user input
        session_id  : Unique conversation session identifier
        customer_id : Optional CRM customer ID for personalisation

        Returns
        -------
        dict with keys: intent, confidence, response, ticket, crm_data,
                        session_id, timestamp
        """
        # Retrieve or create conversation context
        context = self._sessions.setdefault(session_id, [])

        # 1. Classify intent
        intent, confidence = self.classifier.predict(query)

        # 2. CRM lookup (if customer_id provided)
        crm_data: dict | None = None
        if customer_id:
            crm_data = self.crm.get_customer(customer_id)
            if crm_data and intent == "Order_Status":
                order = self.crm.get_latest_order(customer_id)
                if order:
                    # Inject order status into context for personalised reply
                    context.append({
                        "role": "system",
                        "content": f"Latest order: {order}",
                    })

        # 3. Generate response
        response_text = self.response_generator.generate(intent, confidence, context)

        # Personalise with customer name if available
        if crm_data:
            response_text = f"Hi {crm_data['name']}, {response_text.lower()}"

        # 4. Raise ticket for high-priority intents
        ticket: dict | None = None
        if intent in self.TICKET_TRIGGER_INTENTS:
            t = self.ticketing.raise_ticket(
                customer_id=customer_id or "anonymous",
                query=query,
                intent=intent,
            )
            ticket = t.to_dict()
            response_text += f" (Support ticket {t.ticket_id} has been raised.)"

        # 5. Update session context
        context.append({"role": "user", "content": query, "intent": intent})
        context.append({"role": "assistant", "content": response_text})
        # Keep context window bounded
        self._sessions[session_id] = context[-MAX_CONTEXT_TURNS * 2:]

        return {
            "session_id": session_id,
            "intent": intent,
            "confidence": round(confidence, 4),
            "response": response_text,
            "ticket": ticket,
            "crm_data": {
                "customer_name": crm_data.get("name") if crm_data else None,
                "tier": crm_data.get("tier") if crm_data else None,
            } if crm_data else None,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def get_session_history(self, session_id: str) -> list[dict]:
        """Return the full conversation history for a session."""
        return self._sessions.get(session_id, [])


# ============================================================================
# STEP 7 — FASTAPI REST ENDPOINT
# ============================================================================

try:
    from fastapi import FastAPI, HTTPException, Query, status
    from pydantic import BaseModel, Field

    class ChatRequest(BaseModel):
        query: str = Field(..., min_length=1, max_length=1000,
                           example="Where is my order?")
        session_id: str = Field(
            default_factory=lambda: str(uuid.uuid4()),
            example="sess-abc123",
        )
        customer_id: str | None = Field(
            None, example="C001",
            description="Optional CRM customer ID for personalised responses",
        )

    class ChatResponse(BaseModel):
        session_id: str
        intent: str
        confidence: float
        response: str
        ticket: dict | None
        crm_data: dict | None
        timestamp: str

    def create_chatbot_app(orchestrator: ChatbotOrchestrator) -> "FastAPI":
        app = FastAPI(
            title="Customer Support Chatbot API",
            description=(
                "NLP-powered chatbot with intent detection, context management, "
                "CRM integration, and automatic ticket creation."
            ),
            version="1.0.0",
        )

        @app.get("/health", tags=["Monitoring"])
        async def health() -> dict:
            return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

        @app.post(
            "/chat",
            response_model=ChatResponse,
            status_code=status.HTTP_200_OK,
            tags=["Chatbot"],
            summary="Send a message to the support chatbot",
        )
        async def chat(request: ChatRequest) -> ChatResponse:
            """
            Process a customer query and return an AI-generated response.

            - **query**: User's support question
            - **session_id**: Conversation session ID (auto-generated if omitted)
            - **customer_id**: Optional CRM customer ID for personalised response

            Automatically raises support tickets for complaints, refund queries,
            and human handoff requests.
            """
            try:
                result = orchestrator.chat(
                    query=request.query,
                    session_id=request.session_id,
                    customer_id=request.customer_id,
                )
                return ChatResponse(**result)
            except Exception as exc:
                logger.error("Chat error: %s", exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                ) from exc

        @app.get(
            "/tickets",
            tags=["Ticketing"],
            summary="List support tickets",
        )
        async def list_tickets(
            customer_id: str | None = Query(None, description="Filter by customer ID")
        ) -> dict:
            """Retrieve all open/closed support tickets, optionally filtered by customer."""
            tickets = orchestrator.ticketing.list_tickets(customer_id=customer_id)
            return {"count": len(tickets), "tickets": tickets}

        @app.get(
            "/session/{session_id}",
            tags=["Conversation"],
            summary="Retrieve conversation history",
        )
        async def session_history(session_id: str) -> dict:
            """Retrieve the full conversation history for a given session."""
            history = orchestrator.get_session_history(session_id)
            return {"session_id": session_id, "turns": len(history), "history": history}

        return app

except ImportError:
    create_chatbot_app = None  # type: ignore[assignment]
    logger.warning("FastAPI not installed. API server unavailable.")


# ============================================================================
# FACTORY — Build all components
# ============================================================================

def build_chatbot(data_path: str | Path = DATA_PATH) -> ChatbotOrchestrator:
    """
    Complete pipeline:
    Ingest → Train classifier → Wire up CRM/ticketing → Return orchestrator.
    """
    # 1. Data
    ingestion = ChatDataIngestion(data_path)
    df = ingestion.load()

    # 2. Train classifier
    classifier = IntentClassifier()
    if len(df) >= 4:
        X = df["Query"]
        y = df["Intent"]
        # Stratified split only if every class has ≥2 samples
        class_counts = y.value_counts()
        can_stratify = (class_counts >= 2).all()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2,
            stratify=y if can_stratify else None,
            random_state=42,
        )
        classifier.fit(X_train, y_train)
        if len(X_test) >= 2:
            classifier.evaluate(X_test, y_test)
    else:
        classifier.fit(df["Query"], df["Intent"])

    # 3. Build remaining components
    response_gen = ResponseGenerator(df)
    crm = MockCRMSystem()
    ticketing = TicketingSystem()

    return ChatbotOrchestrator(classifier, response_gen, crm, ticketing)


# ============================================================================
# MAIN — DEMO MODE
# ============================================================================

def main() -> None:
    orchestrator = build_chatbot(DATA_PATH)

    demo_conversations = [
        ("Where is my order?", "C001"),
        ("I need a refund", "C001"),
        ("This product stopped working", "C002"),
        ("Talk to a human", "C002"),
        ("What are your support hours?", None),
        ("gibberish xyz abc", None),              # Unknown intent test
    ]

    session_id = str(uuid.uuid4())
    print("\n" + "=" * 60)
    print("  CHATBOT DEMO — CONVERSATION TRANSCRIPT")
    print("=" * 60)

    for query, cid in demo_conversations:
        result = orchestrator.chat(query, session_id=session_id, customer_id=cid)
        print(f"\n  USER  : {query}")
        print(f"  INTENT: {result['intent']} (conf={result['confidence']:.3f})")
        print(f"  BOT   : {result['response']}")
        if result["ticket"]:
            print(f"  TICKET: {result['ticket']['ticket_id']} [{result['ticket']['priority']}]")

    print("\n" + "=" * 60)
    print("  OPEN TICKETS")
    print("=" * 60)
    for t in orchestrator.ticketing.list_tickets():
        print(f"  {t['ticket_id']}  {t['intent']:<20} {t['priority']:<8} {t['status']}")

    # Start API server
    if create_chatbot_app is not None:
        import uvicorn
        app = create_chatbot_app(orchestrator)
        print("\n  Starting FastAPI server on http://127.0.0.1:8002")
        print("  Docs: http://127.0.0.1:8002/docs\n")
        uvicorn.run(app, host="0.0.0.0", port=8002, log_level="info")


if __name__ == "__main__":
    main()
