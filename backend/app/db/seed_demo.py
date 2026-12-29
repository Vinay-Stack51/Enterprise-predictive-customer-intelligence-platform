"""
Synthetic Demonstration Dataset Loader.

Populates realistic synthetic enterprise customer data and conversations
across varied sentiments, intents, complaints, engagement levels, and
churn-risk profiles so the full platform can be demonstrated immediately.

ALL synthetic customers use the `@demo-cx.example` email domain and ALL
generated predictions carry `is_sample_data: true` so demonstration data
is always clearly distinguishable from real customer records.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.core.constants import CallChannel, CallStatus, UserRole
from app.core.logging import get_logger
from app.core.security import hash_password
from app.models.agent import Agent
from app.models.call import Call
from app.models.customer import Customer
from app.models.transcript import Transcript
from app.models.user import User
from app.services.analytics_service import SAMPLE_EMAIL_SUFFIX
from app.services.pipeline_service import PipelineService

logger = get_logger(__name__)

_DEMO_CUSTOMERS = [
    ("Elena Rostova", "enterprise", 38, 42500.0, "North America"),
    ("Marcus Vance", "enterprise", 29, 36800.0, "Europe"),
    ("Priya Nair", "premium", 24, 18900.0, "Asia Pacific"),
    ("David Chen", "enterprise", 44, 51200.0, "North America"),
    ("Sofia Lindqvist", "premium", 19, 14200.0, "Europe"),
    ("James O'Connor", "standard", 8, 4200.0, "Europe"),
    ("Amina Al-Mansoor", "premium", 14, 12800.0, "Middle East"),
    ("Lucas Ferreira", "standard", 5, 2100.0, "Latin America"),
    ("Hannah Abbott", "enterprise", 52, 64000.0, "North America"),
    ("Kenji Takahashi", "premium", 31, 21500.0, "Asia Pacific"),
    ("Rachel Greenwald", "standard", 4, 1850.0, "North America"),
    ("Omar Farooq", "basic", 3, 950.0, "Middle East"),
    ("Chloe Dubois", "premium", 27, 19400.0, "Europe"),
    ("Victor Alvarez", "standard", 11, 5600.0, "Latin America"),
    ("Meera Krishnan", "enterprise", 34, 38900.0, "Asia Pacific"),
    ("Daniel Brooks", "basic", 2, 720.0, "North America"),
    ("Ingrid Solberg", "premium", 22, 16500.0, "Europe"),
    ("Samuel Boateng", "standard", 9, 4800.0, "Africa"),
    ("Isabella Rossi", "enterprise", 41, 47600.0, "Europe"),
    ("Noah Goldstein", "basic", 6, 1300.0, "North America"),
]

_CONVERSATION_TEMPLATES = {
    "negative_complaint": [
        "I am furious about my invoice this month. I was charged twice for the enterprise subscription and nobody responded to my email. I need this billing dispute resolved immediately or I will cancel my account.",
        "The mobile app keeps crashing every time I try to export reports. I have called three times already and the previous agent couldn't help. This outage is blocking our entire team.",
        "My shipment never arrived even though the tracking system marked it as delivered four days ago. This is unacceptable and nobody informed me about the delay.",
        "Your technician was rude and unprofessional when I called about the router defect. It stopped working two days after delivery and I expect a replacement plus a refund.",
        "The contract terms changed without my consent and you added unexpected cancellation fees. I feel misled and I am seriously considering switching to a competitor.",
        "Our payment gateway has been down since yesterday morning and customers cannot complete checkout. This service quality issue is costing us revenue every hour.",
    ],
    "negative_churn": [
        "Please cancel my subscription immediately. I have been paying for the premium plan for months and the platform keeps disconnecting during critical calls. I am leaving for another provider.",
        "I want a full refund for this billing cycle. Your product failed repeatedly and support took over five days to reply. Close my account and send confirmation.",
        "I'm really disappointed with the service quality lately. After three unresolved billing disputes I don't think it makes sense to renew our contract.",
    ],
    "neutral": [
        "Hi, I'd like some information regarding our current plan limits and how the billing portal calculates overage charges for additional seats.",
        "Could you walk me through how to reset access for two new team members who are locked out after changing their passwords?",
        "I'm checking the status of my recent order and wanted to confirm the expected delivery window for the upgraded hardware.",
        "We would love to see better CRM integration options and dark mode in the analytics dashboard on your upcoming roadmap.",
        "Can you explain the steps to configure SSO authentication on our enterprise tenant? Just a general technical inquiry today.",
    ],
    "positive": [
        "Thank you so much for the quick support! Sarah resolved our payment gateway issue faster than expected and everything works perfectly now.",
        "Fantastic service today. The onboarding specialist walked our whole team through the analytics dashboard and we are thrilled with the insights.",
        "I appreciate how smooth the upgrade was. The platform is working reliably and our team loves the new reporting features.",
        "That was quick and helpful. My billing question was answered immediately and the updated invoice looks accurate. Great job!",
    ],
}

# Assigned behavioral archetypes so segmentation & churn risk show clear realistic spread
_ARCHETYPES = {
    0: ("positive", 4),
    1: ("neutral", 3),
    2: ("positive", 4),
    3: ("positive", 5),
    4: ("neutral", 3),
    5: ("negative_complaint", 4),
    6: ("positive", 3),
    7: ("negative_churn", 4),
    8: ("positive", 4),
    9: ("neutral", 2),
    10: ("negative_churn", 3),
    11: ("negative_complaint", 3),
    12: ("neutral", 3),
    13: ("negative_complaint", 2),
    14: ("positive", 4),
    15: ("negative_churn", 2),
    16: ("neutral", 2),
    17: ("negative_complaint", 3),
    18: ("positive", 3),
    19: ("neutral", 1),
}


def load_demo_dataset(db: Session) -> dict[str, Any]:
    """
    Idempotently create synthetic demo customers, agents, calls, transcripts,
    and run real NLP/ML pipeline analysis on each conversation.
    """
    rng = random.Random(42)

    existing_demo = (
        db.query(Customer).filter(Customer.email.like(f"%{SAMPLE_EMAIL_SUFFIX}")).count()
    )
    if existing_demo > 0:
        return {
            "status": "already_loaded",
            "message": f"Sample dataset already loaded ({existing_demo} sample customers present). Clear it first to reload.",
            "customers_created": 0,
            "conversations_created": 0,
            "is_sample_data": True,
        }

    # Ensure demo agents exist
    demo_agents: list[Agent] = []
    agent_specs = [
        ("sarah.demo@demo-cx.example", "Sarah Mitchell", "DEMO-AG-01", "senior"),
        ("alex.demo@demo-cx.example", "Alex Rivera", "DEMO-AG-02", "mid"),
    ]
    for email, name, code, seniority in agent_specs:
        user = db.query(User).filter(User.email == email).first()
        if user is None:
            user = User(
                email=email,
                hashed_password=hash_password("DemoAgent123!"),
                full_name=name,
                role=UserRole.AGENT,
                is_active=True,
            )
            db.add(user)
            db.flush()
        agent = db.query(Agent).filter(Agent.user_id == user.id).first()
        if agent is None:
            agent = Agent(
                user_id=user.id,
                employee_code=code,
                department="Customer Support",
                seniority_level=seniority,
                max_concurrent_calls=3,
            )
            db.add(agent)
            db.flush()
        demo_agents.append(agent)
    db.commit()

    pipeline = PipelineService(db)
    now = datetime.now(timezone.utc)
    customers_created = 0
    conversations_created = 0
    channels = [CallChannel.PHONE, CallChannel.VOIP, CallChannel.UPLOADED_AUDIO]

    for idx, (full_name, tier, tenure, ltv, region) in enumerate(_DEMO_CUSTOMERS):
        slug = full_name.lower().replace(" ", ".").replace("'", "")
        email = f"{slug}{SAMPLE_EMAIL_SUFFIX}"
        customer = Customer(
            full_name=full_name,
            email=email,
            phone_number=f"+1-555-01{idx:02d}",
            account_tier=tier,
            tenure_months=tenure,
            lifetime_value=ltv,
            region=region,
        )
        db.add(customer)
        db.flush()
        customers_created += 1

        archetype, n_calls = _ARCHETYPES.get(idx, ("neutral", 2))
        # Generate chronological calls spanning last 55 days
        offsets = sorted([rng.randint(1, 55) for _ in range(n_calls)], reverse=True)

        for call_idx, days_ago in enumerate(offsets):
            # Add slight natural mixing so trends look realistic
            if archetype == "negative_churn" and call_idx == 0:
                bucket = "neutral"
            elif archetype == "positive" and call_idx == 0 and n_calls >= 4:
                bucket = "neutral"
            else:
                bucket = archetype

            text = rng.choice(_CONVERSATION_TEMPLATES[bucket])
            ts = now - timedelta(days=days_ago, hours=rng.randint(1, 18), minutes=rng.randint(0, 59))
            agent = rng.choice(demo_agents)
            call = Call(
                customer_id=customer.id,
                agent_id=agent.id,
                channel=rng.choice(channels),
                status=CallStatus.IN_PROGRESS,
                duration_seconds=rng.randint(140, 620),
                created_at=ts,
                updated_at=ts,
            )
            db.add(call)
            db.flush()

            transcript = Transcript(
                call_id=call.id,
                raw_text=text,
                language="english",
                stt_confidence=round(rng.uniform(0.89, 0.98), 2),
                stt_model_version="synthetic_demo_transcript",
                created_at=ts,
                updated_at=ts,
            )
            db.add(transcript)
            db.commit()

            pipeline.run_pipeline(call.id, is_sample_data=True, override_timestamp=ts)
            conversations_created += 1

    logger.info(
        "Loaded synthetic demo dataset",
        extra={"customers": customers_created, "conversations": conversations_created},
    )
    return {
        "status": "loaded",
        "message": (
            f"Loaded {customers_created} synthetic sample customers and analyzed "
            f"{conversations_created} sample conversations through the real NLP/ML pipeline."
        ),
        "customers_created": customers_created,
        "conversations_created": conversations_created,
        "is_sample_data": True,
    }


def clear_demo_dataset(db: Session) -> dict[str, Any]:
    """Remove only synthetic `@demo-cx.example` customers (cascades their calls/predictions)."""
    demo_customers = (
        db.query(Customer).filter(Customer.email.like(f"%{SAMPLE_EMAIL_SUFFIX}")).all()
    )
    count = len(demo_customers)
    for c in demo_customers:
        db.delete(c)
    db.commit()
    return {
        "status": "cleared",
        "customers_deleted": count,
        "message": f"Removed {count} synthetic sample customer(s) and their associated records.",
    }
