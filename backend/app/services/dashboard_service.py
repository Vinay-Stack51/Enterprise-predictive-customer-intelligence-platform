"""
Dashboard aggregation service.

Computes manager-facing analytics on demand: daily complaint trends,
escalation rates, satisfaction averages, per-customer churn risk, and a
forward-looking complaint volume forecast. No caching layer is used
(the stack excludes Redis) — aggregations run directly against
PostgreSQL, which is appropriate at this platform's scale. For higher
scale, these would be precomputed into `DashboardSnapshot` rows on a
schedule instead of computed per-request.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.constants import CallStatus, PredictionType
from app.core.logging import get_logger
from app.ml.churn_prediction.infer import churn_prediction_model
from app.ml.complaint_volume_forecasting.infer import complaint_volume_forecasting_model
from app.models.call import Call
from app.models.complaint import Complaint
from app.models.customer import Customer
from app.models.prediction import Prediction

logger = get_logger(__name__)


class DashboardService:
    def __init__(self, db: Session) -> None:
        self.db = db

    def complaint_trend(self, days: int = 30) -> list[dict[str, Any]]:
        """Daily complaint counts for the last `days` days, oldest first."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        stmt = (
            select(Complaint.created_at)
            .join(Call, Complaint.call_id == Call.id)
            .where(Complaint.created_at >= cutoff)
        )
        rows = self.db.execute(stmt).scalars().all()

        counts_by_day: dict[date, int] = defaultdict(int)
        for created_at in rows:
            counts_by_day[created_at.date()] += 1

        return self._fill_date_range(counts_by_day, days, value_key="complaint_count")

    def escalation_summary(self, days: int = 30) -> list[dict[str, Any]]:
        """Daily count of calls flagged for escalation for the last `days` days."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        stmt = select(Prediction.created_at, Prediction.payload).where(
            Prediction.prediction_type == PredictionType.ESCALATION,
            Prediction.created_at >= cutoff,
        )
        rows = self.db.execute(stmt).all()

        counts_by_day: dict[date, int] = defaultdict(int)
        for created_at, payload in rows:
            if payload.get("label") == "escalation_likely":
                counts_by_day[created_at.date()] += 1

        return self._fill_date_range(counts_by_day, days, value_key="escalation_count")

    def satisfaction_summary(self, days: int = 30) -> list[dict[str, Any]]:
        """Daily average predicted CSAT score for the last `days` days."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        stmt = select(Prediction.created_at, Prediction.payload).where(
            Prediction.prediction_type == PredictionType.SATISFACTION,
            Prediction.created_at >= cutoff,
        )
        rows = self.db.execute(stmt).all()

        scores_by_day: dict[date, list[float]] = defaultdict(list)
        for created_at, payload in rows:
            scores_by_day[created_at.date()].append(payload["predicted_score"])

        today = datetime.utcnow().date()
        result = []
        for offset in range(days - 1, -1, -1):
            day = today - timedelta(days=offset)
            scores = scores_by_day.get(day, [])
            avg_score = round(sum(scores) / len(scores), 2) if scores else None
            result.append({"date": day.isoformat(), "avg_satisfaction_score": avg_score})
        return result

    def churn_summary(self, limit: int = 100) -> list[dict[str, Any]]:
        """
        Per-customer churn risk, computed live via the churn prediction
        model using features derived from call/complaint/escalation
        history. `contract_type` and `payment_delay_count` are not
        currently tracked in the schema; defaulted to "monthly" and 0
        respectively as a documented simplification.
        """
        customers = self.db.execute(select(Customer).limit(limit)).scalars().all()
        results = []

        for customer in customers:
            calls = self.db.execute(select(Call).where(Call.customer_id == customer.id)).scalars().all()
            call_ids = [c.id for c in calls]

            complaint_count = 0
            if call_ids:
                complaint_count = len(
                    self.db.execute(select(Complaint).where(Complaint.call_id.in_(call_ids))).scalars().all()
                )
            escalation_count = sum(1 for c in calls if c.status == CallStatus.ESCALATED)

            satisfaction_scores = []
            if call_ids:
                satisfaction_preds = self.db.execute(
                    select(Prediction.payload).where(
                        Prediction.call_id.in_(call_ids),
                        Prediction.prediction_type == PredictionType.SATISFACTION,
                    )
                ).scalars().all()
                satisfaction_scores = [p["predicted_score"] for p in satisfaction_preds]

            avg_satisfaction = sum(satisfaction_scores) / len(satisfaction_scores) if satisfaction_scores else 3.5
            last_call_date = max(
                (
                    c.created_at.replace(tzinfo=timezone.utc)
                    if c.created_at.tzinfo is None
                    else c.created_at.astimezone(timezone.utc)
                    for c in calls
                    if c.created_at is not None
                ),
                default=None,
            )
            days_since_last_interaction = (
                max(0, (datetime.now(timezone.utc) - last_call_date).days)
                if last_call_date
                else 90
            )

            churn_result = churn_prediction_model.predict(
                {
                    "tenure_months": customer.tenure_months,
                    "account_tier": customer.account_tier,
                    "lifetime_value": customer.lifetime_value,
                    "complaint_count_last_90_days": complaint_count,
                    "avg_satisfaction_score": avg_satisfaction,
                    "escalation_count_last_90_days": escalation_count,
                    "support_call_frequency": len(calls),
                    "days_since_last_interaction": days_since_last_interaction,
                    "contract_type": "monthly",  # not tracked in schema; documented default
                    "payment_delay_count": 0,  # not tracked in schema; documented default
                }
            )

            results.append(
                {
                    "customer_id": str(customer.id),
                    "customer_name": customer.full_name,
                    "account_tier": customer.account_tier,
                    "churn_probability": churn_result["probability"],
                    "label": churn_result["label"],
                }
            )

        results.sort(key=lambda r: r["churn_probability"], reverse=True)
        return results

    def complaint_forecast(self, forecast_days: int = 7) -> list[dict[str, Any]]:
        """
        Forward-looking complaint volume forecast using the LSTM model,
        seeded with recent real complaint-count history.
        """
        lookback = complaint_volume_forecasting_model.metadata.get("lookback_window", 14) if complaint_volume_forecasting_model._is_loaded else 14
        history = self.complaint_trend(days=max(lookback, 14))
        formatted_history = [
            {"date": row["date"], "complaint_count": row["complaint_count"]} for row in history
        ]
        result = complaint_volume_forecasting_model.predict(formatted_history, forecast_days=forecast_days)
        return result["forecast"]

    def agent_performance_summary(self, agent_id) -> dict[str, Any]:
        """
        Summarizes a single agent's recent performance: total calls
        handled, escalation rate, and average predicted satisfaction
        across their calls.
        """
        calls = self.db.execute(select(Call).where(Call.agent_id == agent_id)).scalars().all()
        call_ids = [c.id for c in calls]
        total_calls = len(calls)
        escalated_calls = sum(1 for c in calls if c.status == CallStatus.ESCALATED)

        avg_satisfaction = None
        if call_ids:
            satisfaction_preds = self.db.execute(
                select(Prediction.payload).where(
                    Prediction.call_id.in_(call_ids),
                    Prediction.prediction_type == PredictionType.SATISFACTION,
                )
            ).scalars().all()
            scores = [p["predicted_score"] for p in satisfaction_preds]
            if scores:
                avg_satisfaction = round(sum(scores) / len(scores), 2)

        escalation_rate = round(escalated_calls / total_calls, 3) if total_calls > 0 else 0.0

        return {
            "agent_id": str(agent_id),
            "total_calls": total_calls,
            "escalated_calls": escalated_calls,
            "escalation_rate": escalation_rate,
            "avg_satisfaction_score": avg_satisfaction,
        }

    @staticmethod
    def _fill_date_range(counts_by_day: dict[date, int], days: int, value_key: str) -> list[dict[str, Any]]:
        today = datetime.utcnow().date()
        result = []
        for offset in range(days - 1, -1, -1):
            day = today - timedelta(days=offset)
            result.append({"date": day.isoformat(), value_key: counts_by_day.get(day, 0)})
        return result
