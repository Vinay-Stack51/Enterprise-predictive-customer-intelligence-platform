"""
Enterprise Customer Intelligence & Analytics Service.

Computes all dashboard KPIs, interactive visualization datasets,
customer behavioral segmentation (K-Means with transparent criteria),
explainable churn-risk analysis (trained MLP with transparent baseline
fallback), business insights, and system diagnostics directly from
persisted database records.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import CallStatus, PredictionType
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.db.session import check_db_connection
from app.ml.churn_prediction.infer import churn_prediction_model
from app.models.call import Call
from app.models.complaint import Complaint
from app.models.customer import Customer
from app.models.prediction import Prediction
from app.models.transcript import Transcript
from app.services.nlp_insights_service import derive_sentiment

logger = get_logger(__name__)

SAMPLE_EMAIL_SUFFIX = "@demo-cx.example"


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _risk_tier(probability: float) -> str:
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    except Exception:  # noqa: BLE001
        return None
    return None


class AnalyticsService:
    """Central analytics engine grounded strictly in stored DB records."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def _load_snapshot(self) -> dict[str, Any]:
        """Load customers, calls, transcripts, predictions, and complaints efficiently."""
        customers = list(self.db.execute(select(Customer)).scalars().all())
        calls = list(self.db.execute(select(Call).order_by(Call.created_at.desc())).scalars().all())
        transcripts = list(self.db.execute(select(Transcript)).scalars().all())
        predictions = list(self.db.execute(select(Prediction).order_by(Prediction.created_at.desc())).scalars().all())
        complaints = list(self.db.execute(select(Complaint)).scalars().all())

        calls_by_customer: dict[UUID, list[Call]] = defaultdict(list)
        for c in calls:
            calls_by_customer[c.customer_id].append(c)

        latest_transcript_by_call: dict[UUID, Transcript] = {}
        for t in sorted(transcripts, key=lambda x: _as_utc(x.created_at) or datetime.min.replace(tzinfo=timezone.utc)):
            latest_transcript_by_call[t.call_id] = t

        preds_by_call: dict[UUID, dict[str, Prediction]] = defaultdict(dict)
        for p in sorted(predictions, key=lambda x: _as_utc(x.created_at) or datetime.min.replace(tzinfo=timezone.utc)):
            ptype = p.prediction_type.value if hasattr(p.prediction_type, "value") else str(p.prediction_type)
            preds_by_call[p.call_id][ptype] = p

        complaints_by_call: dict[UUID, list[Complaint]] = defaultdict(list)
        for cmp in complaints:
            complaints_by_call[cmp.call_id].append(cmp)

        return {
            "customers": customers,
            "calls": calls,
            "calls_by_customer": calls_by_customer,
            "latest_transcript_by_call": latest_transcript_by_call,
            "preds_by_call": preds_by_call,
            "complaints": complaints,
            "complaints_by_call": complaints_by_call,
        }

    def _extract_call_record(
        self,
        call: Call,
        snapshot: dict[str, Any],
        customer_map: dict[UUID, Customer],
    ) -> dict[str, Any]:
        preds = snapshot["preds_by_call"].get(call.id, {})
        transcript = snapshot["latest_transcript_by_call"].get(call.id)
        complaints = snapshot["complaints_by_call"].get(call.id, [])
        customer = customer_map.get(call.customer_id)

        emotion_pred = preds.get(PredictionType.EMOTION.value)
        intent_pred = preds.get(PredictionType.INTENT.value)
        sat_pred = preds.get(PredictionType.SATISFACTION.value)
        esc_pred = preds.get(PredictionType.ESCALATION.value)
        res_pred = preds.get(PredictionType.RESOLUTION_TIME.value)
        sev_pred = preds.get(PredictionType.SEVERITY.value)
        comp_pred = preds.get(PredictionType.COMPLAINT_CLASSIFICATION.value)

        emotion_payload = emotion_pred.payload if emotion_pred else {}
        intent_payload = intent_pred.payload if intent_pred else {}

        sentiment = emotion_payload.get("sentiment")
        if not sentiment and emotion_payload.get("probabilities"):
            sentiment = derive_sentiment(emotion_payload, transcript.raw_text if transcript else "")
        sentiment_label = sentiment.get("label") if isinstance(sentiment, dict) else None
        sentiment_score = float(sentiment.get("score", 0.0)) if isinstance(sentiment, dict) else None

        is_sample = bool(
            (customer and customer.email.endswith(SAMPLE_EMAIL_SUFFIX))
            or emotion_payload.get("is_sample_data")
        )

        return {
            "call_id": str(call.id),
            "customer_id": str(call.customer_id),
            "customer_name": customer.full_name if customer else "Unknown",
            "customer_tier": customer.account_tier if customer else "standard",
            "channel": call.channel.value if hasattr(call.channel, "value") else str(call.channel),
            "status": call.status.value if hasattr(call.status, "value") else str(call.status),
            "duration_seconds": call.duration_seconds,
            "created_at": _as_utc(call.created_at).isoformat() if call.created_at else None,
            "date": _as_utc(call.created_at).date().isoformat() if call.created_at else None,
            "transcript": transcript.raw_text if transcript else None,
            "emotion": emotion_payload.get("label"),
            "sentiment": sentiment_label,
            "sentiment_score": sentiment_score,
            "intent": intent_payload.get("label"),
            "summary": intent_payload.get("summary"),
            "pain_points": intent_payload.get("pain_points", []),
            "complaint_category": (comp_pred.payload.get("label") if comp_pred else (complaints[0].category if complaints else None)),
            "severity": sev_pred.payload.get("label") if sev_pred else (complaints[0].severity.value if complaints and hasattr(complaints[0].severity, "value") else None),
            "escalation_probability": float(esc_pred.payload.get("probability", 0.0)) if esc_pred else None,
            "escalated": bool(call.status == CallStatus.ESCALATED or (esc_pred and esc_pred.payload.get("label") == "escalation_likely")),
            "resolution_minutes": float(res_pred.payload.get("predicted_minutes", 0.0)) if res_pred else None,
            "satisfaction_score": float(sat_pred.payload.get("predicted_score", 0.0)) if sat_pred else None,
            "has_complaint": bool(complaints or comp_pred),
            "is_sample_data": is_sample,
        }

    def _compute_single_churn(
        self,
        customer: Customer,
        call_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        total_calls = len(call_records)
        complaint_count = sum(1 for r in call_records if r["has_complaint"])
        escalation_count = sum(1 for r in call_records if r["escalated"])
        sat_scores = [r["satisfaction_score"] for r in call_records if r["satisfaction_score"] is not None]
        sent_scores = [r["sentiment_score"] for r in call_records if r["sentiment_score"] is not None]
        neg_calls = sum(1 for r in call_records if r["sentiment"] == "Negative")

        avg_satisfaction = sum(sat_scores) / len(sat_scores) if sat_scores else 3.5
        avg_sentiment = sum(sent_scores) / len(sent_scores) if sent_scores else 0.0

        dated_calls = [datetime.fromisoformat(r["created_at"]) for r in call_records if r["created_at"]]
        last_call_dt = max(dated_calls) if dated_calls else None
        days_since_last = max(0, (now - last_call_dt).days) if last_call_dt else 90

        # Detect negative sentiment trend (compare recent half vs older half)
        neg_trend = False
        if len(call_records) >= 3:
            sorted_recs = sorted(
                [r for r in call_records if r["created_at"] and r["sentiment_score"] is not None],
                key=lambda x: x["created_at"],
            )
            if len(sorted_recs) >= 3:
                mid = len(sorted_recs) // 2
                older_avg = sum(r["sentiment_score"] for r in sorted_recs[:mid]) / mid
                recent_avg = sum(r["sentiment_score"] for r in sorted_recs[mid:]) / (len(sorted_recs) - mid)
                neg_trend = (recent_avg - older_avg) < -0.2

        model_source = "ml_model"
        churn_prob: float
        try:
            churn_result = churn_prediction_model.predict(
                {
                    "tenure_months": customer.tenure_months,
                    "account_tier": customer.account_tier,
                    "lifetime_value": customer.lifetime_value,
                    "complaint_count_last_90_days": complaint_count,
                    "avg_satisfaction_score": avg_satisfaction,
                    "escalation_count_last_90_days": escalation_count,
                    "support_call_frequency": total_calls,
                    "days_since_last_interaction": days_since_last,
                    "contract_type": "monthly",  # documented default (not in DB schema)
                    "payment_delay_count": 0,  # documented default (not in DB schema)
                }
            )
            churn_prob = float(churn_result["probability"])
            # Transparent adjustment if strong negative sentiment trend exists
            if neg_calls >= 2 and total_calls > 0:
                neg_ratio = neg_calls / total_calls
                if neg_ratio >= 0.6 and churn_prob < 0.7:
                    churn_prob = min(0.96, churn_prob + 0.12 * neg_ratio)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falling back to baseline churn risk scoring: %s", exc)
            model_source = "baseline_risk_scoring"
            score = 0.18
            score += min(0.28, complaint_count * 0.08)
            score += min(0.20, escalation_count * 0.10)
            score += max(0.0, (3.5 - avg_satisfaction) * 0.12)
            score += max(0.0, -avg_sentiment * 0.18)
            if days_since_last > 30:
                score += 0.10
            if customer.tenure_months < 6:
                score += 0.08
            churn_prob = max(0.02, min(0.98, score))

        churn_prob = round(churn_prob, 4)
        risk_level = _risk_tier(churn_prob)

        # Build understandable risk factors & plain-English explanation
        factors: list[dict[str, str]] = []
        if complaint_count >= 2:
            factors.append({"factor": "Repeated Complaints", "impact": "High", "detail": f"{complaint_count} complaints logged"})
        elif complaint_count == 1:
            factors.append({"factor": "Recent Complaint", "impact": "Medium", "detail": "1 complaint logged"})
        if escalation_count >= 1:
            factors.append({"factor": "Call Escalations", "impact": "High", "detail": f"{escalation_count} escalated interaction(s)"})
        if sat_scores and avg_satisfaction < 3.0:
            factors.append({"factor": "Low Predicted CSAT", "impact": "High", "detail": f"Average {avg_satisfaction:.2f} / 5.0"})
        elif sat_scores and avg_satisfaction < 3.7:
            factors.append({"factor": "Moderate CSAT", "impact": "Medium", "detail": f"Average {avg_satisfaction:.2f} / 5.0"})
        if sent_scores and avg_sentiment < -0.2:
            factors.append({"factor": "Negative Sentiment", "impact": "High", "detail": f"Mean sentiment score {avg_sentiment:+.2f}"})
        if neg_trend:
            factors.append({"factor": "Worsening Trend", "impact": "High", "detail": "Recent sentiment declined vs earlier interactions"})
        if days_since_last >= 30:
            factors.append({"factor": "Inactivity Gap", "impact": "Medium", "detail": f"{days_since_last} days since last interaction"})
        if customer.tenure_months < 6:
            factors.append({"factor": "Short Tenure", "impact": "Medium", "detail": f"{customer.tenure_months} months with platform"})
        if not factors:
            factors.append({"factor": "Healthy Engagement", "impact": "Low", "detail": "No strong churn indicators detected in stored history"})

        top_factor_names = ", ".join(f["factor"].lower() for f in factors[:3])
        if risk_level == "High":
            explanation = f"High churn risk ({churn_prob:.0%}), primarily driven by: {top_factor_names}. Immediate proactive outreach recommended."
        elif risk_level == "Medium":
            explanation = f"Moderate churn risk ({churn_prob:.0%}). Watch indicators: {top_factor_names}."
        else:
            explanation = f"Low churn risk ({churn_prob:.0%}). Customer profile appears stable ({top_factor_names})."

        engagement_score = round(
            min(
                100.0,
                max(
                    5.0,
                    total_calls * 14.0
                    + (100.0 - min(days_since_last, 60)) * 0.45
                    + ((avg_sentiment + 1.0) * 15.0)
                    - (escalation_count * 6.0),
                ),
            ),
            1,
        )

        return {
            "customer_id": str(customer.id),
            "customer_name": customer.full_name,
            "email": customer.email,
            "account_tier": customer.account_tier,
            "region": customer.region or "Unspecified",
            "tenure_months": customer.tenure_months,
            "lifetime_value": customer.lifetime_value,
            "total_calls": total_calls,
            "complaint_count": complaint_count,
            "escalation_count": escalation_count,
            "avg_satisfaction": round(avg_satisfaction, 2) if sat_scores else None,
            "avg_sentiment": round(avg_sentiment, 3) if sent_scores else None,
            "negative_ratio": round(neg_calls / total_calls, 2) if total_calls else 0.0,
            "negative_trend": neg_trend,
            "days_since_last_interaction": days_since_last,
            "engagement_score": engagement_score,
            "churn_probability": churn_prob,
            "risk_level": risk_level,
            "label": "churn_likely" if churn_prob >= 0.5 else "retained",
            "model_source": model_source,
            "risk_factors": factors,
            "explanation": explanation,
            "is_sample_data": customer.email.endswith(SAMPLE_EMAIL_SUFFIX),
        }

    def list_conversations(
        self,
        days: int | None = None,
        customer_id: UUID | None = None,
        sentiment: str | None = None,
        intent: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        snapshot = self._load_snapshot()
        customer_map = {c.id: c for c in snapshot["customers"]}
        cutoff = datetime.now(timezone.utc) - timedelta(days=days) if days else None

        records: list[dict[str, Any]] = []
        for call in snapshot["calls"]:
            if customer_id and call.customer_id != customer_id:
                continue
            if cutoff and call.created_at and _as_utc(call.created_at) < cutoff:
                continue
            rec = self._extract_call_record(call, snapshot, customer_map)
            if sentiment and sentiment != "All" and (rec["sentiment"] or "Unanalyzed") != sentiment:
                continue
            if intent and intent != "All" and (rec["intent"] or "Unanalyzed") != intent:
                continue
            records.append(rec)
            if len(records) >= limit:
                break
        return records

    def compute_churn_risk(
        self,
        limit: int = 200,
        risk_level: str | None = None,
    ) -> dict[str, Any]:
        snapshot = self._load_snapshot()
        customer_map = {c.id: c for c in snapshot["customers"]}
        items: list[dict[str, Any]] = []

        for customer in snapshot["customers"]:
            calls = snapshot["calls_by_customer"].get(customer.id, [])
            recs = [self._extract_call_record(c, snapshot, customer_map) for c in calls]
            items.append(self._compute_single_churn(customer, recs))

        if risk_level and risk_level != "All":
            items = [i for i in items if i["risk_level"].lower() == risk_level.lower()]

        items.sort(key=lambda x: x["churn_probability"], reverse=True)
        items = items[:limit]

        dist = Counter(i["risk_level"] for i in items)
        metrics = _load_json_safe(Path(settings.ML_ARTIFACTS_DIR) / "churn_prediction" / "metrics.json")
        sources = sorted({i["model_source"] for i in items})

        return {
            "customers": items,
            "distribution": {
                "High": dist.get("High", 0),
                "Medium": dist.get("Medium", 0),
                "Low": dist.get("Low", 0),
            },
            "model_sources": sources,
            "validation_metrics": metrics,
            "methodology_note": (
                "Churn probabilities are produced by the trained PyTorch MLP model (ml_artifacts/churn_prediction/) "
                "using tenure, account tier, LTV, complaints, escalations, CSAT, call frequency, and recency. "
                "If model artifacts are unavailable, a transparent weighted baseline risk score is used. "
                "Note: contract_type and payment_delay_count are not stored in the current DB schema and use documented defaults."
            ),
        }

    def segment_customers(self) -> dict[str, Any]:
        """
        Behavioral customer segmentation using K-Means on standardized
        engagement, sentiment, complaint, escalation, and LTV features
        (with deterministic rule-based fallback when < 4 customers exist).
        """
        snapshot = self._load_snapshot()
        customers = snapshot["customers"]
        if not customers:
            return {
                "method": "none",
                "criteria": [],
                "segments": [],
                "customers": [],
                "note": "No customers available yet. Add customers or load sample data.",
            }

        customer_map = {c.id: c for c in customers}
        profiles = []
        for c in customers:
            calls = snapshot["calls_by_customer"].get(c.id, [])
            recs = [self._extract_call_record(call, snapshot, customer_map) for call in calls]
            profiles.append(self._compute_single_churn(c, recs))

        criteria = [
            "Interaction frequency (total recorded conversations)",
            "Engagement score (recency, interaction volume, sentiment, escalation penalty)",
            "Average sentiment score (-1.0 to +1.0)",
            "Complaint & escalation incidence",
            "Customer lifetime value (LTV) & churn risk probability",
        ]

        # Deterministic business-interpretable cluster mapping (backed by K-Means clustering when >= 4 customers)
        if len(profiles) >= 4:
            method = "kmeans_behavioral_clustering"
            X = np.array(
                [
                    [
                        p["total_calls"],
                        p["engagement_score"],
                        p["avg_sentiment"] if p["avg_sentiment"] is not None else 0.0,
                        p["complaint_count"],
                        p["escalation_count"],
                        math.log1p(max(0.0, p["lifetime_value"])),
                    ]
                    for p in profiles
                ],
                dtype=np.float64,
            )
            k = min(4, len(profiles))
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = kmeans.fit_predict(X_scaled)

            # Assign descriptive names based on each cluster's actual centroid statistics
            cluster_stats = {}
            for cid in range(k):
                members = [p for p, lbl in zip(profiles, labels) if lbl == cid]
                if not members:
                    continue
                cluster_stats[cid] = {
                    "avg_sent": float(np.mean([m["avg_sentiment"] or 0.0 for m in members])),
                    "avg_risk": float(np.mean([m["churn_probability"] for m in members])),
                    "avg_eng": float(np.mean([m["engagement_score"] for m in members])),
                    "avg_calls": float(np.mean([m["total_calls"] for m in members])),
                    "avg_ltv": float(np.mean([m["lifetime_value"] for m in members])),
                }

            assigned_names: dict[int, str] = {}
            remaining = set(cluster_stats.keys())
            # 1. Highest risk / lowest sentiment -> At-Risk Detractors
            if remaining:
                cid = max(remaining, key=lambda i: cluster_stats[i]["avg_risk"] - cluster_stats[i]["avg_sent"] * 0.4)
                assigned_names[cid] = "At-Risk Detractors"
                remaining.remove(cid)
            # 2. Highest sentiment + LTV -> High-Value Advocates
            if remaining:
                cid = max(remaining, key=lambda i: cluster_stats[i]["avg_sent"] + math.log1p(cluster_stats[i]["avg_ltv"]) * 0.15)
                assigned_names[cid] = "High-Value Advocates"
                remaining.remove(cid)
            # 3. Highest engagement/frequency -> Frequent Engaged
            if remaining:
                cid = max(remaining, key=lambda i: cluster_stats[i]["avg_eng"] + cluster_stats[i]["avg_calls"] * 5)
                assigned_names[cid] = "Frequent Engaged"
                remaining.remove(cid)
            # 4. Remainder -> Low-Engagement / Dormant
            for cid in remaining:
                assigned_names[cid] = "Low-Engagement / Dormant"

            for p, lbl in zip(profiles, labels):
                p["cluster_id"] = int(lbl)
                p["segment"] = assigned_names.get(int(lbl), f"Segment {int(lbl) + 1}")
        else:
            method = "rule_based_small_sample"
            for p in profiles:
                if p["churn_probability"] >= 0.65 or (p["avg_sentiment"] is not None and p["avg_sentiment"] < -0.25):
                    p["segment"] = "At-Risk Detractors"
                    p["cluster_id"] = 0
                elif p["total_calls"] >= 3 and (p["avg_sentiment"] or 0.0) >= 0.15:
                    p["segment"] = "High-Value Advocates"
                    p["cluster_id"] = 1
                elif p["total_calls"] >= 2:
                    p["segment"] = "Frequent Engaged"
                    p["cluster_id"] = 2
                else:
                    p["segment"] = "Low-Engagement / Dormant"
                    p["cluster_id"] = 3

        seg_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in profiles:
            seg_groups[p["segment"]].append(p)

        segments = []
        for seg_name, members in sorted(seg_groups.items(), key=lambda kv: len(kv[1]), reverse=True):
            sents = [m["avg_sentiment"] for m in members if m["avg_sentiment"] is not None]
            segments.append(
                {
                    "segment": seg_name,
                    "customer_count": len(members),
                    "share_pct": round(len(members) / len(profiles) * 100, 1),
                    "avg_engagement": round(float(np.mean([m["engagement_score"] for m in members])), 1),
                    "avg_sentiment": round(float(np.mean(sents)), 3) if sents else 0.0,
                    "avg_churn_risk": round(float(np.mean([m["churn_probability"] for m in members])) * 100, 1),
                    "avg_calls": round(float(np.mean([m["total_calls"] for m in members])), 1),
                    "total_ltv": round(float(sum(m["lifetime_value"] for m in members)), 2),
                }
            )

        frequent_customers = sorted(profiles, key=lambda p: p["total_calls"], reverse=True)[:10]
        negative_trend_customers = [
            p for p in profiles if p["negative_trend"] or p["negative_ratio"] >= 0.5
        ]
        negative_trend_customers.sort(key=lambda p: (p["negative_trend"], p["negative_ratio"]), reverse=True)

        return {
            "method": method,
            "criteria": criteria,
            "segments": segments,
            "customers": sorted(profiles, key=lambda p: p["engagement_score"], reverse=True),
            "frequent_customers": frequent_customers,
            "negative_trend_customers": negative_trend_customers[:15],
            "note": (
                "Segments computed with standardized K-Means clustering (k=4) across live customer metrics."
                if method == "kmeans_behavioral_clustering"
                else "Fewer than 4 customers in database — using transparent rule-based segmentation fallback."
            ),
        }

    def get_customer_profile(self, customer_id: UUID) -> dict[str, Any]:
        snapshot = self._load_snapshot()
        customer_map = {c.id: c for c in snapshot["customers"]}
        customer = customer_map.get(customer_id)
        if customer is None:
            raise NotFoundError(detail="Customer not found")

        calls = snapshot["calls_by_customer"].get(customer_id, [])
        history = [self._extract_call_record(c, snapshot, customer_map) for c in calls]
        analytics = self._compute_single_churn(customer, history)

        return {
            "customer": analytics,
            "interactions": history,
        }

    def get_dashboard_data(
        self,
        days: int = 60,
        customer_id: UUID | None = None,
        sentiment_filter: str | None = None,
        risk_filter: str | None = None,
    ) -> dict[str, Any]:
        snapshot = self._load_snapshot()
        customer_map = {c.id: c for c in snapshot["customers"]}
        seg_result = self.segment_customers()
        churn_by_cid = {c["customer_id"]: c for c in seg_result["customers"]}

        # Filter customers by customer_id and risk_filter
        filtered_customers = []
        for c in seg_result["customers"]:
            if customer_id and c["customer_id"] != str(customer_id):
                continue
            if risk_filter and risk_filter != "All" and c["risk_level"] != risk_filter:
                continue
            filtered_customers.append(c)

        allowed_cids = {c["customer_id"] for c in filtered_customers}
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        # Filter calls by date, allowed customers, and sentiment
        filtered_calls: list[dict[str, Any]] = []
        for call in snapshot["calls"]:
            if str(call.customer_id) not in allowed_cids:
                continue
            if call.created_at and _as_utc(call.created_at) < cutoff:
                continue
            rec = self._extract_call_record(call, snapshot, customer_map)
            if sentiment_filter and sentiment_filter != "All" and (rec["sentiment"] or "Unanalyzed") != sentiment_filter:
                continue
            filtered_calls.append(rec)

        total_customers = len(filtered_customers)
        total_conversations = len(filtered_calls)
        analyzed_calls = [c for c in filtered_calls if c["sentiment"]]
        total_interactions = total_conversations

        sent_counts = Counter(c["sentiment"] for c in analyzed_calls)
        denom = len(analyzed_calls) or 1
        pos_pct = round(sent_counts.get("Positive", 0) / denom * 100, 1) if analyzed_calls else 0.0
        neg_pct = round(sent_counts.get("Negative", 0) / denom * 100, 1) if analyzed_calls else 0.0
        neu_pct = round(sent_counts.get("Neutral", 0) / denom * 100, 1) if analyzed_calls else 0.0

        avg_engagement = (
            round(float(np.mean([c["engagement_score"] for c in filtered_customers])), 1)
            if filtered_customers
            else 0.0
        )
        high_risk_count = sum(1 for c in filtered_customers if c["risk_level"] == "High")

        # Time series charts (volume, sentiment trend, engagement trend, interactions)
        daily_volume: dict[str, int] = defaultdict(int)
        daily_complaints: dict[str, int] = defaultdict(int)
        daily_escalations: dict[str, int] = defaultdict(int)
        daily_sent_scores: dict[str, list[float]] = defaultdict(list)

        for r in filtered_calls:
            if not r["date"]:
                continue
            d = r["date"]
            daily_volume[d] += 1
            if r["has_complaint"]:
                daily_complaints[d] += 1
            if r["escalated"]:
                daily_escalations[d] += 1
            if r["sentiment_score"] is not None:
                daily_sent_scores[d].append(r["sentiment_score"])

        volume_series = []
        engagement_series = []
        today = datetime.now(timezone.utc).date()
        # Only plot up to `days` (cap visual range at 90 days for clarity)
        span = min(days, 90)
        for offset in range(span - 1, -1, -1):
            day_str = (today - timedelta(days=offset)).isoformat()
            vol = daily_volume.get(day_str, 0)
            scores = daily_sent_scores.get(day_str, [])
            avg_s = round(float(np.mean(scores)), 3) if scores else None
            # Daily engagement index combines volume + sentiment when active
            eng_idx = round(min(100.0, vol * 18.0 + ((avg_s + 1.0) * 20.0)), 1) if vol > 0 and avg_s is not None else (round(vol * 15.0, 1) if vol > 0 else 0.0)
            volume_series.append(
                {
                    "date": day_str,
                    "conversations": vol,
                    "complaints": daily_complaints.get(day_str, 0),
                    "escalations": daily_escalations.get(day_str, 0),
                }
            )
            engagement_series.append(
                {
                    "date": day_str,
                    "avg_sentiment": avg_s,
                    "engagement_index": eng_idx,
                    "interactions": vol,
                }
            )

        intent_dist = [
            {"intent": k, "count": v}
            for k, v in Counter(c["intent"] for c in filtered_calls if c["intent"]).most_common()
        ]
        complaint_dist = [
            {"category": k, "count": v}
            for k, v in Counter(c["complaint_category"] for c in filtered_calls if c["complaint_category"]).most_common()
        ]
        sentiment_dist = [
            {"sentiment": s, "count": sent_counts.get(s, 0)}
            for s in ["Positive", "Neutral", "Negative"]
        ]
        risk_dist_counter = Counter(c["risk_level"] for c in filtered_customers)
        risk_dist = [
            {"risk_level": r, "count": risk_dist_counter.get(r, 0)}
            for r in ["High", "Medium", "Low"]
        ]
        segment_dist_counter = Counter(c.get("segment", "Unassigned") for c in filtered_customers)
        segment_dist = [
            {"segment": k, "count": v}
            for k, v in segment_dist_counter.most_common()
        ]

        sample_count = sum(1 for c in filtered_customers if c.get("is_sample_data"))

        return {
            "kpis": {
                "total_customers": total_customers,
                "total_conversations": total_conversations,
                "total_interactions": total_interactions,
                "positive_sentiment_pct": pos_pct,
                "negative_sentiment_pct": neg_pct,
                "neutral_sentiment_pct": neu_pct,
                "avg_engagement": avg_engagement,
                "high_risk_customers": high_risk_count,
                "analyzed_conversations": len(analyzed_calls),
            },
            "charts": {
                "sentiment_distribution": sentiment_dist,
                "engagement_trends": engagement_series,
                "conversation_volume": volume_series,
                "intent_distribution": intent_dist,
                "segmentation_distribution": segment_dist,
                "churn_risk_distribution": risk_dist,
                "complaint_categories": complaint_dist,
            },
            "meta": {
                "days": days,
                "contains_sample_data": sample_count > 0,
                "sample_customer_count": sample_count,
            },
        }

    def get_business_insights(self, days: int = 60) -> dict[str, Any]:
        """Generate honest, data-backed business insights and recommendations."""
        dashboard = self.get_dashboard_data(days=days)
        seg_data = self.segment_customers()
        conversations = self.list_conversations(days=days, limit=500)
        kpis = dashboard["kpis"]

        if kpis["total_customers"] == 0 or kpis["analyzed_conversations"] < 3:
            return {
                "sufficient_data": False,
                "message": (
                    "Insufficient analyzed conversation data to generate reliable business insights. "
                    "Add customers and analyze at least 3 conversations (or load the synthetic demonstration dataset)."
                ),
                "highlights": [],
                "recurring_complaints": [],
                "pain_points": [],
                "high_risk_segments": [],
                "recommendations": [],
            }

        # Recurring complaints
        complaints = dashboard["charts"]["complaint_categories"]
        # Pain points aggregation
        pp_counter: Counter[str] = Counter()
        for c in conversations:
            for pp in c.get("pain_points") or []:
                theme = pp.get("theme") if isinstance(pp, dict) else str(pp)
                if theme:
                    pp_counter[theme] += 1
        pain_points = [{"theme": t, "count": cnt} for t, cnt in pp_counter.most_common(8)]

        # Sentiment trend shift (recent 50% vs older 50% of period)
        dated = sorted(
            [c for c in conversations if c.get("created_at") and c.get("sentiment_score") is not None],
            key=lambda x: x["created_at"],
        )
        sentiment_shift = None
        if len(dated) >= 6:
            mid = len(dated) // 2
            old_avg = float(np.mean([c["sentiment_score"] for c in dated[:mid]]))
            new_avg = float(np.mean([c["sentiment_score"] for c in dated[mid:]]))
            sentiment_shift = round(new_avg - old_avg, 3)

        # High-risk segments
        high_risk_segments = [
            s for s in seg_data["segments"] if s["avg_churn_risk"] >= 45.0 or s["segment"] == "At-Risk Detractors"
        ]

        highlights: list[dict[str, str]] = []
        recommendations: list[dict[str, str]] = []

        if complaints:
            top_c = complaints[0]
            label = top_c["category"].replace("_", " ").title()
            highlights.append(
                {
                    "type": "warning",
                    "title": f"Top Complaint Driver: {label}",
                    "detail": f"{top_c['count']} recorded complaints in the last {days} days belong to '{label}'.",
                }
            )
            recommendations.append(
                {
                    "priority": "High",
                    "area": label,
                    "action": f"Audit root causes for '{label}' complaints and create a rapid-resolution playbook with proactive customer follow-up.",
                    "evidence": f"{top_c['count']} complaints linked to this category.",
                }
            )

        if kpis["negative_sentiment_pct"] >= 35.0:
            highlights.append(
                {
                    "type": "alert",
                    "title": f"Elevated Negative Sentiment ({kpis['negative_sentiment_pct']}%)",
                    "detail": f"Negative sentiment accounts for {kpis['negative_sentiment_pct']}% of {kpis['analyzed_conversations']} analyzed conversations.",
                }
            )
            recommendations.append(
                {
                    "priority": "High",
                    "area": "Customer Experience",
                    "action": "Prioritize callback coaching and escalation triage for negative-sentiment interactions before repeat contacts occur.",
                    "evidence": f"{kpis['negative_sentiment_pct']}% negative sentiment rate.",
                }
            )

        if sentiment_shift is not None:
            direction = "declined" if sentiment_shift < -0.05 else ("improved" if sentiment_shift > 0.05 else "remained stable")
            highlights.append(
                {
                    "type": "alert" if sentiment_shift < -0.05 else "info",
                    "title": f"Sentiment Trend {direction.title()}",
                    "detail": f"Average sentiment shifted by {sentiment_shift:+.3f} between the earlier and more recent half of the {days}-day window.",
                }
            )

        if kpis["high_risk_customers"] > 0:
            highlights.append(
                {
                    "type": "alert",
                    "title": f"{kpis['high_risk_customers']} High Churn-Risk Customer(s)",
                    "detail": f"Representing {round(kpis['high_risk_customers'] / max(1, kpis['total_customers']) * 100, 1)}% of the active customer base.",
                }
            )
            recommendations.append(
                {
                    "priority": "High",
                    "area": "Retention",
                    "action": "Assign dedicated outreach to High-risk accounts using their top churn-risk factors listed in the Churn Prediction module.",
                    "evidence": f"{kpis['high_risk_customers']} customers scored >= 65% churn risk.",
                }
            )

        if pain_points:
            top_pp = pain_points[0]
            recommendations.append(
                {
                    "priority": "Medium",
                    "area": top_pp["theme"],
                    "action": f"Address recurring pain point '{top_pp['theme']}' in product/operations reviews and update support macros.",
                    "evidence": f"Mentioned in {top_pp['count']} conversation(s).",
                }
            )

        if not recommendations:
            recommendations.append(
                {
                    "priority": "Low",
                    "area": "Monitoring",
                    "action": "Continue collecting conversation transcripts and monitor weekly sentiment and escalation metrics.",
                    "evidence": f"{kpis['analyzed_conversations']} conversations analyzed with stable metrics.",
                }
            )

        return {
            "sufficient_data": True,
            "message": f"Insights computed from {kpis['total_customers']} customers and {kpis['analyzed_conversations']} analyzed conversations.",
            "highlights": highlights,
            "recurring_complaints": complaints,
            "pain_points": pain_points,
            "high_risk_segments": high_risk_segments,
            "sentiment_shift": sentiment_shift,
            "recommendations": recommendations,
            "contains_sample_data": dashboard["meta"]["contains_sample_data"],
        }

    def get_system_status(self) -> dict[str, Any]:
        """Return safe runtime diagnostics without exposing secrets."""
        db_status = check_db_connection()
        artifacts_dir = Path(settings.ML_ARTIFACTS_DIR)
        model_names = [
            "emotion_detection",
            "intent_classification",
            "complaint_classification",
            "severity_prediction",
            "escalation_prediction",
            "resolution_time_prediction",
            "satisfaction_prediction",
            "churn_prediction",
            "complaint_volume_forecasting",
        ]
        models = []
        for name in model_names:
            mdir = artifacts_dir / name
            has_torch = (mdir / "model.pt").exists()
            has_nlp = (mdir / "nlp_pipeline.joblib").exists()
            metrics = _load_json_safe(mdir / "metrics.json")
            metadata = _load_json_safe(mdir / "metadata.json")
            models.append(
                {
                    "model": name,
                    "ready": has_torch or has_nlp,
                    "artifact_type": "pytorch" if has_torch else ("tfidf_logreg_nlp" if has_nlp else "missing"),
                    "metrics": metrics,
                    "source": (metadata or {}).get("model_source", "pytorch_model" if has_torch else "missing"),
                }
            )

        customers = list(self.db.execute(select(Customer)).scalars().all())
        calls = list(self.db.execute(select(Call)).scalars().all())
        sample_customers = sum(1 for c in customers if c.email.endswith(SAMPLE_EMAIL_SUFFIX))

        return {
            "environment": settings.ENVIRONMENT,
            "database": db_status,
            "record_counts": {
                "customers": len(customers),
                "sample_customers": sample_customers,
                "calls": len(calls),
            },
            "speech_to_text": {
                "model_name": settings.STT_MODEL_NAME,
                "device": settings.STT_DEVICE,
                "openai_api_key_configured": bool(settings.OPENAI_API_KEY),
                "max_upload_mb": settings.MAX_AUDIO_UPLOAD_MB,
                "allowed_extensions": settings.ALLOWED_AUDIO_EXTENSIONS,
            },
            "models": models,
        }
