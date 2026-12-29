"""
Reusable Plotly enterprise visualizations for the CX Intelligence Platform.

Uses a consistent, accessible executive palette and clean layout defaults.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "primary": "#2563EB",
    "indigo": "#4F46E5",
    "positive": "#10B981",
    "neutral": "#F59E0B",
    "negative": "#EF4444",
    "slate": "#475569",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#64748B",
}

SENTIMENT_COLORS = {
    "Positive": PALETTE["positive"],
    "Neutral": PALETTE["neutral"],
    "Negative": PALETTE["negative"],
}

RISK_COLORS = {
    "High": PALETTE["negative"],
    "Medium": PALETTE["neutral"],
    "Low": PALETTE["positive"],
}


def _apply_layout(fig: go.Figure, title: str, height: int = 320) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["text"], family="Inter, Segoe UI, sans-serif"), x=0.01),
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["text"], size=12, family="Inter, Segoe UI, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def sentiment_donut_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    if df.empty or df["count"].sum() == 0:
        return go.Figure().add_annotation(text="No sentiment data available", showarrow=False)
    fig = px.pie(
        df,
        names="sentiment",
        values="count",
        hole=0.58,
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        title=dict(text="Customer Sentiment Distribution", font=dict(size=15, color=PALETTE["text"]), x=0.01),
        height=320,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
    )
    return fig


def conversation_volume_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    fig = go.Figure()
    if df.empty:
        return fig.add_annotation(text="No conversation data available", showarrow=False)
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["conversations"],
            name="Conversations",
            marker_color=PALETTE["primary"],
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["complaints"],
            name="Complaints",
            mode="lines+markers",
            line=dict(color=PALETTE["negative"], width=2),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["escalations"],
            name="Escalations",
            mode="lines",
            line=dict(color=PALETTE["neutral"], width=2, dash="dot"),
        )
    )
    return _apply_layout(fig, "Conversation Volume & Complaint Trends")


def engagement_trend_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    fig = go.Figure()
    if df.empty:
        return fig.add_annotation(text="No engagement data available", showarrow=False)
    active = df[df["interactions"] > 0]
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["engagement_index"],
            name="Engagement Index",
            mode="lines",
            fill="tozeroy",
            line=dict(color=PALETTE["indigo"], width=2.2),
            fillcolor="rgba(79,70,229,0.12)",
        )
    )
    if not active.empty and active["avg_sentiment"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=active["date"],
                y=(active["avg_sentiment"] + 1.0) * 50.0,
                name="Sentiment (0–100 scale)",
                mode="markers+lines",
                line=dict(color=PALETTE["positive"], width=1.6, dash="dash"),
                marker=dict(size=5),
            )
        )
    return _apply_layout(fig, "Customer Engagement & Sentiment Trends")


def intent_bar_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    if df.empty:
        return go.Figure().add_annotation(text="No intent data available", showarrow=False)
    df["label"] = df["intent"].str.replace("_", " ").str.title()
    df = df.sort_values("count", ascending=True)
    fig = px.bar(
        df,
        x="count",
        y="label",
        orientation="h",
        color="count",
        color_continuous_scale=[[0, "#93C5FD"], [1, PALETTE["primary"]]],
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(title="Conversations")
    fig.update_yaxes(title="")
    return _apply_layout(fig, "Customer Intent Distribution")


def complaint_category_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    if df.empty:
        return go.Figure().add_annotation(text="No complaints recorded in this filter", showarrow=False)
    df["label"] = df["category"].str.replace("_", " ").str.title()
    df = df.sort_values("count", ascending=True)
    fig = px.bar(
        df,
        x="count",
        y="label",
        orientation="h",
        color_discrete_sequence=[PALETTE["negative"]],
    )
    fig.update_xaxes(title="Complaints")
    fig.update_yaxes(title="")
    return _apply_layout(fig, "Customer Complaint Categories")


def segmentation_bar_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    if df.empty:
        return go.Figure().add_annotation(text="No segmentation data available", showarrow=False)
    fig = px.bar(
        df,
        x="segment",
        y="count",
        color="segment",
        color_discrete_sequence=[PALETTE["primary"], PALETTE["positive"], PALETTE["negative"], PALETTE["neutral"]],
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Customers")
    return _apply_layout(fig, "Customer Segmentation Distribution")


def churn_risk_chart(data: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(data or [])
    if df.empty or df["count"].sum() == 0:
        return go.Figure().add_annotation(text="No churn risk data available", showarrow=False)
    fig = px.bar(
        df,
        x="risk_level",
        y="count",
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        text="count",
        category_orders={"risk_level": ["High", "Medium", "Low"]},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Risk Category")
    fig.update_yaxes(title="Customers")
    return _apply_layout(fig, "Churn Risk Distribution")


def segment_scatter_chart(customers: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(customers or [])
    if df.empty:
        return go.Figure().add_annotation(text="No customer records available", showarrow=False)
    df["avg_sentiment_fill"] = df["avg_sentiment"].fillna(0.0)
    df["churn_pct"] = (df["churn_probability"] * 100).round(1)
    fig = px.scatter(
        df,
        x="engagement_score",
        y="avg_sentiment_fill",
        size="total_calls",
        color="segment",
        hover_name="customer_name",
        hover_data=["account_tier", "churn_pct", "complaint_count", "lifetime_value"],
        size_max=34,
        color_discrete_sequence=[PALETTE["primary"], PALETTE["positive"], PALETTE["negative"], PALETTE["neutral"]],
    )
    fig.update_xaxes(title="Engagement Score (0–100)")
    fig.update_yaxes(title="Average Sentiment (-1 to +1)")
    return _apply_layout(fig, "Customer Segment Map (Engagement vs Sentiment)", height=390)


def complaint_forecast_chart(history: list[dict[str, Any]], forecast: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    if history:
        hdf = pd.DataFrame(history)
        fig.add_trace(
            go.Scatter(
                x=hdf["date"],
                y=hdf["complaint_count"],
                name="Actual Complaints",
                mode="lines+markers",
                line=dict(color=PALETTE["primary"], width=2),
            )
        )
    if forecast:
        fdf = pd.DataFrame(forecast)
        fig.add_trace(
            go.Scatter(
                x=fdf["date"],
                y=fdf["predicted_count"],
                name="LSTM Forecast",
                mode="lines+markers",
                line=dict(color=PALETTE["neutral"], width=2.4, dash="dash"),
            )
        )
    return _apply_layout(fig, "Complaint Volume History & LSTM Forecast")
