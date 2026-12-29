"""
Reusable Plotly charts for the Product Analytics module.

Keeps styling consistent with the existing Enterprise CX Intelligence
theme while providing specialized SaaS product analytics visualizations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "primary": "#2563EB",
    "indigo": "#4F46E5",
    "positive": "#10B981",
    "neutral": "#F59E0B",
    "negative": "#EF4444",
    "slate": "#64748B",
    "grid": "#E2E8F0",
    "text": "#0F172A",
}


def _style(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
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


def dau_trend_chart(daily: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(daily or [])
    fig = go.Figure()
    if df.empty:
        return fig.add_annotation(text="No activity data available", showarrow=False)
    fig.add_trace(
        go.Bar(x=df["date"], y=df["new_users"], name="New Users", marker_color=PALETTE["positive"], opacity=0.85)
    )
    fig.add_trace(
        go.Bar(x=df["date"], y=df["returning_users"], name="Returning Active", marker_color=PALETTE["primary"], opacity=0.85)
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["dau"], name="Total DAU", mode="lines+markers", line=dict(color=PALETTE["text"], width=2), marker=dict(size=4))
    )
    fig.update_layout(barmode="stack")
    return _style(fig, "Daily Active Users (New vs Returning)")


def wau_mau_chart(weekly: list[dict[str, Any]], monthly: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    if weekly:
        wdf = pd.DataFrame(weekly)
        fig.add_trace(
            go.Scatter(x=wdf["week_start"], y=wdf["wau"], name="WAU (Weekly)", mode="lines+markers", line=dict(color=PALETTE["indigo"], width=2.4))
        )
    if monthly:
        mdf = pd.DataFrame(monthly)
        fig.add_trace(
            go.Bar(x=mdf["month"].astype(str) + "-01", y=mdf["mau"], name="MAU (Monthly)", marker_color="#93C5FD", opacity=0.65)
        )
    if not weekly and not monthly:
        return fig.add_annotation(text="No WAU/MAU data available", showarrow=False)
    return _style(fig, "Weekly & Monthly Active Users (WAU / MAU)")


def cohort_heatmap_chart(cohorts: list[dict[str, Any]]) -> go.Figure:
    if not cohorts:
        return go.Figure().add_annotation(text="Insufficient data for cohorts", showarrow=False)
    weeks = ["W0", "W1", "W2", "W3", "W4", "W5", "W6"]
    y_labels = [f"{c['cohort_week']} (n={c['cohort_size']})" for c in cohorts]
    z = []
    text = []
    for c in cohorts:
        row_z = []
        row_t = []
        for w in weeks:
            val = c["retention"].get(w)
            row_z.append(val if val is not None else np.nan)
            row_t.append(f"{val:.0f}%" if val is not None else "")
        z.append(row_z)
        text.append(row_t)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=weeks,
            y=y_labels,
            colorscale="Blues",
            zmin=0,
            zmax=100,
            text=text,
            texttemplate="%{text}",
            hovertemplate="Cohort: %{y}<br>Week: %{x}<br>Retention: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Weekly Cohort Retention Heatmap (%)", font=dict(size=15, color=PALETTE["text"]), x=0.01),
        height=360,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def returning_users_trend_chart(trend: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(trend or [])
    if df.empty:
        return go.Figure().add_annotation(text="No returning user data", showarrow=False)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["returning_pct"], name="Returning Share (%)", mode="lines", fill="tozeroy", line=dict(color=PALETTE["positive"], width=2), fillcolor="rgba(16,185,129,0.14)")
    )
    fig.update_yaxes(range=[0, 105], title="%")
    return _style(fig, "Returning User Ratio Over Time (%)")


def feature_adoption_bar_chart(features: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(features or [])
    if df.empty:
        return go.Figure().add_annotation(text="No feature usage events yet", showarrow=False)
    df = df.sort_values("adoption_rate_pct", ascending=True)
    color_map = {"High": PALETTE["positive"], "Moderate": PALETTE["neutral"], "Low": PALETTE["negative"]}
    fig = px.bar(
        df,
        x="adoption_rate_pct",
        y="feature_name",
        orientation="h",
        color="status",
        color_discrete_map=color_map,
        text=df["adoption_rate_pct"].astype(str) + "%",
        hover_data=["usage_count", "unique_users", "avg_uses_per_user"],
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(range=[0, 115], title="Adoption Rate (% of Registered Users)")
    fig.update_yaxes(title="")
    return _style(fig, "Feature Adoption Rate Comparison", height=360)


def feature_trends_chart(trends: list[dict[str, Any]], top_names: list[str]) -> go.Figure:
    df = pd.DataFrame(trends or [])
    fig = go.Figure()
    if df.empty or not top_names:
        return fig.add_annotation(text="No feature trend data available", showarrow=False)
    colors = [PALETTE["primary"], PALETTE["positive"], PALETTE["indigo"], PALETTE["neutral"], PALETTE["negative"]]
    for idx, name in enumerate(top_names[:5]):
        if name in df.columns:
            fig.add_trace(
                go.Scatter(x=df["date"], y=df[name], name=name, mode="lines", line=dict(color=colors[idx % len(colors)], width=2))
            )
    return _style(fig, "Feature Usage Trends (Top Features)")


def funnel_chart(stages: list[dict[str, Any]], title: str) -> go.Figure:
    df = pd.DataFrame(stages or [])
    if df.empty or df["users"].sum() == 0:
        return go.Figure().add_annotation(text="No funnel events recorded in this period", showarrow=False)
    fig = go.Figure(
        go.Funnel(
            y=df["label"],
            x=df["users"],
            textinfo="value+percent initial+percent previous",
            marker=dict(color=[PALETTE["primary"], "#3B82F6", "#60A5FA", "#10B981", "#059669"][: len(df)]),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["text"]), x=0.01),
        height=370,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def funnel_dropoff_chart(stages: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(stages or [])
    if df.empty or len(df) < 2:
        return go.Figure().add_annotation(text="Insufficient stages", showarrow=False)
    sub = df.iloc[1:]
    fig = px.bar(
        sub,
        x="label",
        y="drop_off_rate_pct",
        text=sub["drop_off_rate_pct"].astype(str) + "%",
        color_discrete_sequence=[PALETTE["negative"]],
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, 110], title="Drop-Off Rate (%)")
    fig.update_xaxes(title="Stage")
    return _style(fig, "Stage-by-Stage Drop-Off Rate (%)", height=340)


def session_heatmap_chart(heatmap: dict[str, Any]) -> go.Figure:
    matrix = heatmap.get("matrix") or []
    if not matrix or sum(sum(r) for r in matrix) == 0:
        return go.Figure().add_annotation(text="No session timestamps yet", showarrow=False)
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[f"{h:02d}:00" for h in heatmap.get("hours", list(range(24)))],
            y=heatmap.get("days", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
            colorscale="YlGnBu",
            hovertemplate="Day: %{y}<br>Hour (UTC): %{x}<br>Sessions: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="User Activity Heatmap (Day × Hour UTC)", font=dict(size=15, color=PALETTE["text"]), x=0.01),
        height=320,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def feedback_rating_chart(rating_dist: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(rating_dist or [])
    if df.empty or df["count"].sum() == 0:
        return go.Figure().add_annotation(text="No feedback ratings yet", showarrow=False)
    colors = [PALETTE["negative"], "#F97316", PALETTE["neutral"], "#84CC16", PALETTE["positive"]]
    fig = px.bar(
        df,
        x=df["rating"].astype(str) + " ★",
        y="count",
        color=df["rating"].astype(str),
        color_discrete_sequence=colors,
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Rating")
    fig.update_yaxes(title="Responses")
    return _style(fig, "Product Rating Distribution (1–5 Stars)", height=310)


def feedback_trend_chart(trend: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(trend or [])
    if df.empty:
        return go.Figure().add_annotation(text="No feedback trend yet", showarrow=False)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df["week_start"], y=df["avg_rating"], name="Avg Rating", mode="lines+markers", line=dict(color=PALETTE["primary"], width=2.4))
    )
    fig.update_yaxes(range=[0.8, 5.2], title="Avg Stars")
    return _style(fig, "Weekly Product Satisfaction Trend", height=310)
