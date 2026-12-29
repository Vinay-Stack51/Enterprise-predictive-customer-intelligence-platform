"""
Product Analytics Dashboard UI module for Streamlit.

Logically separate from Customer Intelligence: analyzes how *application
users* interact with the platform itself (events, DAU/WAU/MAU, retention
& cohorts, feature adoption, funnels, sessions, product feedback, and
data-backed product insights).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from api_client import APIError, CXApiClient
from product_charts import (
    cohort_heatmap_chart,
    dau_trend_chart,
    feature_adoption_bar_chart,
    feature_trends_chart,
    feedback_rating_chart,
    feedback_trend_chart,
    funnel_chart,
    funnel_dropoff_chart,
    returning_users_trend_chart,
    session_heatmap_chart,
    wau_mau_chart,
)


def _kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def _sample_banner(sample_count: int) -> None:
    if sample_count > 0:
        st.markdown(
            f'<div class="sample-banner"><strong>Synthetic Product Analytics Sample Data Notice:</strong> '
            f'Displaying metrics that include <strong>{sample_count}</strong> synthetic app user(s) '
            f'(<code>is_sample_data = true</code>). This dataset is for demonstration and does not represent real product usage.</div>',
            unsafe_allow_html=True,
        )


def _fmt_duration(seconds: float | int) -> str:
    sec = int(round(seconds or 0))
    if sec < 60:
        return f"{sec}s"
    return f"{sec // 60}m {sec % 60:02d}s"


def render_product_analytics(client: CXApiClient, section: str) -> None:
    # Common filter bar for Product Analytics
    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    days = f1.selectbox("Date Range", [7, 14, 30, 60, 90, 180], index=2, format_func=lambda d: f"Last {d} days", key="pa_days")
    include_sample = f2.toggle("Include Sample Data", value=True, key="pa_include_sample")
    user = st.session_state.get("user") or {}

    with f3:
        if user.get("role") in {"admin", "manager"}:
            bc1, bc2 = st.columns(2)
            if bc1.button("Load PA Demo Data", use_container_width=True, key="pa_load_demo"):
                with st.spinner("Generating synthetic product users, sessions, events & feedback..."):
                    try:
                        res = client.load_pa_demo_data()
                        st.success(res["message"])
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)
            if bc2.button("Clear PA Demo Data", use_container_width=True, key="pa_clear_demo"):
                try:
                    res = client.clear_pa_demo_data()
                    st.success(res["message"])
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

    if section == "PA: Overview":
        _tab_overview(client, days, include_sample)
    elif section == "PA: Engagement & Sessions":
        _tab_engagement_sessions(client, days, include_sample)
    elif section == "PA: Retention & Cohorts":
        _tab_retention(client, max(days, 30), include_sample)
    elif section == "PA: Feature Adoption":
        _tab_features(client, days, include_sample)
    elif section == "PA: Funnel Analytics":
        _tab_funnels(client, max(days, 30), include_sample)
    elif section == "PA: Feedback & Insights":
        _tab_feedback_insights(client, max(days, 30), include_sample)


def _tab_overview(client: CXApiClient, days: int, include_sample: bool) -> None:
    st.markdown('<div class="page-header"><h1 class="page-title">Product Analytics — Overview</h1><p class="page-subtitle">How application users discover, adopt, and return to the platform itself (separate from Customer Intelligence).</p></div>', unsafe_allow_html=True)

    overview = client.get_pa_overview(days=days, include_sample=include_sample)
    kpis = overview["kpis"]
    meta = overview["meta"]
    _sample_banner(meta.get("sample_user_count", 0))

    if kpis["total_registered_users"] == 0:
        st.info("No product analytics events tracked yet. Interact with the platform or click **Load PA Demo Data** above.")
        return

    r1 = st.columns(4)
    with r1[0]:
        _kpi("DAU (Daily Active)", str(kpis["dau"]), "Distinct users today")
    with r1[1]:
        _kpi("WAU (Weekly Active)", str(kpis["wau"]), "Distinct users (7d)")
    with r1[2]:
        _kpi("MAU (Monthly Active)", str(kpis["mau"]), f"Stickiness {kpis['stickiness_pct']}%")
    with r1[3]:
        _kpi("Total App Users", str(kpis["total_registered_users"]), f"{kpis['new_users']} new • {kpis['returning_users']} returning")

    r2 = st.columns(4)
    with r2[0]:
        d7 = kpis["day_7_retention_pct"]
        _kpi("Day-7 Retention", f"{d7}%" if d7 is not None else "N/A", "Cohort-eligible users")
    with r2[1]:
        _kpi("Avg Session Duration", _fmt_duration(kpis["avg_session_duration_seconds"]), f"{kpis['avg_sessions_per_user']} sessions/user")
    with r2[2]:
        _kpi("Feature Adoption", f"{kpis['feature_adoption_pct']}%", "Users using ≥ 1 feature")
    with r2[3]:
        _kpi("Tracked Events", str(kpis["total_events_in_range"]), f"Last {days} days")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(dau_trend_chart(overview["trends"]["daily"]), use_container_width=True)
    with c2:
        st.plotly_chart(wau_mau_chart(overview["trends"]["weekly"], overview["trends"]["monthly"]), use_container_width=True)

    with st.expander("Metric Time Windows & Deduplication Definitions"):
        st.json(meta["windows"])


def _tab_engagement_sessions(client: CXApiClient, days: int, include_sample: bool) -> None:
    st.markdown('<div class="page-header"><h1 class="page-title">Engagement & Session Analytics</h1><p class="page-subtitle">Active user trends, session durations, abandonment, and peak usage hours.</p></div>', unsafe_allow_html=True)

    ov = client.get_pa_overview(days=days, include_sample=include_sample)
    sess = client.get_pa_sessions(days=days, include_sample=include_sample)
    _sample_banner(sess["meta"].get("sample_user_count", 0))
    s = sess["summary"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _kpi("Total Sessions", str(s["total_sessions"]), f"{s['sessions_per_user']} per user")
    with k2:
        _kpi("Completion Rate", f"{s['completion_rate_pct']}%", f"{s['completed_sessions']} completed")
    with k3:
        _kpi("Abandoned Sessions", str(s["abandoned_sessions"]), f"{s['active_sessions']} currently active")
    with k4:
        _kpi("Avg Duration", _fmt_duration(s["avg_duration_seconds"]), "Started → Ended")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(dau_trend_chart(ov["trends"]["daily"]), use_container_width=True)
    with c2:
        st.plotly_chart(session_heatmap_chart(sess["activity_heatmap"]), use_container_width=True)

    st.markdown("#### Frequently Used Features During Sessions")
    if sess["top_session_features"]:
        st.dataframe(pd.DataFrame(sess["top_session_features"]), use_container_width=True, hide_index=True)
    else:
        st.info("No session feature usage events recorded yet.")

    with st.expander("Recent Raw Event Log"):
        events = client.get_pa_events(days=days, include_sample=include_sample, limit=100)
        if events:
            st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
        else:
            st.info("No events recorded.")


def _tab_retention(client: CXApiClient, days: int, include_sample: bool) -> None:
    st.markdown('<div class="page-header"><h1 class="page-title">Retention & Cohort Analysis</h1><p class="page-subtitle">Day 1, Day 7, Day 30 retention rates and weekly registration cohorts.</p></div>', unsafe_allow_html=True)

    ret = client.get_pa_retention(days=days, include_sample=include_sample)
    _sample_banner(ret["meta"].get("sample_user_count", 0))
    summ = ret["summary"]

    r1, r2, r3 = st.columns(3)
    with r1:
        d1 = summ["day_1_retention_pct"]
        _kpi("Day-1 Retention", f"{d1}%" if d1 is not None else "N/A", f"{summ['day_1_detail']['retained_users']} / {summ['day_1_detail']['eligible_users']} eligible")
    with r2:
        d7 = summ["day_7_retention_pct"]
        _kpi("Day-7 Retention", f"{d7}%" if d7 is not None else "N/A", f"{summ['day_7_detail']['retained_users']} / {summ['day_7_detail']['eligible_users']} eligible")
    with r3:
        d30 = summ["day_30_retention_pct"]
        _kpi("Day-30 Retention", f"{d30}%" if d30 is not None else "N/A", f"{summ['day_30_detail']['retained_users']} / {summ['day_30_detail']['eligible_users']} eligible")

    st.plotly_chart(cohort_heatmap_chart(ret["cohorts"]), use_container_width=True)
    st.plotly_chart(returning_users_trend_chart(ret["returning_trend"]), use_container_width=True)
    st.info(f"**Methodology:** {ret['methodology']}")


def _tab_features(client: CXApiClient, days: int, include_sample: bool) -> None:
    st.markdown('<div class="page-header"><h1 class="page-title">Feature Adoption Analytics</h1><p class="page-subtitle">Measure which application features drive recurring value and which need UX discovery improvements.</p></div>', unsafe_allow_html=True)

    feat = client.get_pa_features(days=days, include_sample=include_sample)
    _sample_banner(feat["meta"].get("sample_user_count", 0))

    if not feat["features"]:
        st.info("No feature usage events recorded yet.")
        return

    c1, c2 = st.columns([1.2, 1.1])
    with c1:
        st.plotly_chart(feature_adoption_bar_chart(feat["features"]), use_container_width=True)
    with c2:
        st.plotly_chart(feature_trends_chart(feat["trends"], feat["top_feature_names"]), use_container_width=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Most-Used Features")
        st.dataframe(pd.DataFrame(feat["most_used"]), use_container_width=True, hide_index=True)
    with t2:
        st.markdown("#### Least-Used Features")
        st.dataframe(pd.DataFrame(feat["least_used"]), use_container_width=True, hide_index=True)

    if feat["low_adoption_recommendations"]:
        st.markdown("#### Low-Adoption Improvement Recommendations")
        for rec in feat["low_adoption_recommendations"]:
            st.markdown(
                f'<div class="insight-card warning"><strong>{rec["feature_name"]} ({rec["adoption_rate_pct"]}% adoption)</strong><br>{rec["recommendation"]}</div>',
                unsafe_allow_html=True,
            )


def _tab_funnels(client: CXApiClient, days: int, include_sample: bool) -> None:
    st.markdown('<div class="page-header"><h1 class="page-title">Funnel Analysis</h1><p class="page-subtitle">Sequential step conversion and drop-off analysis across registration, workflows, or custom event sequences.</p></div>', unsafe_allow_html=True)

    mode = st.radio("Funnel Mode", ["Registration Funnel", "Conversation Analysis Workflow", "Custom Funnel"], horizontal=True)
    if mode == "Registration Funnel":
        fn = client.get_pa_funnel("registration", days=days, include_sample=include_sample)
    elif mode == "Conversation Analysis Workflow":
        fn = client.get_pa_funnel("conversation_analysis", days=days, include_sample=include_sample)
    else:
        raw_steps = st.text_input(
            "Ordered Event Names (comma-separated)",
            value="session_started, dashboard_visit, feature_used, workflow_completed",
        )
        steps = [s.strip() for s in raw_steps.split(",") if s.strip()]
        if len(steps) < 2:
            st.warning("Enter at least 2 comma-separated event names.")
            return
        fn = client.run_pa_custom_funnel("Custom Event Funnel", steps, days=days, include_sample=include_sample)

    _sample_banner(fn["meta"].get("sample_user_count", 0))
    st.caption(f"Overall end-to-end conversion rate: **{fn['overall_conversion_pct']}%**")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.plotly_chart(funnel_chart(fn["stages"], fn["name"]), use_container_width=True)
    with c2:
        st.plotly_chart(funnel_dropoff_chart(fn["stages"]), use_container_width=True)

    st.dataframe(pd.DataFrame(fn["stages"]), use_container_width=True, hide_index=True)


def _tab_feedback_insights(client: CXApiClient, days: int, include_sample: bool) -> None:
    st.markdown('<div class="page-header"><h1 class="page-title">Product Feedback & Insights</h1><p class="page-subtitle">In-app user satisfaction, feature complaints, and data-backed product improvement recommendations.</p></div>', unsafe_allow_html=True)

    sub_ins, sub_fb, sub_submit = st.tabs(["Product Insights", "Feedback Analytics", "Submit Feedback"])

    with sub_ins:
        ins = client.get_pa_insights(days=days, include_sample=include_sample)
        if not ins.get("sufficient_data"):
            st.warning(ins.get("message", "Insufficient data."))
        else:
            if ins.get("contains_sample_data"):
                st.info("Note: Product insights currently include synthetic demo records (`is_sample_data = true`).")
            st.caption(ins["message"])

            if ins["problems"]:
                st.markdown("#### Identified Product Problems")
                for p in ins["problems"]:
                    cls = "alert" if p["severity"] == "High" else "warning"
                    st.markdown(
                        f'<div class="insight-card {cls}"><strong>[{p["severity"]}] {p["type"]}</strong><br>{p["detail"]}</div>',
                        unsafe_allow_html=True,
                    )
            if ins["positive_signals"]:
                st.markdown("#### Positive Momentum Signals")
                for s in ins["positive_signals"]:
                    st.success(f"**{s['type']}:** {s['detail']}")
            if ins["recommendations"]:
                st.markdown("#### Data-Backed UX & Product Recommendations")
                for rec in ins["recommendations"]:
                    st.markdown(
                        f'<div class="insight-card"><strong>[{rec["priority"]} Priority] {rec["area"]}</strong><br>'
                        f'{rec["action"]}<br><small style="color:#64748b;">Evidence: {rec["evidence"]}</small></div>',
                        unsafe_allow_html=True,
                    )

    with sub_fb:
        fb = client.get_pa_feedback(days=days, include_sample=include_sample)
        _sample_banner(fb["meta"].get("sample_user_count", 0))
        fs = fb["summary"]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            _kpi("Total Feedback", str(fs["total_feedback"]))
        with k2:
            _kpi("Avg Rating", f"{fs['avg_rating']:.2f} / 5.0")
        with k3:
            _kpi("Positive Feedback", f"{fs['positive_pct']}%", f"{fs['positive_count']} responses")
        with k4:
            _kpi("Negative Feedback", f"{fs['negative_pct']}%", f"{fs['negative_count']} responses")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(feedback_rating_chart(fb["rating_distribution"]), use_container_width=True)
        with c2:
            st.plotly_chart(feedback_trend_chart(fb["satisfaction_trend"]), use_container_width=True)

        if fb["feature_complaints"]:
            st.markdown("#### Feature-Related Negative Feedback")
            st.dataframe(pd.DataFrame(fb["feature_complaints"]), use_container_width=True, hide_index=True)

        if fb["recent_comments"]:
            st.markdown("#### Recent Feedback Comments")
            st.dataframe(pd.DataFrame(fb["recent_comments"]), use_container_width=True, hide_index=True)

    with sub_submit:
        with st.form("pa_feedback_form"):
            feat = st.selectbox(
                "Feature",
                [
                    "Overview Dashboard",
                    "Customers",
                    "Conversation Analysis",
                    "Customer Segmentation",
                    "Churn Prediction",
                    "Business Insights",
                    "Analytics",
                    "Product Analytics",
                    "Settings",
                ],
            )
            cat = st.selectbox("Category", ["ux", "performance", "bug", "feature_request", "reliability", "general"])
            rating = st.slider("Rating", 1, 5, 4)
            comment = st.text_area("Feedback Comment", placeholder="Tell us what works well or what we should improve...")
            if st.form_submit_button("Submit Product Feedback", type="primary"):
                try:
                    res = client.submit_pa_feedback(
                        rating=rating,
                        category=cat,
                        feature_name=feat,
                        comment=comment,
                        session_key=st.session_state.get("pa_session_key"),
                    )
                    st.success(f"Thank you! Feedback recorded (Rating: {res['rating']}/5, Sentiment: {res['sentiment']}).")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)
