"""
Enterprise Predictive Customer Intelligence Platform — Interactive UI.

Communicates exclusively with the FastAPI REST API (`API_BASE_URL`) and
renders all visualizations with Plotly using live database records.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from api_client import APIError, CXApiClient
from product_analytics_page import render_product_analytics
from charts import (
    churn_risk_chart,
    complaint_category_chart,
    complaint_forecast_chart,
    conversation_volume_chart,
    engagement_trend_chart,
    intent_bar_chart,
    segment_scatter_chart,
    segmentation_bar_chart,
    sentiment_donut_chart,
)

st.set_page_config(
    page_title="Enterprise CX Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Enterprise Theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #f4f6fa; color: #0f172a; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] * { color: #e2e8f0; }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        margin-bottom: 10px;
    }
    .kpi-label { font-size: 0.78rem; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.75rem; font-weight: 700; color: #0f172a; margin-top: 4px; line-height: 1.15; }
    .kpi-sub { font-size: 0.76rem; color: #64748b; margin-top: 4px; }
    .page-header { margin-bottom: 12px; }
    .page-title { font-size: 1.7rem; font-weight: 700; color: #0f172a; margin: 0; }
    .page-subtitle { font-size: 0.92rem; color: #64748b; margin: 4px 0 0 0; }
    .sample-banner {
        background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
        padding: 8px 14px; border-radius: 8px; font-size: 0.85rem; margin-bottom: 14px;
    }
    .badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
    .badge-high { background: #fee2e2; color: #b91c1c; }
    .badge-medium { background: #fef3c7; color: #b45309; }
    .badge-low { background: #d1fae5; color: #047857; }
    .badge-info { background: #dbeafe; color: #1d4ed8; }
    .insight-card {
        background: #ffffff; border: 1px solid #e2e8f0; border-left: 4px solid #2563eb;
        border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
    }
    .insight-card.alert { border-left-color: #ef4444; }
    .insight-card.warning { border-left-color: #f59e0b; }
    div[data-testid="stPlotlyChart"] {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 8px 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_client() -> CXApiClient:
    base_url = st.session_state.get("api_base_url") or os.environ.get("API_BASE_URL") or "http://localhost:8000/api/v1"
    token = st.session_state.get("access_token")
    return CXApiClient(base_url=base_url, access_token=token)


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-header"><h1 class="page-title">{title}</h1><p class="page-subtitle">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_sample_banner(sample_count: int) -> None:
    if sample_count > 0:
        st.markdown(
            f'<div class="sample-banner"><strong>Synthetic Demonstration Data Notice:</strong> '
            f'Showing metrics that include <strong>{sample_count}</strong> synthetic sample customer(s) '
            f'(<code>@demo-cx.example</code>). This data is generated for demonstration and is not real customer activity.</div>',
            unsafe_allow_html=True,
        )


def risk_badge(level: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(level, "badge-info")
    return f'<span class="badge {cls}">{level}</span>'


# ---------------------------------------------------------------------------
# Authentication View
# ---------------------------------------------------------------------------
def render_login() -> None:
    st.markdown("<br>", unsafe_allow_html=True)
    _, col, _ = st.columns([1.2, 1.3, 1.2])
    with col:
        st.markdown("## Enterprise CX Intelligence")
        st.caption("AI-Powered Predictive Customer Intelligence Platform")
        client = get_client()
        health = client.health()
        if health.get("status") == "ok":
            db_info = health.get("database", {})
            st.success(f"Backend connected • DB dialect: `{db_info.get('dialect', 'unknown')}`")
        elif health.get("status") == "degraded":
            st.warning("Backend reachable, but database connectivity check failed.")
        else:
            st.error(f"Backend API unreachable at `{client.base_url}`.")

        tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])
        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", value="admin@cx-platform.local")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")
            st.caption("Default seeded local admin: `admin@cx-platform.local` / `ChangeMe123!` (change before production).")
            if submitted:
                try:
                    tokens = client.login(email, password)
                    st.session_state["access_token"] = tokens["access_token"]
                    st.session_state["refresh_token"] = tokens.get("refresh_token")
                    authed = get_client()
                    st.session_state["user"] = authed.me()
                    sess = authed.start_pa_session(entry_page="Overview Dashboard")
                    if sess:
                        st.session_state["pa_session_key"] = sess.get("session_key")
                    authed.track_event("login", "Auth", session_key=st.session_state.get("pa_session_key"))
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

        with tab_reg:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name")
                reg_email = st.text_input("Work Email")
                reg_pass = st.text_input("Password (min 8 chars)", type="password")
                reg_role = st.selectbox("Role", ["manager", "agent", "admin"])
                reg_submit = st.form_submit_button("Register Account", use_container_width=True)
            if reg_submit:
                try:
                    client.register(reg_email, reg_pass, reg_name, reg_role)
                    st.success("Account created! Switch to the Sign In tab to log in.")
                except APIError as exc:
                    st.error(exc.message)


# ---------------------------------------------------------------------------
# 1. Overview Dashboard
# ---------------------------------------------------------------------------
def page_overview(client: CXApiClient) -> None:
    render_header("Overview Dashboard", "Real-time enterprise customer intelligence metrics computed from stored records.")

    customers = client.list_customers(limit=500)
    with st.expander("Filters (Date Range, Customer, Sentiment, Churn Risk)", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        days = f1.selectbox("Date Range", [7, 14, 30, 60, 90, 180, 365], index=3, format_func=lambda d: f"Last {d} days")
        cust_options = {"All Customers": None}
        for c in customers:
            cust_options[f"{c['full_name']} ({c['account_tier']})"] = c["id"]
        selected_cust_label = f2.selectbox("Customer", list(cust_options.keys()))
        selected_cust = cust_options[selected_cust_label]
        sentiment_filter = f3.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"])
        risk_filter = f4.selectbox("Churn Risk", ["All", "High", "Medium", "Low"])

    data = client.get_dashboard(days=days, customer_id=selected_cust, sentiment=sentiment_filter, risk_level=risk_filter)
    kpis = data["kpis"]
    charts = data["charts"]
    meta = data["meta"]

    render_sample_banner(meta.get("sample_customer_count", 0))

    if kpis["total_customers"] == 0:
        st.info("No customer data yet. Go to **Settings** to load the synthetic demonstration dataset or add customers in **Customers**.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Total Customers", str(kpis["total_customers"]), "Matching active filters")
    with c2:
        render_kpi("Total Conversations", str(kpis["total_conversations"]), f"{kpis['analyzed_conversations']} AI-analyzed")
    with c3:
        render_kpi("Total Interactions", str(kpis["total_interactions"]), f"Last {days} days")
    with c4:
        render_kpi("High-Risk Customers", str(kpis["high_risk_customers"]), "Churn risk ≥ 65%")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi("Positive Sentiment", f"{kpis['positive_sentiment_pct']}%", "Of analyzed calls")
    with c6:
        render_kpi("Negative Sentiment", f"{kpis['negative_sentiment_pct']}%", "Of analyzed calls")
    with c7:
        render_kpi("Neutral Sentiment", f"{kpis['neutral_sentiment_pct']}%", "Of analyzed calls")
    with c8:
        render_kpi("Avg Engagement", f"{kpis['avg_engagement']} / 100", "Recency, volume & tone")

    st.markdown("#### Executive Visualizations")
    r1a, r1b = st.columns([1.6, 1])
    with r1a:
        st.plotly_chart(conversation_volume_chart(charts["conversation_volume"]), use_container_width=True)
    with r1b:
        st.plotly_chart(sentiment_donut_chart(charts["sentiment_distribution"]), use_container_width=True)

    r2a, r2b = st.columns(2)
    with r2a:
        st.plotly_chart(engagement_trend_chart(charts["engagement_trends"]), use_container_width=True)
    with r2b:
        st.plotly_chart(intent_bar_chart(charts["intent_distribution"]), use_container_width=True)

    r3a, r3b, r3c = st.columns(3)
    with r3a:
        st.plotly_chart(segmentation_bar_chart(charts["segmentation_distribution"]), use_container_width=True)
    with r3b:
        st.plotly_chart(churn_risk_chart(charts["churn_risk_distribution"]), use_container_width=True)
    with r3c:
        st.plotly_chart(complaint_category_chart(charts["complaint_categories"]), use_container_width=True)


# ---------------------------------------------------------------------------
# 2. Customers
# ---------------------------------------------------------------------------
def page_customers(client: CXApiClient) -> None:
    render_header("Customers", "Manage customer profiles, inspect interaction history, and review customer-level analytics.")

    tab_dir, tab_add, tab_profile = st.tabs(["Customer Directory", "Add Customer", "Customer Intelligence Profile"])

    customers = client.list_customers(limit=500)

    with tab_dir:
        col_s, col_t = st.columns([2, 1])
        search = col_s.text_input("Search by name, email, or region", "")
        tier_filter = col_t.selectbox("Account Tier", ["All", "enterprise", "premium", "standard", "basic"])
        rows = customers
        if search:
            q = search.lower()
            rows = [r for r in rows if q in r["full_name"].lower() or q in r["email"].lower() or q in (r.get("region") or "").lower()]
        if tier_filter != "All":
            rows = [r for r in rows if r["account_tier"] == tier_filter]

        if not rows:
            st.info("No customers match the current filter. Create one in **Add Customer** or load sample data in **Settings**.")
        else:
            df = pd.DataFrame(rows)[["full_name", "email", "account_tier", "tenure_months", "lifetime_value", "region", "phone_number"]]
            df["data_type"] = df["email"].apply(lambda e: "Sample" if str(e).endswith("@demo-cx.example") else "Standard")
            df = df.sort_values("lifetime_value", ascending=False)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"Showing {len(df)} customer(s).")

    with tab_add:
        with st.form("create_customer_form"):
            a1, a2 = st.columns(2)
            full_name = a1.text_input("Full Name *")
            email = a2.text_input("Email *")
            a3, a4, a5 = st.columns(3)
            phone = a3.text_input("Phone Number")
            tier = a4.selectbox("Account Tier", ["enterprise", "premium", "standard", "basic"], index=2)
            region = a5.text_input("Region", value="North America")
            a6, a7 = st.columns(2)
            tenure = a6.number_input("Tenure (Months)", min_value=0, max_value=600, value=12)
            ltv = a7.number_input("Lifetime Value ($)", min_value=0.0, value=5000.0, step=500.0)
            submitted = st.form_submit_button("Create Customer", type="primary")
        if submitted:
            if not full_name.strip() or not email.strip():
                st.error("Full Name and Email are required.")
            else:
                try:
                    created = client.create_customer(
                        {
                            "full_name": full_name.strip(),
                            "email": email.strip(),
                            "phone_number": phone.strip() or None,
                            "account_tier": tier,
                            "region": region.strip() or None,
                            "tenure_months": int(tenure),
                            "lifetime_value": float(ltv),
                        }
                    )
                    st.success(f"Customer **{created['full_name']}** created successfully.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

    with tab_profile:
        if not customers:
            st.info("No customers available.")
            return
        cmap = {f"{c['full_name']} — {c['email']}": c["id"] for c in customers}
        chosen = st.selectbox("Select Customer", list(cmap.keys()))
        cid = cmap[chosen]
        profile = client.get_customer_profile(cid)
        cust = profile["customer"]
        interactions = profile["interactions"]

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi("Engagement Score", f"{cust['engagement_score']} / 100")
        with p2:
            render_kpi("Churn Risk", f"{cust['churn_probability'] * 100:.1f}%", cust["risk_level"])
        with p3:
            render_kpi("Conversations", str(cust["total_calls"]), f"{cust['complaint_count']} complaint(s)")
        with p4:
            render_kpi("Lifetime Value", f"${cust['lifetime_value']:,.0f}", f"{cust['tenure_months']} mo tenure")

        st.markdown(f"**Risk Explanation:** {cust['explanation']}")
        if interactions:
            st.markdown("#### Interaction History")
            idf = pd.DataFrame(interactions)[
                ["date", "channel", "status", "sentiment", "emotion", "intent", "complaint_category", "satisfaction_score", "summary"]
            ]
            st.dataframe(idf, use_container_width=True, hide_index=True)
        else:
            st.info("No recorded interactions for this customer yet.")

        user = st.session_state.get("user") or {}
        if user.get("role") in {"admin", "manager"}:
            with st.expander("Danger Zone — Update / Delete Customer"):
                with st.form("update_customer_form"):
                    new_tier = st.selectbox("Update Tier", ["enterprise", "premium", "standard", "basic"], index=["enterprise", "premium", "standard", "basic"].index(cust["account_tier"]) if cust["account_tier"] in ["enterprise", "premium", "standard", "basic"] else 2)
                    new_ltv = st.number_input("Update LTV ($)", min_value=0.0, value=float(cust["lifetime_value"]))
                    if st.form_submit_button("Save Changes"):
                        client.update_customer(cid, {"account_tier": new_tier, "lifetime_value": float(new_ltv)})
                        st.success("Customer updated.")
                        st.rerun()
                if st.button("Delete Customer", type="secondary"):
                    client.delete_customer(cid)
                    st.success("Customer deleted.")
                    st.rerun()


# ---------------------------------------------------------------------------
# 3. Conversation Analysis
# ---------------------------------------------------------------------------
def page_conversations(client: CXApiClient) -> None:
    render_header(
        "Conversation Analysis",
        "Upload customer audio for Whisper transcription or submit conversation text for full AI/NLP analysis.",
    )
    customers = client.list_customers(limit=500)
    tab_text, tab_audio, tab_history = st.tabs(["Analyze Conversation Text", "Upload Audio (Whisper STT)", "Processed History"])

    cust_map = {f"{c['full_name']} ({c['email']})": c["id"] for c in customers}

    with tab_text:
        if not customers:
            st.warning("Create a customer first (or load sample data in Settings) before analyzing conversations.")
        else:
            with st.form("analyze_text_form"):
                c_label = st.selectbox("Customer", list(cust_map.keys()), key="text_cust")
                col_ch, col_dur = st.columns(2)
                channel = col_ch.selectbox("Channel", ["uploaded_audio", "phone", "voip"])
                duration = col_dur.number_input("Duration (seconds)", min_value=10, max_value=7200, value=240)
                text = st.text_area(
                    "Conversation Transcript",
                    height=150,
                    placeholder="Paste or type a customer support conversation here...",
                )
                go_btn = st.form_submit_button("Run AI Analysis", type="primary")
            if go_btn:
                if len(text.strip()) < 5:
                    st.error("Please enter at least 5 characters of conversation text.")
                else:
                    with st.spinner("Running emotion, sentiment, intent, summarization, complaint & risk models..."):
                        try:
                            skey = st.session_state.get("pa_session_key")
                            client.track_event("workflow_started", "Conversation Analysis", workflow_name="conversation_analysis", session_key=skey)
                            client.track_event("audio_or_text_submitted", "Conversation Analysis", workflow_name="conversation_analysis", session_key=skey)
                            res = client.analyze_conversation_text(cust_map[c_label], text, channel, int(duration))
                            client.track_event("ai_analysis_viewed", "Conversation Analysis", workflow_name="conversation_analysis", session_key=skey)
                            client.track_event("workflow_completed", "Conversation Analysis", workflow_name="conversation_analysis", session_key=skey)
                            _render_analysis_result(res["analysis"])
                        except APIError as exc:
                            client.track_event("workflow_abandoned", "Conversation Analysis", workflow_name="conversation_analysis", session_key=st.session_state.get("pa_session_key"))
                            st.error(exc.message)

    with tab_audio:
        st.caption("Supports `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.webm` up to configured size limit (25 MB default). Requires Hugging Face Whisper download or `OPENAI_API_KEY`.")
        if not customers:
            st.warning("Create a customer first before uploading audio.")
        else:
            c_label = st.selectbox("Customer", list(cust_map.keys()), key="audio_cust")
            uploaded = st.file_uploader("Select Customer Audio Recording", type=["wav", "mp3", "flac", "m4a", "ogg", "webm"])
            if uploaded is not None:
                st.audio(uploaded)
                if st.button("Transcribe with Whisper & Analyze", type="primary"):
                    with st.spinner("Uploading audio, running Whisper STT, and executing AI pipeline..."):
                        try:
                            call = client.create_call(cust_map[c_label], channel="uploaded_audio")
                            transcript = client.transcribe_audio(
                                call["id"],
                                uploaded.name,
                                uploaded.getvalue(),
                                uploaded.type or "audio/wav",
                            )
                            st.success("Transcription complete!")
                            st.write("**Transcript:**", transcript["raw_text"])
                            analysis = client.process_call(call["id"])
                            _render_analysis_result(analysis)
                        except APIError as exc:
                            st.error(exc.message)

    with tab_history:
        f1, f2, f3 = st.columns(3)
        s_filter = f1.selectbox("Filter Sentiment", ["All", "Positive", "Neutral", "Negative"], key="hist_sent")
        search_q = f2.text_input("Search transcript / summary", "", key="hist_search")
        days_opt = f3.selectbox("Period", [30, 60, 90, 365], index=1, format_func=lambda d: f"Last {d} days", key="hist_days")
        convs = client.list_conversations(days=days_opt, sentiment=s_filter, limit=300)
        if search_q:
            q = search_q.lower()
            convs = [c for c in convs if q in (c.get("transcript") or "").lower() or q in (c.get("summary") or "").lower() or q in c["customer_name"].lower()]

        if not convs:
            st.info("No processed conversations match the selected filters.")
        else:
            df = pd.DataFrame(convs)[
                ["date", "customer_name", "sentiment", "emotion", "intent", "complaint_category", "severity", "satisfaction_score", "summary"]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)
            with st.expander("Inspect Individual Conversation"):
                pick = st.selectbox(
                    "Conversation",
                    range(len(convs)),
                    format_func=lambda i: f"{convs[i]['date']} | {convs[i]['customer_name']} | {convs[i]['sentiment']} | {convs[i]['intent']}",
                )
                sel = convs[pick]
                st.write("**Transcript:**", sel.get("transcript") or "N/A")
                st.write("**Summary:**", sel.get("summary") or "N/A")
                st.write("**Pain Points:**", sel.get("pain_points") or [])
                st.caption(f"Escalated: {sel['escalated']} • Resolution Est.: {sel.get('resolution_minutes')} min • Sample Data: {sel['is_sample_data']}")


def _render_analysis_result(analysis: dict[str, Any]) -> None:
    st.success("AI conversation analysis completed and stored in database!")
    sent = analysis.get("sentiment", {})
    emo = analysis.get("emotion", {})
    intent = analysis.get("intent", {})
    esc = analysis.get("escalation", {})
    sat = analysis.get("satisfaction", {})
    res_t = analysis.get("resolution_time", {})

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi("Sentiment", sent.get("label", "N/A"), f"Score {sent.get('score', 0):+.2f}")
    with m2:
        render_kpi("Emotion", str(emo.get("label", "N/A")).title(), f"Confidence {emo.get('confidence', 0):.0%}")
    with m3:
        render_kpi("Customer Intent", str(intent.get("label", "N/A")).replace("_", " ").title(), f"Confidence {intent.get('confidence', 0):.0%}")
    with m4:
        render_kpi("Predicted CSAT", f"{sat.get('predicted_score', 0):.2f} / 5.0", f"Est. {res_t.get('predicted_minutes', 0):.0f} min resolution")

    st.markdown(f"**Concise Summary:** {analysis.get('summary', 'N/A')}")
    if analysis.get("complaint_classification"):
        cc = analysis["complaint_classification"]
        sev = analysis.get("severity", {})
        st.warning(
            f"**Complaint Detected:** {cc['label'].replace('_', ' ').title()} "
            f"(Severity: **{sev.get('label', 'N/A').upper()}**)"
        )
    if analysis.get("pain_points"):
        st.markdown("**Customer Pain Points:** " + " · ".join(f"`{p['theme']}` ({p['evidence']})" for p in analysis["pain_points"]))
    if esc:
        st.write(f"**Escalation Prediction:** `{esc.get('label')}` ({esc.get('probability', 0):.0%})")
    ai_resp = analysis.get("ai_response", {})
    if ai_resp.get("response_text"):
        st.info(f"**Suggested Response ({ai_resp.get('tone', 'neutral')} tone):**\n\n{ai_resp['response_text']}")


# ---------------------------------------------------------------------------
# 4. Customer Segmentation
# ---------------------------------------------------------------------------
def page_segmentation(client: CXApiClient) -> None:
    render_header("Customer Segmentation", "Behavioral clustering across engagement, sentiment, complaints, and lifetime value.")
    seg = client.get_segmentation()
    if not seg.get("customers"):
        st.info(seg.get("note", "No customers available."))
        return

    st.caption(f"**Method:** `{seg['method']}` — {seg['note']}")
    with st.expander("Segmentation Criteria & Methodology"):
        for item in seg.get("criteria", []):
            st.markdown(f"- {item}")

    s_df = pd.DataFrame(seg["segments"])
    st.dataframe(s_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.plotly_chart(segment_scatter_chart(seg["customers"]), use_container_width=True)
    with c2:
        dist_rows = [{"segment": s["segment"], "count": s["customer_count"]} for s in seg["segments"]]
        st.plotly_chart(segmentation_bar_chart(dist_rows), use_container_width=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Frequently Interacting Customers")
        freq_df = pd.DataFrame(seg["frequent_customers"])[["customer_name", "segment", "total_calls", "engagement_score", "avg_sentiment"]]
        st.dataframe(freq_df, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("#### Customers with Negative Interaction Trends")
        neg_list = seg.get("negative_trend_customers", [])
        if neg_list:
            neg_df = pd.DataFrame(neg_list)[["customer_name", "segment", "negative_ratio", "negative_trend", "risk_level"]]
            st.dataframe(neg_df, use_container_width=True, hide_index=True)
        else:
            st.success("No customers currently showing strong negative trends.")


# ---------------------------------------------------------------------------
# 5. Churn Prediction
# ---------------------------------------------------------------------------
def page_churn(client: CXApiClient) -> None:
    render_header("Predictive Churn Analysis", "Explainable customer churn risk classification (Low / Medium / High).")
    risk_filter = st.selectbox("Filter by Risk Category", ["All", "High", "Medium", "Low"])
    data = client.get_churn(risk_level=risk_filter, limit=200)
    customers = data["customers"]
    dist = data["distribution"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("High Risk", str(dist.get("High", 0)), "Probability ≥ 65%")
    with k2:
        render_kpi("Medium Risk", str(dist.get("Medium", 0)), "35% – 64%")
    with k3:
        render_kpi("Low Risk", str(dist.get("Low", 0)), "Probability < 35%")
    with k4:
        render_kpi("Model Source", ", ".join(data.get("model_sources", ["N/A"])), "Active inference engine")

    st.caption(data.get("methodology_note", ""))

    col_chart, col_metrics = st.columns([1.4, 1])
    with col_chart:
        chart_rows = [{"risk_level": k, "count": v} for k, v in dist.items()]
        st.plotly_chart(churn_risk_chart(chart_rows), use_container_width=True)
    with col_metrics:
        vm = data.get("validation_metrics")
        if vm:
            st.markdown("#### Holdout Test Validation Metrics")
            st.caption("Measured on repository synthetic test split (`ml_artifacts/churn_prediction/metrics.json`).")
            st.json(
                {
                    "accuracy": round(vm.get("accuracy", 0), 4),
                    "precision": round(vm.get("precision", 0), 4),
                    "recall": round(vm.get("recall", 0), 4),
                    "f1_score": round(vm.get("f1_score", 0), 4),
                    "roc_auc": round(vm.get("roc_auc", 0), 4),
                }
            )
        else:
            st.warning("No validated ML metrics found — running transparent baseline risk scoring.")

    if not customers:
        st.info("No customers match this risk filter.")
        return

    st.markdown("#### Customer Risk Register")
    rdf = pd.DataFrame(customers)[
        ["customer_name", "account_tier", "risk_level", "churn_probability", "complaint_count", "escalation_count", "avg_satisfaction", "explanation"]
    ]
    rdf["churn_probability"] = (rdf["churn_probability"] * 100).round(1).astype(str) + "%"
    st.dataframe(rdf, use_container_width=True, hide_index=True)

    with st.expander("View Detailed Risk Factors for a Customer"):
        idx = st.selectbox(
            "Customer",
            range(len(customers)),
            format_func=lambda i: f"{customers[i]['customer_name']} — {customers[i]['risk_level']} ({customers[i]['churn_probability']:.0%})",
        )
        c = customers[idx]
        st.markdown(risk_badge(c["risk_level"]) + f" &nbsp; **{c['customer_name']}** ({c['churn_probability']:.1%})", unsafe_allow_html=True)
        st.write(c["explanation"])
        for f in c.get("risk_factors", []):
            st.markdown(f"- **{f['factor']}** (`{f['impact']}` impact): {f['detail']}")


# ---------------------------------------------------------------------------
# 6. Business Insights
# ---------------------------------------------------------------------------
def page_insights(client: CXApiClient) -> None:
    render_header("Business Intelligence & Actionable Insights", "Automated synthesis of complaints, sentiment shifts, pain points, and retention priorities.")
    days = st.selectbox("Analysis Window", [14, 30, 60, 90, 180], index=2, format_func=lambda d: f"Last {d} days")
    insights = client.get_insights(days=days)

    if not insights.get("sufficient_data"):
        st.warning(insights.get("message", "Insufficient data."))
        return

    if insights.get("contains_sample_data"):
        st.info("Note: These insights are derived from records that include synthetic demonstration data.")
    st.caption(insights.get("message", ""))

    st.markdown("#### Key Highlights")
    for h in insights.get("highlights", []):
        cls = "alert" if h["type"] == "alert" else ("warning" if h["type"] == "warning" else "")
        st.markdown(
            f'<div class="insight-card {cls}"><strong>{h["title"]}</strong><br><span style="color:#475569;">{h["detail"]}</span></div>',
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Recurring Customer Complaints")
        if insights.get("recurring_complaints"):
            st.dataframe(pd.DataFrame(insights["recurring_complaints"]), use_container_width=True, hide_index=True)
        else:
            st.info("No complaints recorded in this window.")
    with c2:
        st.markdown("#### Major Customer Pain Points")
        if insights.get("pain_points"):
            st.dataframe(pd.DataFrame(insights["pain_points"]), use_container_width=True, hide_index=True)
        else:
            st.info("No pain point cues detected yet.")

    st.markdown("#### Actionable Recommendations")
    for rec in insights.get("recommendations", []):
        st.markdown(
            f'<div class="insight-card"><strong>[{rec["priority"]} Priority] {rec["area"]}</strong><br>'
            f'{rec["action"]}<br><small style="color:#64748b;">Evidence: {rec["evidence"]}</small></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 7. Analytics
# ---------------------------------------------------------------------------
def page_analytics(client: CXApiClient) -> None:
    render_header("Enterprise Analytics & Forecasting", "Deep-dive operational trends, LSTM complaint volume forecasting, and data export.")
    days = st.selectbox("Time Window", [14, 30, 60, 90, 180, 365], index=2, format_func=lambda d: f"Last {d} days", key="an_days")
    dash = client.get_dashboard(days=days)
    charts = dash["charts"]

    render_sample_banner(dash["meta"].get("sample_customer_count", 0))

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(engagement_trend_chart(charts["engagement_trends"]), use_container_width=True)
    with c2:
        st.plotly_chart(complaint_category_chart(charts["complaint_categories"]), use_container_width=True)

    user = st.session_state.get("user") or {}
    if user.get("role") in {"admin", "manager"}:
        st.markdown("#### 7-Day Complaint Volume Forecast (PyTorch LSTM)")
        try:
            history = client.get_complaint_trend(days=30)
            forecast = client.get_complaint_forecast(forecast_days=7)
            st.plotly_chart(complaint_forecast_chart(history, forecast), use_container_width=True)
        except APIError as exc:
            st.warning(f"LSTM forecast unavailable: {exc.message}")

    convs = client.list_conversations(days=days, limit=500)
    if convs:
        st.markdown("#### Export Analyzed Conversation Data")
        df = pd.DataFrame(convs)
        st.download_button(
            "Download Conversations CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"cx_conversations_{days}d.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# 8. Settings
# ---------------------------------------------------------------------------
def page_settings(client: CXApiClient) -> None:
    render_header("Settings & System Diagnostics", "Manage demonstration data, inspect database status, and review ML model health.")

    status_data = client.get_system_status()
    db_info = status_data["database"]
    counts = status_data["record_counts"]
    stt = status_data["speech_to_text"]

    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi("Database Status", "Connected" if db_info["connected"] else "Error", f"Dialect: {db_info['dialect']}")
    with s2:
        render_kpi("Stored Customers", str(counts["customers"]), f"{counts['sample_customers']} synthetic sample")
    with s3:
        render_kpi("Stored Conversations", str(counts["calls"]), f"Whisper: {stt['model_name']}")

    st.markdown("#### Synthetic Demonstration Dataset")
    st.caption(
        "Loads 20 realistic synthetic enterprise customers and analyzed conversations across varied sentiments, "
        "intents, complaints, and churn-risk profiles. Clearly tagged with `@demo-cx.example` and `is_sample_data: true`."
    )
    user = st.session_state.get("user") or {}
    if user.get("role") in {"admin", "manager"}:
        b1, b2, _ = st.columns([1.2, 1.2, 2])
        if b1.button("Load Sample Dataset", type="primary", use_container_width=True):
            with st.spinner("Generating synthetic customers and running real NLP/ML pipeline..."):
                try:
                    res = client.load_demo_data()
                    st.success(res["message"])
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)
        if b2.button("Clear Sample Dataset", use_container_width=True):
            try:
                res = client.clear_demo_data()
                st.success(res["message"])
                st.rerun()
            except APIError as exc:
                st.error(exc.message)
    else:
        st.info("Admin or Manager role required to load or clear demonstration data.")

    st.markdown("#### Audio & Speech-to-Text Configuration")
    st.json(
        {
            "whisper_model": stt["model_name"],
            "device": stt["device"],
            "openai_api_key_configured": stt["openai_api_key_configured"],
            "max_upload_mb": stt["max_upload_mb"],
            "allowed_extensions": stt["allowed_extensions"],
        }
    )

    st.markdown("#### ML / NLP Model Artifacts & Real Metrics")
    m_rows = []
    for m in status_data["models"]:
        metrics = m.get("metrics") or {}
        m_rows.append(
            {
                "Model": m["model"],
                "Ready": "✅" if m["ready"] else "❌",
                "Type": m["artifact_type"],
                "Accuracy": metrics.get("accuracy"),
                "F1": metrics.get("f1_score"),
                "ROC-AUC": metrics.get("roc_auc"),
                "R²": metrics.get("r2_score"),
            }
        )
    st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Main App Shell
# ---------------------------------------------------------------------------
def main() -> None:
    if not st.session_state.get("access_token"):
        render_login()
        return

    client = get_client()
    user = st.session_state.get("user") or {}

    with st.sidebar:
        st.markdown("### Enterprise CX Platform")
        st.caption(f"Signed in as **{user.get('full_name', 'User')}** ({user.get('role', 'user')})")
        st.divider()
        module = st.radio(
            "Workspace Module",
            ["Customer Intelligence", "Product Analytics"],
            key="active_module",
        )
        st.divider()
        if module == "Customer Intelligence":
            nav = st.radio(
                "Customer Intelligence",
                [
                    "Overview Dashboard",
                    "Customers",
                    "Conversation Analysis",
                    "Customer Segmentation",
                    "Churn Prediction",
                    "Business Insights",
                    "Analytics",
                    "Settings",
                ],
                label_visibility="collapsed",
            )
        else:
            nav = st.radio(
                "Product Analytics",
                [
                    "PA: Overview",
                    "PA: Engagement & Sessions",
                    "PA: Retention & Cohorts",
                    "PA: Feature Adoption",
                    "PA: Funnel Analytics",
                    "PA: Feedback & Insights",
                ],
                label_visibility="collapsed",
            )
        st.divider()
        if st.button("Sign Out", use_container_width=True):
            skey = st.session_state.get("pa_session_key")
            client.track_event("logout", "Auth", session_key=skey)
            if skey:
                client.end_pa_session(skey, status="completed")
            for k in ["access_token", "refresh_token", "user", "pa_session_key", "pa_last_nav"]:
                st.session_state.pop(k, None)
            st.rerun()

    # Track page/feature navigation once per view change (avoids duplicate noise on widget reruns)
    if st.session_state.get("pa_last_nav") != nav:
        st.session_state["pa_last_nav"] = nav
        clean_feat = nav.replace("PA: ", "")
        ev_name = "dashboard_visit" if "Overview" in nav or "Dashboard" in nav else "feature_used"
        client.track_event(ev_name, clean_feat, session_key=st.session_state.get("pa_session_key"))

    try:
        if module == "Product Analytics":
            render_product_analytics(client, nav)
        elif nav == "Overview Dashboard":
            page_overview(client)
        elif nav == "Customers":
            page_customers(client)
        elif nav == "Conversation Analysis":
            page_conversations(client)
        elif nav == "Customer Segmentation":
            page_segmentation(client)
        elif nav == "Churn Prediction":
            page_churn(client)
        elif nav == "Business Insights":
            page_insights(client)
        elif nav == "Analytics":
            page_analytics(client)
        elif nav == "Settings":
            page_settings(client)
    except APIError as exc:
        if exc.status_code == 401:
            st.warning("Your session expired. Please sign in again.")
            st.session_state.pop("access_token", None)
            st.rerun()
        else:
            st.error(f"API Error: {exc.message}")


if __name__ == "__main__":
    main()
