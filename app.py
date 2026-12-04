import importlib.util
import json
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_func(rel_path: str, module_name: str, func_name: str):
    file_path = BASE_DIR / rel_path
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, func_name)


audit_response = _load_func("llm-hallucination-auditor/src/auditor.py", "auditor_mod", "audit_response")
monitor_batch = _load_func("ml-drift-monitor/src/monitor.py", "monitor_mod", "monitor_batch")
triage_log = _load_func("aiops-log-triage/src/log_triage.py", "log_triage_mod", "triage_log")
match_resume_to_jd = _load_func("resume-jd-matcher/src/matcher.py", "matcher_mod", "match_resume_to_jd")

st.set_page_config(
    page_title="AI/ML Evaluation & Guardrail Suite",
    page_icon="🛡️",
    layout="wide",
)

# Clean, lightweight custom light-theme styling (soft warm slate & emerald accents)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .stButton > button {
        background-color: #0f766e;
        color: #ffffff;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.25rem;
        font-weight: 600;
    }
    .stButton > button:hover {
        background-color: #115e59;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ AI/ML Evaluation & Guardrail Workbench")
st.caption("Unified lightweight test bench for Hallucination Auditing, Drift Monitoring, AIOps Log Triage, and Resume-JD Evidence Matching.")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Hallucination Auditor",
        "2. ML Drift Monitor",
        "3. AIOps Log Triage",
        "4. Resume-JD Matcher",
    ]
)

# ---------------------------------------------------------
# TAB 1: LLM Hallucination Guardrail Evaluator
# ---------------------------------------------------------
with tab1:
    st.subheader("LLM Hallucination Guardrail Evaluator")
    col1, col2 = st.columns(2)
    with col1:
        context = st.text_area(
            "Source Context (Ground Truth)",
            value="Refund requests must be submitted within 14 days of purchase to receive a full refund.",
            height=130,
        )
    with col2:
        ai_response = st.text_area(
            "AI Generated Response",
            value="You can ask for a full refund anytime within 30 days of buying the product.",
            height=130,
        )

    if st.button("Audit Response", key="btn_audit"):
        res = audit_response(context, ai_response)
        m1, m2 = st.columns(2)
        m1.metric("Status", res["status"])
        m2.metric("Trust Score", res["trust_score"])
        if res["status"] == "GROUNDED":
            st.success(res["reason"])
        else:
            st.error(res["reason"])
        st.json(res)

# ---------------------------------------------------------
# TAB 2: Model Drift & Data Quality Monitor
# ---------------------------------------------------------
with tab2:
    st.subheader("Model Drift & Data Quality Monitor")
    ref_path = BASE_DIR / "ml-drift-monitor" / "data" / "reference.json"
    default_ref = (
        ref_path.read_text(encoding="utf-8")
        if ref_path.exists()
        else '[{"amount": 120.0, "credit_score": 710}, {"amount": 150.0, "credit_score": 725}]'
    )
    default_batch = json.dumps(
        [
            {"amount": 4800.0, "credit_score": 490},
            {"amount": 5200.0, "credit_score": 510},
            {"amount": 4500.0, "credit_score": 480},
        ],
        indent=2,
    )

    c1, c2 = st.columns(2)
    with c1:
        ref_json = st.text_area("Reference Dataset (JSON)", value=default_ref, height=200)
    with c2:
        batch_json = st.text_area("Incoming Batch (JSON)", value=default_batch, height=200)

    if st.button("Check Batch Health", key="btn_drift"):
        try:
            ref_data = json.loads(ref_json)
            batch_data = json.loads(batch_json)
            res = monitor_batch(ref_data, batch_data)
            m1, m2 = st.columns(2)
            m1.metric("Batch Status", res["status"])
            m2.metric("Drifted Features", len(res["drifted_features"]))
            if res["status"] == "HEALTHY":
                st.success("Incoming batch matches reference distribution.")
            else:
                st.warning(f"Alert triggered: {res['status']}")
            st.json(res)
        except json.JSONDecodeError as err:
            st.error(f"Invalid JSON input: {err}")

# ---------------------------------------------------------
# TAB 3: AIOps Log & Error Anomaly Triage
# ---------------------------------------------------------
with tab3:
    st.subheader("AIOps Log & Error Anomaly Triage")
    rb_path = BASE_DIR / "aiops-log-triage" / "data" / "runbooks.json"
    runbooks = json.loads(rb_path.read_text(encoding="utf-8")) if rb_path.exists() else []

    log_line = st.text_input(
        "Raw Server Log Line",
        value="2026-12-04 10:02:45 ERROR [auth-service] ConnectionError: Redis timeout validating session token port 6379",
    )

    if st.button("Triage Log", key="btn_log"):
        res = triage_log(log_line, runbooks)
        m1, m2, m3 = st.columns(3)
        m1.metric("Status", res["status"])
        m2.metric("Matched Incident", res["incident_id"] or "None")
        m3.metric("Confidence", res["confidence"])
        st.info(f"**Remediation:** {res['remediation']}")
        st.json(res)

# ---------------------------------------------------------
# TAB 4: Smart Resume-to-JD Evidence Matcher
# ---------------------------------------------------------
with tab4:
    st.subheader("Smart Resume-to-JD Skill Gap & Evidence Matcher")
    c1, c2 = st.columns(2)
    with c1:
        resume_txt = st.text_area(
            "Candidate Resume Text",
            value="Trained machine learning classification models using scikit-learn and pandas. Built REST APIs with FastAPI and tested using pytest.",
            height=150,
        )
    with c2:
        reqs_txt = st.text_area(
            "JD Requirements (One per line)",
            value="Develop ML models with scikit-learn and pandas\nBuild REST APIs using FastAPI\nManage Kubernetes clusters with Terraform",
            height=150,
        )

    if st.button("Match Evidence", key="btn_match"):
        reqs_list = [line.strip() for line in reqs_txt.splitlines() if line.strip()]
        res = match_resume_to_jd(resume_txt, reqs_list)
        m1, m2, m3 = st.columns(3)
        m1.metric("Match Rate", f"{int(res['match_rate'] * 100)}%")
        m2.metric("Matched", res["matched_count"])
        m3.metric("Missing Evidence", res["missing_count"])

        for item in res["results"]:
            if item["status"] == "MATCHED":
                st.success(f"**[MATCHED]** {item['requirement']} — *Evidence:* \"{item['evidence_sentence']}\"")
            else:
                st.error(f"**[MISSING_EVIDENCE]** {item['requirement']}")