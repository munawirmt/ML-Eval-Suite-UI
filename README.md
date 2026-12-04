# AI/ML Evaluation & Guardrail Workbench (Streamlit UI)

A unified, light-themed Streamlit dashboard that brings together four modular AI/ML evaluation and observability engines into a single interactive test bench:

**Live Demo:** [Launch AI/ML Evaluation Workbench](https://ml-eval-suite-ui-c56jqkzfm8tyqdq27hngul.streamlit.app/)

1. **LLM Hallucination Auditor** (`llm-hallucination-auditor`)
2. **Model Drift & Data Quality Monitor** (`ml-drift-monitor`)
3. **AIOps Log & Anomaly Triage** (`aiops-log-triage`)
4. **Resume-to-JD Evidence Matcher** (`resume-jd-matcher`)

## Setup & Run

Ensure all four sibling project directories exist under the same parent directory (`D:\munawir\`), then run:

```bash
pip install streamlit scikit-learn pandas scipy
streamlit run app.py
```
