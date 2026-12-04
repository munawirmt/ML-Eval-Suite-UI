from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SIMILARITY_THRESHOLD = 0.25
ERROR_KEYWORDS = ("error", "critical", "exception", "timeout", "failed", "fatal", "500", "503", "429")


def triage_log(log_line: str, runbooks: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Classify a raw log line into NORMAL, KNOWN_INCIDENT, UNKNOWN_ANOMALY, or INVALID,
    and attach grounded remediation steps when a known runbook matches.
    """
    if not log_line or not log_line.strip():
        return {
            "status": "INVALID",
            "incident_id": None,
            "severity": None,
            "confidence": 0.0,
            "remediation": "Log line cannot be empty.",
        }

    cleaned = log_line.strip()
    lowered = cleaned.lower()

    # 1. Filter out healthy / normal logs
    is_error_signal = any(keyword in lowered for keyword in ERROR_KEYWORDS)
    if not is_error_signal:
        return {
            "status": "NORMAL",
            "incident_id": None,
            "severity": "INFO",
            "confidence": 1.0,
            "remediation": "No action required. Healthy log entry.",
        }

    if not runbooks:
        return {
            "status": "UNKNOWN_ANOMALY",
            "incident_id": None,
            "severity": "HIGH",
            "confidence": 0.0,
            "remediation": "Escalate to on-call engineer. No runbooks configured.",
        }

    # 2. Match error log against known runbook patterns using TF-IDF cosine similarity
    corpus = [f"{rb['service']} {rb['pattern']}" for rb in runbooks]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [cleaned])

    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    best_idx = int(similarities.argmax())
    best_score = round(float(similarities[best_idx]), 2)

    if best_score < SIMILARITY_THRESHOLD:
        return {
            "status": "UNKNOWN_ANOMALY",
            "incident_id": None,
            "severity": "HIGH",
            "confidence": best_score,
            "remediation": "Unrecognized error pattern. Escalate to on-call engineer.",
        }

    matched = runbooks[best_idx]
    return {
        "status": "KNOWN_INCIDENT",
        "incident_id": matched["incident_id"],
        "service": matched["service"],
        "severity": matched["severity"],
        "confidence": best_score,
        "remediation": matched["remediation"],
    }