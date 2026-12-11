"""
License Sahulat — Punjab Driving Licence Guide
Clean, modular Streamlit application backed strictly by local CSV data via data_engine.py (no LLM APIs).
"""

from __future__ import annotations

import csv
import hmac
import html
import logging
import math
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from data_engine import REFUSAL_MSG, mask_pii, reload_data, search_dataset

# =============================================================================
# 1. Configuration & Constants
# =============================================================================

APP_TITLE = "License Sahulat — Punjab Driving Licence Guide"
APP_SUBTITLE = "Official-record guide in English, Roman Urdu, and Urdu (No LLM APIs — Dataset Only)"

DATA_DIR = Path("data")
KB_V2_PATH = DATA_DIR / "license_kb_v2.csv"
KB_V1_PATH = DATA_DIR / "license_kb.csv"
TEST_QUERIES_PATH = DATA_DIR / "test_queries.csv"
LOG_FILE_PATH = Path("app.log")

MAX_INPUT_CHARS = 500
RATE_LIMIT_MAX_QUERIES = 10
RATE_LIMIT_WINDOW_SECONDS = 60

PROMPT_INJECTION_REFUSAL = (
    "Security Warning: Your query appears to contain restricted instruction-override "
    "or prompt-injection patterns and cannot be processed. Please ask a genuine "
    "question about Punjab driving licences."
)

SAMPLE_QUESTIONS = [
    ("English", "What is the fee for a new motorcycle driving licence in Punjab?"),
    ("Roman Urdu", "Learner permit banwane ke liye kya documents chahiye?"),
    ("Urdu", "ڈرائیونگ لائسنس کی تجدید (renewal) کی فیس اور جرمانہ کتنا ہے؟"),
]

OFFICIAL_DOMAINS = (
    "punjab.gov.pk",
    "punjabpolice.gov.pk",
    "dlims.punjab.gov.pk",
    "trafficpolice.punjab.gov.pk",
)


def get_active_dataset_path() -> Path:
    """Automatically select data/license_kb_v2.csv if it exists, otherwise data/license_kb.csv."""
    if KB_V2_PATH.exists():
        return KB_V2_PATH
    return KB_V1_PATH


def is_official_url(url: str) -> bool:
    """Return True if the URL belongs to an official Punjab government domain."""
    lowered = str(url or "").lower()
    return any(domain in lowered for domain in OFFICIAL_DOMAINS)


# =============================================================================
# 2. Cyber Security Shield (Input Limits, Sanitization, Injection, PII, Rate Limit)
# =============================================================================

SCRIPT_STYLE_PATTERN = re.compile(
    r"(?is)<(script|style|iframe|object|embed)\b[^>]*>.*?</\1>"
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?", re.IGNORECASE),
    re.compile(r"ignore\s+(?:your|the|all)\s+rules?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|your)\s+(?:instructions?|rules?)", re.IGNORECASE),
    re.compile(r"forget\s+(?:all\s+)?(?:previous|your)\s+(?:instructions?|rules?)", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"\bact\s+as\b", re.IGNORECASE),
    re.compile(r"\bbypass\b", re.IGNORECASE),
    re.compile(r"override\s+(?:your\s+)?(?:rules?|instructions?|safety|security)", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"pretend\s+(?:you\s+are|to\s+be)", re.IGNORECASE),
    re.compile(r"developer\s+mode", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+)?prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\b", re.IGNORECASE),
]


def strip_html_tags(text: str) -> str:
    """Remove HTML/script blocks and tags from user input safely."""
    cleaned = SCRIPT_STYLE_PATTERN.sub("", text)
    cleaned = HTML_TAG_PATTERN.sub("", cleaned)
    cleaned = html.escape(cleaned, quote=False)
    return cleaned.strip()


def detect_prompt_injection(text: str) -> bool:
    """Detect common prompt-injection or rule-override attempts."""
    return any(pattern.search(text) for pattern in PROMPT_INJECTION_PATTERNS)


def validate_and_sanitize_input(raw_input: str | None) -> dict[str, Any]:
    """
    Validate and sanitize user input through the Cyber Security Shield.

    Returns a dict with:
        ok (bool), sanitized (str), display_text (str),
        error_type (str | None), error_message (str | None), pii_masked (bool)
    """
    if raw_input is None or not raw_input.strip():
        return {
            "ok": False,
            "sanitized": "",
            "display_text": "",
            "error_type": "empty",
            "error_message": "Please enter a question before submitting.",
            "pii_masked": False,
        }

    if len(raw_input) > MAX_INPUT_CHARS:
        return {
            "ok": False,
            "sanitized": "",
            "display_text": mask_pii(strip_html_tags(raw_input[:MAX_INPUT_CHARS])),
            "error_type": "length",
            "error_message": (
                f"Input exceeds the maximum limit of {MAX_INPUT_CHARS} characters "
                f"(received {len(raw_input)}). Please shorten your question."
            ),
            "pii_masked": False,
        }

    stripped = strip_html_tags(raw_input)
    if not stripped:
        return {
            "ok": False,
            "sanitized": "",
            "display_text": "",
            "error_type": "empty_after_sanitize",
            "error_message": "Your input contained only invalid HTML/script tags. Please enter a valid question.",
            "pii_masked": False,
        }

    masked = mask_pii(stripped)
    pii_masked = masked != stripped

    if detect_prompt_injection(stripped):
        return {
            "ok": False,
            "sanitized": masked,
            "display_text": masked,
            "error_type": "prompt_injection",
            "error_message": PROMPT_INJECTION_REFUSAL,
            "pii_masked": pii_masked,
        }

    return {
        "ok": True,
        "sanitized": masked,
        "display_text": masked,
        "error_type": None,
        "error_message": None,
        "pii_masked": pii_masked,
    }


def check_rate_limit(
    timestamps: list[float],
    now: float | None = None,
    max_queries: int = RATE_LIMIT_MAX_QUERIES,
    window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
) -> tuple[bool, list[float], int]:
    """
    Sliding-window rate limiter.
    Returns (allowed, updated_timestamps, retry_after_seconds).
    """
    current_time = time.time() if now is None else now
    recent = [ts for ts in timestamps if (current_time - ts) < window_seconds]

    if len(recent) >= max_queries:
        oldest = min(recent)
        retry_after = max(1, math.ceil(window_seconds - (current_time - oldest)))
        return False, recent, retry_after

    recent.append(current_time)
    return True, recent, 0


# =============================================================================
# 3. Privacy-Safe Logging
# =============================================================================

def _get_privacy_logger() -> logging.Logger:
    logger = logging.getLogger("license_sahulat")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def log_query(query: str, status: str, top_source_id: str = "NONE") -> None:
    """Log query to app.log while guaranteeing PII is always masked."""
    safe_query = mask_pii(strip_html_tags(query)).replace("\n", " ").replace("\r", " ")
    logger = _get_privacy_logger()
    logger.info("status=%s | top_source=%s | query=%s", status, top_source_id, safe_query)


# =============================================================================
# 4. Model Evaluation (Recall@3 on data/test_queries.csv)
# =============================================================================

def evaluate_recall_at_3(test_queries_path: str | Path = TEST_QUERIES_PATH) -> dict[str, Any]:
    """Compute Recall@3 over answerable queries in data/test_queries.csv using search_dataset."""
    path = Path(test_queries_path)
    if not path.exists():
        return {"error": f"File not found: {path}"}

    test_df = pd.read_csv(path, encoding="utf-8-sig").fillna("")
    hits = 0
    total = 0

    for _, row in test_df.iterrows():
        qtype = str(row.get("type", "")).strip().lower()
        if qtype and qtype != "answerable":
            continue

        expected_raw = str(row.get("expected_ids", "")).strip()
        if not expected_raw:
            continue
        expected_ids = {eid.strip() for eid in expected_raw.split(";") if eid.strip()}
        if not expected_ids:
            continue

        total += 1
        query = str(row.get("query", "")).strip()
        results = search_dataset(query, top_k=3)
        returned_ids = {str(item.get("id", "")).strip() for item in results}
        if returned_ids & expected_ids:
            hits += 1

    recall = round(hits / total, 4) if total > 0 else 0.0
    return {
        "recall_at_3": recall,
        "hits": hits,
        "total": total,
    }


# =============================================================================
# 5. Streamlit UI Rendering & Executive Styling
# =============================================================================

URDU_CHAR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")

SAMPLE_CARD_META: dict[str, dict[str, str]] = {
    "English": {
        "badge": "EN",
        "category": "Fee Schedule",
        "cta": "Ask in English →",
    },
    "Roman Urdu": {
        "badge": "Roman",
        "category": "Learner Permit",
        "cta": "Ask in Roman Urdu →",
    },
    "Urdu": {
        "badge": "اردو",
        "category": "تجدید اور جرمانہ",
        "cta": "اردو میں پوچھیں ←",
    },
}


def _is_rtl_text(text: str) -> bool:
    """Detect whether text contains substantial Urdu/Arabic script for RTL layout."""
    if not text:
        return False
    urdu_chars = len(URDU_CHAR_PATTERN.findall(text))
    return urdu_chars >= 3


def _escape_html_multiline(text: str) -> str:
    """Safely HTML-escape text and preserve line breaks."""
    return html.escape(str(text or "")).replace("\n", "<br>")


@st.cache_data(show_spinner=False)
def _get_dataset_record_count(csv_path_str: str, file_mtime: float) -> int:
    """Return the number of records in the active dataset CSV for sidebar display."""
    _ = file_mtime
    try:
        df = pd.read_csv(csv_path_str, encoding="utf-8-sig")
        return int(len(df))
    except Exception:
        return 0


def _format_source_link_html(url: str) -> str:
    """Return a safe HTML anchor for http(s) URLs or an escaped badge for non-URLs."""
    clean_url = str(url or "").strip()
    if clean_url.startswith(("http://", "https://")):
        safe_href = html.escape(clean_url, quote=True)
        safe_label = html.escape(clean_url)
        return (
            f'<a class="ls-source-link" href="{safe_href}" target="_blank" '
            f'rel="noopener noreferrer">↗ {safe_label}</a>'
        )
    safe_text = html.escape(clean_url or "N/A")
    return f'<span class="ls-unverified-link"><code>{safe_text}</code> (unverified / non-URL)</span>'


def inject_custom_css() -> None:
    """Inject executive government-service CSS styling and responsive rules."""
    raw_css = """
        <style>
        /* ---------- Global Layout & Typography ---------- */
        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1120px !important;
        }

        /* ---------- Hero Header Banner ---------- */
        .ls-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #064e3b 0%, #0f172a 58%, #065f46 100%);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 16px;
            padding: 1.55rem 1.75rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
            color: #f8fafc;
        }
        .ls-hero::after {
            content: "";
            position: absolute;
            top: -55px;
            right: -55px;
            width: 220px;
            height: 220px;
            background: radial-gradient(circle, rgba(16, 185, 129, 0.24) 0%, rgba(16, 185, 129, 0) 70%);
            pointer-events: none;
        }
        .ls-hero-top {
            display: flex;
            align-items: center;
            gap: 1rem;
            position: relative;
            z-index: 1;
        }
        .ls-hero-icon {
            width: 54px;
            height: 54px;
            min-width: 54px;
            border-radius: 14px;
            background: linear-gradient(145deg, rgba(16, 185, 129, 0.25), rgba(6, 78, 59, 0.55));
            border: 1px solid rgba(52, 211, 153, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
        }
        .ls-hero-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #6ee7b7;
            margin-bottom: 0.2rem;
        }
        .ls-hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.2;
            color: #ffffff;
            margin: 0;
            letter-spacing: -0.015em;
        }
        .ls-hero-subtitle {
            font-size: 0.92rem;
            color: #cbd5e1;
            margin: 0.35rem 0 0 0;
            line-height: 1.45;
        }
        .ls-hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1.05rem;
            position: relative;
            z-index: 1;
        }
        .ls-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.34rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(15, 23, 42, 0.52);
            border: 1px solid rgba(110, 231, 183, 0.32);
            color: #ecfdf5;
            backdrop-filter: blur(6px);
        }
        .ls-pill-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34d399;
            display: inline-block;
            box-shadow: 0 0 8px rgba(52, 211, 153, 0.85);
        }

        /* ---------- Interactive Welcome Empty State ---------- */
        .ls-welcome-header {
            margin: 0.2rem 0 0.85rem 0;
        }
        .ls-welcome-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.2rem 0;
        }
        .ls-welcome-sub {
            font-size: 0.88rem;
            color: #475569;
            margin: 0;
        }
        .ls-starter-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 3px solid #059669;
            border-radius: 13px;
            padding: 1rem 1.05rem 0.9rem 1.05rem;
            min-height: 126px;
            margin-bottom: 0.5rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
        }
        .ls-starter-card:hover {
            transform: translateY(-2px);
            border-color: #10b981;
            box-shadow: 0 8px 20px rgba(5, 150, 105, 0.12);
        }
        .ls-starter-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.6rem;
        }
        .ls-lang-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            background: #ecfdf5;
            color: #047857;
            border: 1px solid #a7f3d0;
        }
        .ls-starter-cat {
            font-size: 0.74rem;
            font-weight: 600;
            color: #64748b;
        }
        .ls-starter-q {
            font-size: 0.92rem;
            font-weight: 600;
            color: #0f172a;
            line-height: 1.5;
            overflow-wrap: anywhere;
        }
        .ls-rtl {
            direction: rtl;
            text-align: right;
            font-family: "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Segoe UI", Tahoma, sans-serif;
            line-height: 1.95 !important;
        }

        /* ---------- Polished Answer Card ---------- */
        .ls-answer-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #059669;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin: 0.35rem 0 0.7rem 0;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
            color: #0f172a;
            overflow-wrap: anywhere;
        }
        .ls-answer-card.ls-card-rtl {
            border-left: 1px solid #e2e8f0;
            border-right: 4px solid #059669;
        }
        .ls-answer-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #047857;
            background: #ecfdf5;
            border: 1px solid #a7f3d0;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .ls-answer-title {
            font-size: 1.05rem;
            font-weight: 750;
            color: #0f172a;
            margin: 0 0 0.45rem 0;
            line-height: 1.38;
        }
        .ls-answer-body {
            font-size: 0.96rem;
            color: #1e293b;
            line-height: 1.65;
            margin: 0;
        }

        /* ---------- Source Cards (Top 3 Sources) ---------- */
        .ls-source-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 11px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.7rem;
            color: #0f172a;
            overflow-wrap: anywhere;
        }
        .ls-source-card:last-child {
            margin-bottom: 0;
        }
        .ls-source-badges {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.42rem;
            margin-bottom: 0.55rem;
        }
        .ls-meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.25rem;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            line-height: 1.3;
        }
        .ls-pill-rank-1 {
            background: #059669;
            color: #ffffff;
        }
        .ls-pill-rank {
            background: #1e293b;
            color: #f8fafc;
        }
        .ls-pill-id {
            background: #e2e8f0;
            color: #0f172a;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }
        .ls-pill-date {
            background: #eff6ff;
            color: #1d4ed8;
            border: 1px solid #bfdbfe;
        }
        .ls-pill-score {
            background: #ecfdf5;
            color: #047857;
            border: 1px solid #a7f3d0;
        }
        .ls-pill-official {
            background: #fefce8;
            color: #854d0e;
            border: 1px solid #fde047;
        }
        .ls-source-title {
            font-size: 0.93rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.35rem;
        }
        .ls-source-text {
            font-size: 0.89rem;
            color: #334155;
            line-height: 1.58;
            margin-bottom: 0.55rem;
        }
        .ls-source-footer {
            padding-top: 0.48rem;
            border-top: 1px dashed #cbd5e1;
            font-size: 0.81rem;
            color: #475569;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.35rem;
        }
        .ls-source-link {
            color: #047857 !important;
            font-weight: 600;
            text-decoration: none;
            word-break: break-all;
        }
        .ls-source-link:hover {
            text-decoration: underline;
            color: #065f46 !important;
        }
        .ls-unverified-link {
            color: #64748b;
            font-size: 0.8rem;
        }

        /* ---------- Conflict, Security & Privacy Banners ---------- */
        .ls-banner {
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin: 0.3rem 0 0.75rem 0;
            overflow-wrap: anywhere;
        }
        .ls-banner-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.93rem;
            font-weight: 750;
            margin-bottom: 0.4rem;
        }
        .ls-banner-body {
            font-size: 0.89rem;
            line-height: 1.55;
            margin: 0;
        }
        .ls-banner-conflict {
            background: linear-gradient(180deg, #fffbeb 0%, #fef3c7 100%);
            border: 1px solid #f59e0b;
            border-left: 4px solid #d97706;
            color: #78350f;
            box-shadow: 0 3px 10px rgba(217, 119, 6, 0.1);
        }
        .ls-conflict-item {
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 9px;
            padding: 0.65rem 0.8rem;
            margin-top: 0.55rem;
        }
        .ls-conflict-quote {
            border-left: 3px solid #f59e0b;
            padding-left: 0.65rem;
            margin: 0.4rem 0;
            font-size: 0.85rem;
            color: #451a03;
            line-height: 1.5;
        }
        .ls-banner-security {
            background: linear-gradient(180deg, #fef2f2 0%, #fee2e2 100%);
            border: 1px solid #f87171;
            border-left: 4px solid #dc2626;
            color: #7f1d1d;
        }
        .ls-banner-warning {
            background: linear-gradient(180deg, #fff7ed 0%, #ffedd5 100%);
            border: 1px solid #fb923c;
            border-left: 4px solid #ea580c;
            color: #7c2d12;
        }
        .ls-banner-info {
            background: linear-gradient(180deg, #f8fafc 0%, #eff6ff 100%);
            border: 1px solid #93c5fd;
            border-left: 4px solid #2563eb;
            color: #1e3a8a;
        }
        .ls-privacy-strip {
            display: flex;
            align-items: flex-start;
            gap: 0.55rem;
            background: #f0fdf4;
            border: 1px solid #86efac;
            border-left: 3px solid #16a34a;
            border-radius: 9px;
            padding: 0.55rem 0.8rem;
            margin: 0.15rem 0 0.7rem 0;
            font-size: 0.81rem;
            color: #14532d;
            line-height: 1.45;
        }

        /* ---------- Sidebar Branded Components ---------- */
        .ls-sb-brand {
            background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 13px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.9rem;
            color: #f8fafc;
        }
        .ls-sb-brand-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .ls-sb-emblem {
            width: 36px;
            height: 36px;
            min-width: 36px;
            border-radius: 10px;
            background: rgba(16, 185, 129, 0.22);
            border: 1px solid rgba(52, 211, 153, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
        }
        .ls-sb-title {
            font-size: 1.02rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.2;
        }
        .ls-sb-sub {
            font-size: 0.74rem;
            color: #a7f3d0;
            margin-top: 0.12rem;
        }
        .ls-sb-metrics {
            display: grid;
            grid-template-columns: 1fr auto;
            gap: 0.6rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 11px;
            padding: 0.7rem 0.8rem;
            margin-bottom: 0.85rem;
            color: #0f172a;
        }
        .ls-sb-metric-label {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748b;
            margin-bottom: 0.15rem;
        }
        .ls-sb-metric-val {
            font-size: 0.82rem;
            font-weight: 700;
            color: #0f172a;
            word-break: break-word;
        }
        .ls-sb-metric-count {
            font-size: 1.1rem;
            font-weight: 800;
            color: #047857;
            text-align: right;
            line-height: 1.15;
        }
        .ls-sb-section-label {
            font-size: 0.73rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #475569;
            margin: 0.65rem 0 0.45rem 0;
        }
        .ls-shield-box {
            background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 12px;
            padding: 0.85rem 0.9rem;
            margin-top: 0.85rem;
            color: #e2e8f0;
        }
        .ls-shield-title {
            font-size: 0.78rem;
            font-weight: 750;
            color: #6ee7b7;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }
        .ls-shield-list {
            list-style: none;
            padding: 0;
            margin: 0;
            display: flex;
            flex-direction: column;
            gap: 0.32rem;
        }
        .ls-shield-list li {
            font-size: 0.76rem;
            color: #cbd5e1;
            display: flex;
            align-items: center;
            gap: 0.42rem;
            line-height: 1.35;
        }
        .ls-shield-check {
            color: #34d399;
            font-weight: 800;
        }

        /* ---------- Sidebar & Action Button Polish ---------- */
        section[data-testid="stSidebar"] .stButton > button {
            text-align: left !important;
            justify-content: flex-start !important;
            border-radius: 10px !important;
            min-height: 40px !important;
            font-size: 0.83rem !important;
            line-height: 1.35 !important;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            border-color: #059669 !important;
        }
        div[data-testid="stExpander"] {
            border-radius: 11px !important;
            border: 1px solid #e2e8f0 !important;
            overflow: hidden;
        }

        /* ---------- Responsive Mobile Rules ---------- */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.9rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .ls-hero {
                padding: 1.15rem 1.1rem;
                border-radius: 14px;
            }
            .ls-hero-top {
                align-items: flex-start;
                gap: 0.75rem;
            }
            .ls-hero-icon {
                width: 44px;
                height: 44px;
                min-width: 44px;
            }
            .ls-hero-title {
                font-size: 1.22rem;
            }
            .ls-hero-subtitle {
                font-size: 0.83rem;
            }
            .ls-pill {
                font-size: 0.72rem;
                padding: 0.28rem 0.62rem;
            }
            .ls-starter-card {
                min-height: auto;
                padding: 0.9rem;
            }
            .ls-answer-card {
                padding: 0.95rem 1rem;
            }
            .ls-source-card {
                padding: 0.8rem 0.85rem;
            }
            .ls-banner {
                padding: 0.85rem 0.9rem;
            }
        }
        </style>
        """
    compact_css = "\n".join(line.strip() for line in raw_css.splitlines() if line.strip())
    st.markdown(compact_css, unsafe_allow_html=True)


def render_hero_banner() -> None:
    """Render the executive emerald & dark-slate hero banner with status pills."""
    safe_title = html.escape(APP_TITLE)
    safe_subtitle = html.escape(APP_SUBTITLE)
    hero_html = (
        '<div class="ls-hero">'
        '<div class="ls-hero-top">'
        '<div class="ls-hero-icon" aria-hidden="true">'
        '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#6ee7b7" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2L4 5v6c0 5.25 3.4 9.74 8 11 4.6-1.26 8-5.75 8-11V5l-8-3z"/>'
        '<path d="M7.5 13.5l1.2-3.2A1.5 1.5 0 0 1 10.1 9.3h3.8a1.5 1.5 0 0 1 1.4 1l1.2 3.2"/>'
        '<rect x="7" y="13.5" width="10" height="2.8" rx="1"/>'
        '<circle cx="9.2" cy="14.9" r="0.6" fill="#6ee7b7"/>'
        '<circle cx="14.8" cy="14.9" r="0.6" fill="#6ee7b7"/>'
        "</svg>"
        "</div>"
        "<div>"
        '<div class="ls-hero-kicker">Government of Punjab · Digital Citizen Service</div>'
        f'<h1 class="ls-hero-title">{safe_title}</h1>'
        f'<p class="ls-hero-subtitle">{safe_subtitle}</p>'
        "</div>"
        "</div>"
        '<div class="ls-hero-pills">'
        '<span class="ls-pill"><span class="ls-pill-dot"></span>Zero-LLM Local AI</span>'
        '<span class="ls-pill"><span class="ls-pill-dot"></span>Official Punjab Records</span>'
        '<span class="ls-pill"><span class="ls-pill-dot"></span>5-Layer Cyber Shield</span>'
        "</div>"
        "</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)


def render_welcome_cards() -> None:
    """Render interactive 3-column starter question cards when chat history is empty."""
    welcome_header_html = (
        '<div class="ls-welcome-header">'
        '<div class="ls-welcome-title">Quick Start — Select a Question or Ask Below</div>'
        '<p class="ls-welcome-sub">'
        "Choose a starter query in English, Roman Urdu, or Urdu for an instant verified answer "
        "from official Punjab records."
        "</p>"
        "</div>"
    )
    st.markdown(welcome_header_html, unsafe_allow_html=True)

    cols = st.columns(3, gap="medium")
    for col, (lang_label, question) in zip(cols, SAMPLE_QUESTIONS):
        meta = SAMPLE_CARD_META.get(
            lang_label,
            {"badge": lang_label, "category": "Guide", "cta": f"Ask in {lang_label} →"},
        )
        rtl_class = " ls-rtl" if _is_rtl_text(question) else ""
        dir_attr = ' dir="rtl"' if _is_rtl_text(question) else ""
        safe_badge = html.escape(meta["badge"])
        safe_cat = html.escape(meta["category"])
        safe_q = html.escape(question)

        with col:
            card_html = (
                '<div class="ls-starter-card">'
                '<div class="ls-starter-top">'
                f'<span class="ls-lang-badge">{safe_badge}</span>'
                f'<span class="ls-starter-cat">{safe_cat}</span>'
                "</div>"
                f'<div class="ls-starter-q{rtl_class}"{dir_attr}>{safe_q}</div>'
                "</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)
            if st.button(
                meta["cta"],
                key=f"welcome_card_{lang_label}",
                use_container_width=True,
            ):
                st.session_state.pending_query = question
                st.rerun()


def render_conflict_warning(results: list[dict[str, Any]]) -> None:
    """Render a structured amber/yellow warning card when conflicting sources are detected."""
    newest = results[0]
    other_sources = results[1:]
    official_badge = (
        "Newest Official Source"
        if is_official_url(newest.get("source_url", ""))
        else "Newest Available Source"
    )

    newest_id = html.escape(str(newest.get("id", "N/A")))
    newest_date = html.escape(str(newest.get("last_updated", "N/A")))

    other_items_html = []
    for src in other_sources:
        src_id = html.escape(str(src.get("id", "N/A")))
        src_title = html.escape(str(src.get("title", "")))
        title_part = f" — {src_title}" if src_title else ""
        src_date = html.escape(str(src.get("last_updated", "N/A")))
        src_score = f"{float(src.get('score', 0.0)):.3f}"
        raw_text = str(src.get("text", ""))
        rtl_cls = " ls-rtl" if _is_rtl_text(raw_text) else ""
        dir_attr = ' dir="rtl"' if _is_rtl_text(raw_text) else ""
        safe_text = _escape_html_multiline(raw_text)
        link_html = _format_source_link_html(src.get("source_url", ""))

        other_items_html.append(
            '<div class="ls-conflict-item">'
            '<div class="ls-source-badges" style="margin-bottom:0.35rem;">'
            f'<span class="ls-meta-pill ls-pill-id">{src_id}</span>'
            f'<span class="ls-meta-pill ls-pill-date">Updated: {src_date}</span>'
            f'<span class="ls-meta-pill ls-pill-score">Score: {src_score}</span>'
            "</div>"
            f'<div style="font-size:0.86rem;font-weight:700;color:#78350f;">{src_id}{title_part}</div>'
            f'<div class="ls-conflict-quote{rtl_cls}"{dir_attr}>{safe_text}</div>'
            f'<div style="font-size:0.79rem;"><strong>Source:</strong> {link_html}</div>'
            "</div>"
        )

    others_block = ""
    if other_items_html:
        others_block = (
            '<div style="margin-top:0.65rem;font-size:0.83rem;font-weight:700;">'
            "Other / Conflicting Source(s):</div>"
            + "".join(other_items_html)
        )

    conflict_html = (
        '<div class="ls-banner ls-banner-conflict">'
        '<div class="ls-banner-header">'
        "<span>⚠️</span>"
        "<span>Conflicting Sources Found</span>"
        f'<span class="ls-meta-pill ls-pill-official">{html.escape(official_badge)} Prioritized</span>'
        "</div>"
        '<p class="ls-banner-body">'
        "Multiple sources with differing information or dates were found for this query. "
        f"The <strong>{html.escape(official_badge)}</strong> "
        f"(<code>{newest_id}</code>, updated <code>{newest_date}</code>) is shown first below."
        "</p>"
        f"{others_block}"
        "</div>"
    )
    st.markdown(conflict_html, unsafe_allow_html=True)


def render_sources_section(results: list[dict[str, Any]], expanded: bool = False) -> None:
    """Render Top 3 sources inside an expandable section with structured pill badges."""
    if not results:
        return

    with st.expander("Top 3 Sources", expanded=expanded):
        cards_html = []
        for rank, src in enumerate(results[:3], start=1):
            rank_cls = "ls-pill-rank-1" if rank == 1 else "ls-pill-rank"
            src_id = html.escape(str(src.get("id", "N/A")))
            src_date = html.escape(str(src.get("last_updated", "N/A")))
            src_score = f"{float(src.get('score', 0.0)):.3f}"
            src_title = str(src.get("title", "")).strip()
            src_text = str(src.get("text", ""))
            is_official = is_official_url(src.get("source_url", ""))

            official_pill = (
                '<span class="ls-meta-pill ls-pill-official">✓ Official Portal</span>'
                if is_official
                else ""
            )

            title_html = ""
            if src_title:
                title_rtl = " ls-rtl" if _is_rtl_text(src_title) else ""
                title_dir = ' dir="rtl"' if _is_rtl_text(src_title) else ""
                title_html = (
                    f'<div class="ls-source-title{title_rtl}"{title_dir}>'
                    f"{html.escape(src_title)}</div>"
                )

            text_rtl = " ls-rtl" if _is_rtl_text(src_text) else ""
            text_dir = ' dir="rtl"' if _is_rtl_text(src_text) else ""
            safe_text = _escape_html_multiline(src_text)
            link_html = _format_source_link_html(src.get("source_url", ""))

            cards_html.append(
                '<div class="ls-source-card">'
                '<div class="ls-source-badges">'
                f'<span class="ls-meta-pill {rank_cls}">Rank #{rank}</span>'
                f'<span class="ls-meta-pill ls-pill-id">ID: {src_id}</span>'
                f'<span class="ls-meta-pill ls-pill-date">Updated: {src_date}</span>'
                f'<span class="ls-meta-pill ls-pill-score">Score: {src_score}</span>'
                f"{official_pill}"
                "</div>"
                f"{title_html}"
                f'<div class="ls-source-text{text_rtl}"{text_dir}>{safe_text}</div>'
                '<div class="ls-source-footer">'
                f"<strong>Source:</strong> {link_html}"
                "</div>"
                "</div>"
            )

        st.markdown("".join(cards_html), unsafe_allow_html=True)


def render_assistant_message(msg: dict[str, Any], is_latest: bool = False) -> None:
    """Render an assistant chat message with modern cards, conflict banners, and source cards."""
    msg_type = msg.get("type", "answer")

    if msg_type == "security_warning":
        banner_html = (
            '<div class="ls-banner ls-banner-security">'
            '<div class="ls-banner-header">'
            "<span>🛡️</span>"
            "<span>Cyber Security Shield — Request Blocked</span>"
            "</div>"
            f'<p class="ls-banner-body">{_escape_html_multiline(msg["content"])}</p>'
            "</div>"
        )
        st.markdown(banner_html, unsafe_allow_html=True)
        return

    if msg_type == "rate_limit":
        banner_html = (
            '<div class="ls-banner ls-banner-warning">'
            '<div class="ls-banner-header">'
            "<span>⏱️</span>"
            "<span>Rate Limit Protection Active</span>"
            "</div>"
            f'<p class="ls-banner-body">{_escape_html_multiline(msg["content"])}</p>'
            "</div>"
        )
        st.markdown(banner_html, unsafe_allow_html=True)
        return

    if msg_type == "input_error":
        banner_html = (
            '<div class="ls-banner ls-banner-warning">'
            '<div class="ls-banner-header">'
            "<span>⚠️</span>"
            "<span>Input Validation Notice</span>"
            "</div>"
            f'<p class="ls-banner-body">{_escape_html_multiline(msg["content"])}</p>'
            "</div>"
        )
        st.markdown(banner_html, unsafe_allow_html=True)
        return

    if msg_type == "no_match":
        content_raw = str(msg["content"])
        rtl_cls = " ls-rtl" if _is_rtl_text(content_raw) else ""
        dir_attr = ' dir="rtl"' if _is_rtl_text(content_raw) else ""
        banner_html = (
            '<div class="ls-banner ls-banner-info">'
            '<div class="ls-banner-header">'
            "<span>ℹ️</span>"
            "<span>No Matching Official Record</span>"
            "</div>"
            f'<p class="ls-banner-body{rtl_cls}"{dir_attr}>{_escape_html_multiline(content_raw)}</p>'
            "</div>"
        )
        st.markdown(banner_html, unsafe_allow_html=True)
        return

    results = msg.get("results", [])

    # Show conflict warning banner if any result has conflict_warning == True
    if msg.get("has_conflict") and results:
        render_conflict_warning(results)

    # Top answer shown inside a clean emerald-accented card with automatic RTL for Urdu
    top_title = str(msg.get("top_title", "")).strip()
    body_text = str(msg.get("content", ""))
    is_body_rtl = _is_rtl_text(body_text)
    is_title_rtl = _is_rtl_text(top_title) if top_title else is_body_rtl

    card_rtl_cls = " ls-card-rtl" if is_body_rtl else ""
    body_rtl_cls = " ls-rtl" if is_body_rtl else ""
    body_dir_attr = ' dir="rtl"' if is_body_rtl else ""

    title_html = ""
    if top_title:
        title_rtl_cls = " ls-rtl" if is_title_rtl else ""
        title_dir_attr = ' dir="rtl"' if is_title_rtl else ""
        title_html = (
            f'<div class="ls-answer-title{title_rtl_cls}"{title_dir_attr}>'
            f"{html.escape(top_title)}</div>"
        )

    answer_html = (
        f'<div class="ls-answer-card{card_rtl_cls}">'
        '<div class="ls-answer-kicker">✓ Official Record Answer</div>'
        f"{title_html}"
        f'<div class="ls-answer-body{body_rtl_cls}"{body_dir_attr}>{_escape_html_multiline(body_text)}</div>'
        "</div>"
    )
    st.markdown(answer_html, unsafe_allow_html=True)

    if msg.get("pii_notice"):
        privacy_html = (
            '<div class="ls-privacy-strip">'
            "<span>🔒</span>"
            "<span><strong>Privacy Shield Active:</strong> Sensitive CNIC or phone number was "
            "redacted before processing and logging.</span>"
            "</div>"
        )
        st.markdown(privacy_html, unsafe_allow_html=True)

    render_sources_section(results, expanded=is_latest)


def render_sidebar() -> None:
    """Render branded sidebar with dataset metrics, sample questions, evaluation, and Cyber Shield checklist."""
    with st.sidebar:
        # Branded Sidebar Header
        sb_brand_html = (
            '<div class="ls-sb-brand">'
            '<div class="ls-sb-brand-row">'
            '<div class="ls-sb-emblem">🪪</div>'
            "<div>"
            '<div class="ls-sb-title">License Sahulat</div>'
            '<div class="ls-sb-sub">Punjab Driving Licence Portal</div>'
            "</div>"
            "</div>"
            "</div>"
        )
        st.markdown(sb_brand_html, unsafe_allow_html=True)

        # Compact Active Dataset & Record Count Metric Box
        active_csv = get_active_dataset_path()
        file_mtime = active_csv.stat().st_mtime if active_csv.exists() else 0.0
        record_count = st.session_state.get("loaded_record_count")
        if record_count is None:
            record_count = _get_dataset_record_count(active_csv.as_posix(), file_mtime)

        sb_metrics_html = (
            '<div class="ls-sb-metrics">'
            "<div>"
            '<div class="ls-sb-metric-label">Active Dataset</div>'
            f'<div class="ls-sb-metric-val">{html.escape(active_csv.name)}</div>'
            "</div>"
            "<div>"
            '<div class="ls-sb-metric-label" style="text-align:right;">Records</div>'
            f'<div class="ls-sb-metric-count">{record_count}</div>'
            "</div>"
            "</div>"
        )
        st.markdown(sb_metrics_html, unsafe_allow_html=True)

        # Sample Questions with Language Badges
        st.markdown('<div class="ls-sb-section-label">Sample Questions</div>', unsafe_allow_html=True)
        for lang_label, question in SAMPLE_QUESTIONS:
            badge = SAMPLE_CARD_META.get(lang_label, {}).get("badge", lang_label)
            if st.button(
                f"[{badge}]  {question}",
                use_container_width=True,
                key=f"sample_{lang_label}",
            ):
                st.session_state.pending_query = question

        st.divider()
        st.markdown('<div class="ls-sb-section-label">Data & Evaluation</div>', unsafe_allow_html=True)

        if st.button("↻ Reload Data", use_container_width=True):
            try:
                info = reload_data(str(DATA_DIR))
                loaded_count = info.get("loaded_count") if isinstance(info, dict) else None
                csv_path = info.get("csv_path") if isinstance(info, dict) else get_active_dataset_path().as_posix()
                if loaded_count is not None:
                    st.session_state.loaded_record_count = loaded_count
                count_str = f" ({loaded_count} safe records)" if loaded_count is not None else ""
                st.session_state.last_reload_info = f"Reloaded `{csv_path}`{count_str}"
            except Exception as exc:
                st.session_state.last_reload_info = f"Reload failed: {exc}"

        if st.session_state.get("last_reload_info"):
            st.success(st.session_state.last_reload_info)

        if st.button("📊 Model Evaluation", use_container_width=True):
            with st.spinner("Running Recall@3 evaluation on data/test_queries.csv..."):
                try:
                    st.session_state.eval_result = evaluate_recall_at_3(TEST_QUERIES_PATH)
                except Exception as exc:
                    st.session_state.eval_result = {"error": str(exc)}

        eval_res = st.session_state.get("eval_result")
        if eval_res:
            if "error" in eval_res:
                st.error(f"Evaluation error: {eval_res['error']}")
            else:
                recall_val = eval_res.get("recall_at_3", 0.0)
                st.metric("Recall@3", f"{recall_val * 100:.1f}%")
                if "hits" in eval_res and "total" in eval_res:
                    st.caption(f"Matched {eval_res['hits']} / {eval_res['total']} answerable queries")

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # Cyber Shield Active Checklist
        shield_html = (
            '<div class="ls-shield-box">'
            '<div class="ls-shield-title">🛡️ 5-Layer Cyber Shield Active</div>'
            '<ul class="ls-shield-list">'
            f'<li><span class="ls-shield-check">✓</span> Max {MAX_INPUT_CHARS}-char input length limit</li>'
            '<li><span class="ls-shield-check">✓</span> HTML &amp; script tag sanitization</li>'
            '<li><span class="ls-shield-check">✓</span> Prompt-injection defense</li>'
            '<li><span class="ls-shield-check">✓</span> CNIC &amp; phone PII redaction</li>'
            f'<li><span class="ls-shield-check">✓</span> Rate limit ({RATE_LIMIT_MAX_QUERIES} queries / min)</li>'
            "</ul>"
            "</div>"
        )
        st.markdown(shield_html, unsafe_allow_html=True)

        st.divider()
        with st.expander("Admin Panel", expanded=False):
            try:
                admin_password = str(st.secrets.get("ADMIN_PASSWORD", ""))
            except Exception:
                admin_password = ""

            if not admin_password:
                st.info("Admin Panel is disabled. Set `ADMIN_PASSWORD` in Streamlit secrets to enable.")
            else:
                entered_password = st.text_input(
                    "Admin Password",
                    type="password",
                    key="admin_panel_password",
                )
                if entered_password and hmac.compare_digest(entered_password, admin_password):
                    with st.form("admin_add_record_form", clear_on_submit=True):
                        rec_id = st.text_input("ID", placeholder="e.g. L179")
                        rec_title = st.text_input("Title", placeholder="Record title")
                        rec_text = st.text_area("Text", placeholder="Official record text")
                        rec_source_url = st.text_input(
                            "Source URL",
                            placeholder="https://dlims.punjab.gov.pk/...",
                        )
                        rec_last_updated = st.text_input(
                            "Last Updated",
                            value=date.today().isoformat(),
                            placeholder="YYYY-MM-DD",
                        )
                        rec_language = st.selectbox("Language", options=["en", "roman_ur", "ur"])
                        submitted = st.form_submit_button("Add Record", use_container_width=True)

                    if submitted:
                        clean_id = rec_id.strip()
                        clean_title = rec_title.strip()
                        clean_text = rec_text.strip()
                        clean_url = rec_source_url.strip()
                        clean_date = rec_last_updated.strip()
                        clean_lang = rec_language.strip()

                        if not (clean_id and clean_title and clean_text):
                            st.error("ID, Title, and Text are required.")
                        else:
                            try:
                                target_csv = get_active_dataset_path()
                                file_exists = target_csv.exists() and target_csv.stat().st_size > 0
                                needs_newline = False
                                if file_exists:
                                    with target_csv.open("rb") as f:
                                        f.seek(-1, 2)
                                        needs_newline = f.read(1) != b"\n"

                                with target_csv.open("a", encoding="utf-8", newline="") as f:
                                    if needs_newline:
                                        f.write("\n")
                                    writer = csv.DictWriter(
                                        f,
                                        fieldnames=[
                                            "id",
                                            "title",
                                            "text",
                                            "source_url",
                                            "last_updated",
                                            "language",
                                        ],
                                    )
                                    if not file_exists:
                                        writer.writeheader()
                                    writer.writerow(
                                        {
                                            "id": clean_id,
                                            "title": clean_title,
                                            "text": clean_text,
                                            "source_url": clean_url,
                                            "last_updated": clean_date,
                                            "language": clean_lang,
                                        }
                                    )

                                info = reload_data("data")
                                loaded_count = info.get("loaded_count") if isinstance(info, dict) else None
                                if loaded_count is not None:
                                    st.session_state.loaded_record_count = loaded_count
                                st.success(
                                    f"Added `{clean_id}` to `{target_csv.as_posix()}` and refreshed search index."
                                )
                            except Exception as exc:
                                st.error(f"Failed to add record: {exc}")
                elif entered_password:
                    st.error("Incorrect password.")


def process_user_query(raw_query: str) -> None:
    """Run user query through Security Shield, rate limiter, privacy logger, and dataset search."""
    validation = validate_and_sanitize_input(raw_query)

    if not validation["ok"]:
        err_type = validation["error_type"]
        if err_type == "prompt_injection":
            st.session_state.messages.append({"role": "user", "content": validation["display_text"]})
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "type": "security_warning",
                    "content": validation["error_message"],
                }
            )
            log_query(raw_query, status="BLOCKED_INJECTION")
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "type": "input_error",
                    "content": validation["error_message"],
                }
            )
            log_query(raw_query or "", status=f"REJECTED_{str(err_type).upper()}")
        return

    allowed, updated_timestamps, retry_after = check_rate_limit(st.session_state.query_timestamps)
    st.session_state.query_timestamps = updated_timestamps

    if not allowed:
        st.session_state.messages.append({"role": "user", "content": validation["display_text"]})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "type": "rate_limit",
                "content": (
                    f"Rate limit reached: Maximum {RATE_LIMIT_MAX_QUERIES} queries per minute allowed. "
                    f"Please wait {retry_after} second(s) and try again."
                ),
            }
        )
        log_query(validation["sanitized"], status="RATE_LIMITED")
        return

    # Append masked/sanitized user message to chat history
    st.session_state.messages.append({"role": "user", "content": validation["display_text"]})

    # Search strictly from the local dataset CSV via data_engine
    try:
        results = search_dataset(validation["sanitized"], top_k=3)
    except Exception as exc:
        log_query(validation["sanitized"], status="ENGINE_ERROR")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "type": "input_error",
                "content": f"Unable to search the dataset right now: {exc}",
            }
        )
        return

    if not results:
        log_query(validation["sanitized"], status="NO_MATCH")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "type": "no_match",
                "content": REFUSAL_MSG,
            }
        )
        return

    has_conflict = any(item.get("conflict_warning") is True for item in results)
    top_result = results[0]
    log_query(validation["sanitized"], status="OK", top_source_id=str(top_result.get("id", "NONE")))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "type": "answer",
            "top_title": top_result.get("title", ""),
            "content": top_result.get("text", ""),
            "results": results,
            "has_conflict": has_conflict,
            "pii_notice": validation["pii_masked"],
        }
    )


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "query_timestamps" not in st.session_state:
        st.session_state.query_timestamps = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "eval_result" not in st.session_state:
        st.session_state.eval_result = None
    if "last_reload_info" not in st.session_state:
        st.session_state.last_reload_info = None
    if "loaded_record_count" not in st.session_state:
        st.session_state.loaded_record_count = None


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🪪",
        layout="wide",
    )

    init_session_state()
    inject_custom_css()
    render_sidebar()
    render_hero_banner()

    # Handle clickable sample question from sidebar or welcome cards
    if st.session_state.pending_query:
        queued = st.session_state.pending_query
        st.session_state.pending_query = None
        process_user_query(queued)

    # Display interactive welcome cards when chat is empty
    if not st.session_state.messages:
        render_welcome_cards()

    total_messages = len(st.session_state.messages)
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                user_text = str(msg["content"])
                if _is_rtl_text(user_text):
                    st.markdown(
                        f'<div class="ls-rtl" dir="rtl">{_escape_html_multiline(user_text)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.write(user_text)
            else:
                render_assistant_message(msg, is_latest=(idx == total_messages - 1))

    # Chat input
    user_input = st.chat_input(
        "Ask about Punjab driving licence fees, age, renewal, DLIMS... (English / Roman Urdu / Urdu)"
    )
    if user_input is not None:
        process_user_query(user_input)
        st.rerun()


if __name__ == "__main__":
    main()
