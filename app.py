"""
License Sahulat — Punjab Driving Licence Guide
Clean, modular Streamlit application backed strictly by local CSV data (no LLM APIs).
"""

from __future__ import annotations

import html
import inspect
import logging
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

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
DEFAULT_SCORE_THRESHOLD = 0.15

NO_MATCH_REFUSAL = (
    "Maazrat! Yeh maloomat official record mein nahi mili. "
    "Baraye meharbani DLIMS ya qareebi licence centre se tasdeeq karein."
)

PROMPT_INJECTION_REFUSAL = (
    "Security Warning: Your query appears to contain restricted instruction-override "
    "or prompt-injection patterns and cannot be processed. Please ask a genuine "
    "question about Punjab driving licences."
)

SAMPLE_QUESTIONS = [
    ("English", "How do I get a driving licence in Punjab?"),
    ("Roman Urdu", "car license ki fees kitni hai"),
    ("Urdu", "موٹر سائیکل لائسنس کے لیے کم از کم عمر کیا ہے؟"),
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


# =============================================================================
# 2. Cyber Security Shield (Input Limits, Sanitization, Injection, PII, Rate Limit)
# =============================================================================

SCRIPT_STYLE_PATTERN = re.compile(
    r"(?is)<(script|style|iframe|object|embed)\b[^>]*>.*?</\1>"
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")

# Mask CNIC before phone numbers so 13-digit CNICs are never partially matched as phones.
CNIC_PATTERNS = [
    re.compile(r"\b\d{5}-\d{7}-\d\b"),
    re.compile(r"\b\d{5}\s\d{7}\s\d\b"),
    re.compile(r"\b\d{13}\b"),
]

PHONE_PATTERNS = [
    re.compile(r"(?<!\w)(?:\+92|0092)[\s\-]?3\d{2}[\s\-]?\d{7}\b"),
    re.compile(r"(?<!\w)\+92[\s\-]?\d{2,3}[\s\-]?\d{7,8}\b"),
    re.compile(r"\b03\d{2}[\s\-]?\d{7}\b"),
]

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


def mask_pii(text: str) -> str:
    """Mask Pakistani CNIC numbers and phone numbers before logging or displaying."""
    masked = text
    for pattern in CNIC_PATTERNS:
        masked = pattern.sub("[REDACTED_CNIC]", masked)
    for pattern in PHONE_PATTERNS:
        masked = pattern.sub("[REDACTED_PHONE]", masked)
    return masked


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
# 4. Data Engine Import + Temporary Dummy Fallback
# =============================================================================

def is_official_url(url: str) -> bool:
    """Return True if the URL belongs to an official Punjab government domain."""
    lowered = str(url or "").lower()
    return any(domain in lowered for domain in OFFICIAL_DOMAINS)


def _parse_date_safe(date_str: Any) -> datetime:
    try:
        return datetime.strptime(str(date_str).strip(), "%Y-%m-%d")
    except Exception:
        return datetime.min


class _FallbackDataEngine:
    """
    Temporary lightweight CSV fallback used only when data_engine.py is not yet present.
    Ensures app.py runs immediately without crashing.
    """

    def __init__(self) -> None:
        self.df: pd.DataFrame = pd.DataFrame()
        self.active_path: Path = get_active_dataset_path()
        self.reload_data()

    def reload_data(self, csv_path: str | Path | None = None) -> dict[str, Any]:
        target_path = Path(csv_path) if csv_path else get_active_dataset_path()
        self.active_path = target_path
        if target_path.exists():
            self.df = pd.read_csv(target_path, encoding="utf-8-sig").fillna("")
        else:
            self.df = pd.DataFrame(
                columns=["id", "title", "text", "source_url", "last_updated", "language"]
            )
        return {
            "path": str(self.active_path),
            "records": len(self.df),
        }

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[\w\u0600-\u06FF]+", str(text).lower())
        stopwords = {
            "the", "is", "a", "an", "for", "of", "to", "in", "on", "and", "or",
            "are", "do", "i", "my", "me", "it", "can", "how", "what", "when",
            "ke", "ki", "ka", "ko", "hai", "hain", "mein", "se", "liye", "kya",
        }
        filtered = {tok for tok in tokens if len(tok) > 1 and tok not in stopwords}
        return filtered or set(tokens)

    def _detect_fallback_conflict(self, results: list[dict[str, Any]]) -> dict[str, Any] | None:
        if len(results) < 2:
            return None

        top_a, top_b = results[0], results[1]
        if top_b["score"] < 0.2:
            return None

        title_a = str(top_a.get("title", "")).lower()
        title_b = str(top_b.get("title", "")).lower()
        conflict_markers = ("old notice", "outdated", "news report", "district page", "blog")
        has_marker = any(m in title_a or m in title_b for m in conflict_markers)
        different_dates = str(top_a.get("last_updated", "")) != str(top_b.get("last_updated", ""))

        if has_marker or (different_dates and abs(top_a["score"] - top_b["score"]) <= 0.15):
            pair = [top_a, top_b]
            pair_sorted = sorted(
                pair,
                key=lambda item: (is_official_url(item.get("source_url", "")), _parse_date_safe(item.get("last_updated", ""))),
                reverse=True,
            )
            return {
                "newest_official": pair_sorted[0],
                "conflicting_source": pair_sorted[1],
                "message": "Multiple records with differing dates or sources matched this query.",
            }
        return None

    def search_dataset(self, query: str, top_k: int = 3) -> dict[str, Any]:
        if self.df.empty:
            self.reload_data()
        if self.df.empty:
            return {"results": [], "has_conflict": False, "conflict": None, "no_match": True}

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return {"results": [], "has_conflict": False, "conflict": None, "no_match": True}

        scored_rows: list[dict[str, Any]] = []
        for _, row in self.df.iterrows():
            source_url = str(row.get("source_url", ""))
            # Skip unverified/poisoned entries in fallback mode
            if source_url.strip().lower() == "unverified-forward":
                continue

            combined = f"{row.get('title', '')} {row.get('text', '')}"
            doc_tokens = self._tokenize(combined)
            if not doc_tokens:
                continue

            overlap = len(q_tokens & doc_tokens)
            if overlap == 0:
                continue

            precision_like = overlap / len(q_tokens)
            jaccard = overlap / len(q_tokens | doc_tokens)
            score = round(min(1.0, 0.7 * precision_like + 0.3 * jaccard), 4)

            scored_rows.append(
                {
                    "id": str(row.get("id", "")),
                    "title": str(row.get("title", "")),
                    "text": str(row.get("text", "")),
                    "source_url": source_url,
                    "last_updated": str(row.get("last_updated", "")),
                    "language": str(row.get("language", "")),
                    "score": score,
                }
            )

        scored_rows.sort(
            key=lambda item: (item["score"], is_official_url(item["source_url"]), _parse_date_safe(item["last_updated"])),
            reverse=True,
        )
        top_results = [r for r in scored_rows if r["score"] >= DEFAULT_SCORE_THRESHOLD][:top_k]

        if not top_results:
            return {"results": [], "has_conflict": False, "conflict": None, "no_match": True}

        conflict = self._detect_fallback_conflict(top_results)
        return {
            "results": top_results,
            "has_conflict": conflict is not None,
            "conflict": conflict,
            "no_match": False,
        }

    def evaluate_recall(self, test_queries_path: str | Path = TEST_QUERIES_PATH, k: int = 3) -> dict[str, Any]:
        path = Path(test_queries_path)
        if not path.exists():
            return {"recall_at_3": 0.0, "hits": 0, "total": 0, "error": f"File not found: {path}"}

        test_df = pd.read_csv(path, encoding="utf-8-sig").fillna("")
        hits = 0
        total = 0

        for _, row in test_df.iterrows():
            expected_raw = str(row.get("expected_ids", "")).strip()
            if not expected_raw:
                continue
            expected_ids = {eid.strip() for eid in expected_raw.split(";") if eid.strip()}
            if not expected_ids:
                continue

            total += 1
            res = self.search_dataset(str(row.get("query", "")), top_k=k)
            returned_ids = {item["id"] for item in res.get("results", [])}
            if returned_ids & expected_ids:
                hits += 1

        recall = round(hits / total, 4) if total > 0 else 0.0
        return {
            "recall_at_3": recall,
            "hits": hits,
            "total": total,
        }


try:
    from data_engine import evaluate_recall, reload_data, search_dataset

    USING_FALLBACK_ENGINE = False
except ImportError:
    _fallback_engine = _FallbackDataEngine()
    search_dataset = _fallback_engine.search_dataset
    reload_data = _fallback_engine.reload_data
    evaluate_recall = _fallback_engine.evaluate_recall
    USING_FALLBACK_ENGINE = True


# =============================================================================
# 5. Adapter Helpers (Flexible Contract for data_engine.py)
# =============================================================================

def _call_reload_data() -> Any:
    """Invoke reload_data() while automatically preferring license_kb_v2.csv if supported."""
    active_path = get_active_dataset_path()
    sig = inspect.signature(reload_data)
    if len(sig.parameters) >= 1:
        return reload_data(str(active_path))
    return reload_data()


def _call_evaluate_recall() -> dict[str, Any]:
    """Invoke evaluate_recall() on data/test_queries.csv and normalize output."""
    sig = inspect.signature(evaluate_recall)
    if len(sig.parameters) >= 1:
        raw = evaluate_recall(str(TEST_QUERIES_PATH))
    else:
        raw = evaluate_recall()

    if isinstance(raw, (int, float)):
        return {"recall_at_3": float(raw)}
    if isinstance(raw, tuple) and raw:
        return {"recall_at_3": float(raw[0]), "details": raw[1:]}
    if isinstance(raw, dict):
        recall_val = (
            raw.get("recall_at_3")
            if raw.get("recall_at_3") is not None
            else raw.get("recall@3", raw.get("recall", 0.0))
        )
        normalized = dict(raw)
        normalized["recall_at_3"] = float(recall_val)
        return normalized
    return {"recall_at_3": 0.0, "raw": raw}


def normalize_search_response(raw_response: Any) -> dict[str, Any]:
    """
    Normalize outputs from data_engine.search_dataset into a standard structure:
        {"results": list[dict], "has_conflict": bool, "conflict": dict | None, "no_match": bool}
    """
    results: list[dict[str, Any]] = []
    conflict: dict[str, Any] | None = None
    has_conflict = False
    no_match = False

    if isinstance(raw_response, dict):
        results = list(raw_response.get("results") or raw_response.get("matches") or [])
        conflict = raw_response.get("conflict") or raw_response.get("conflict_info")
        has_conflict = bool(raw_response.get("has_conflict", conflict is not None))
        no_match = bool(raw_response.get("no_match", False))
    elif isinstance(raw_response, tuple):
        if len(raw_response) >= 1 and isinstance(raw_response[0], list):
            results = raw_response[0]
        if len(raw_response) >= 2 and raw_response[1]:
            conflict = raw_response[1] if isinstance(raw_response[1], dict) else {"sources": raw_response[1]}
            has_conflict = True
    elif isinstance(raw_response, list):
        results = raw_response

    normalized_results = []
    for item in results[:3]:
        if not isinstance(item, dict):
            continue
        normalized_results.append(
            {
                "id": str(item.get("id", "N/A")),
                "title": str(item.get("title", "")),
                "text": str(item.get("text", "")),
                "source_url": str(item.get("source_url", "")),
                "last_updated": str(item.get("last_updated", "N/A")),
                "language": str(item.get("language", "")),
                "score": float(item.get("score", item.get("similarity", 0.0))),
            }
        )

    if not normalized_results:
        no_match = True

    return {
        "results": normalized_results,
        "has_conflict": has_conflict and conflict is not None,
        "conflict": conflict,
        "no_match": no_match,
    }


def _extract_conflict_pair(conflict: dict[str, Any], results: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Extract (newest_official_source, conflicting_source) from flexible conflict payloads."""
    newest = conflict.get("newest_official") or conflict.get("newest_source") or conflict.get("primary")
    other = conflict.get("conflicting_source") or conflict.get("older_source") or conflict.get("secondary")

    if isinstance(newest, dict) and isinstance(other, dict):
        return newest, other

    sources = conflict.get("sources")
    if isinstance(sources, list) and len(sources) >= 2:
        sorted_sources = sorted(
            sources[:2],
            key=lambda s: (is_official_url(s.get("source_url", "")), _parse_date_safe(s.get("last_updated", ""))),
            reverse=True,
        )
        return sorted_sources[0], sorted_sources[1]

    if len(results) >= 2:
        sorted_results = sorted(
            results[:2],
            key=lambda s: (is_official_url(s.get("source_url", "")), _parse_date_safe(s.get("last_updated", ""))),
            reverse=True,
        )
        return sorted_results[0], sorted_results[1]

    return None


# =============================================================================
# 6. Streamlit UI Rendering
# =============================================================================

def _format_source_link(url: str) -> str:
    clean_url = str(url or "").strip()
    if clean_url.startswith(("http://", "https://")):
        return f"[{clean_url}]({clean_url})"
    return f"`{clean_url or 'N/A'}` *(unverified / non-URL)*"


def render_conflict_warning(conflict: dict[str, Any], results: list[dict[str, Any]]) -> None:
    """Render a prominent yellow warning banner displaying both conflicting passages."""
    pair = _extract_conflict_pair(conflict, results)
    if not pair:
        st.warning("Conflicting sources were detected. Please verify with official DLIMS records.")
        return

    newest_official, conflicting = pair
    official_badge = "Official & Newest" if is_official_url(newest_official.get("source_url", "")) else "Newest Available"

    warning_md = (
        f"**Conflicting Sources Detected**\n\n"
        f"**Recommended ({official_badge}) — `{newest_official.get('id', 'N/A')}`** "
        f"*(Updated: {newest_official.get('last_updated', 'N/A')})*\n"
        f"> {newest_official.get('text', '')}\n\n"
        f"Source: {_format_source_link(newest_official.get('source_url', ''))}\n\n"
        f"---\n"
        f"**Conflicting / Older Source — `{conflicting.get('id', 'N/A')}`** "
        f"*(Updated: {conflicting.get('last_updated', 'N/A')})*\n"
        f"> {conflicting.get('text', '')}\n\n"
        f"Source: {_format_source_link(conflicting.get('source_url', ''))}"
    )
    st.warning(warning_md)


def render_sources_section(results: list[dict[str, Any]], expanded: bool = False) -> None:
    """Render Top 3 sources in an expandable card section."""
    if not results:
        return

    with st.expander(f"Top {len(results)} Sources & Verification Details", expanded=expanded):
        for rank, src in enumerate(results[:3], start=1):
            with st.container(border=True):
                header_cols = st.columns([3, 1])
                title_part = f" — {src['title']}" if src.get("title") else ""
                header_cols[0].markdown(f"**#{rank} | ID: `{src['id']}`{title_part}**")
                header_cols[1].markdown(f"**Score:** `{src['score']:.3f}`")

                st.write(src["text"])
                meta_cols = st.columns([2, 1])
                meta_cols[0].markdown(f"**Source:** {_format_source_link(src.get('source_url', ''))}")
                meta_cols[1].markdown(f"**Last Updated:** `{src.get('last_updated', 'N/A')}`")


def render_assistant_message(msg: dict[str, Any], is_latest: bool = False) -> None:
    """Render an assistant chat message with optional conflict banner and source cards."""
    msg_type = msg.get("type", "answer")

    if msg_type == "security_warning":
        st.error(msg["content"])
        return

    if msg_type == "rate_limit":
        st.warning(msg["content"])
        return

    if msg_type == "input_error":
        st.warning(msg["content"])
        return

    if msg_type == "no_match":
        st.info(msg["content"])
        return

    # Standard dataset answer
    if msg.get("has_conflict") and msg.get("conflict"):
        render_conflict_warning(msg["conflict"], msg.get("results", []))

    top_title = msg.get("top_title", "")
    if top_title:
        st.markdown(f"**{top_title}**")
    st.markdown(msg["content"])

    if msg.get("pii_notice"):
        st.caption("Privacy Shield: Sensitive CNIC or phone number was redacted before processing and logging.")

    render_sources_section(msg.get("results", []), expanded=is_latest)


def render_sidebar() -> None:
    """Render sidebar with sample questions, Reload Data, and Model Evaluation controls."""
    with st.sidebar:
        st.header("License Sahulat")
        active_csv = get_active_dataset_path()
        engine_label = "Fallback CSV Engine" if USING_FALLBACK_ENGINE else "data_engine.py"
        st.caption(f"Dataset: `{active_csv.as_posix()}`")
        st.caption(f"Engine: `{engine_label}`")

        st.divider()
        st.subheader("Sample Questions")
        for lang_label, question in SAMPLE_QUESTIONS:
            if st.button(f"{lang_label}: {question}", use_container_width=True, key=f"sample_{lang_label}"):
                st.session_state.pending_query = question

        st.divider()
        st.subheader("Data & Evaluation")

        if st.button("Reload Data", use_container_width=True):
            try:
                info = _call_reload_data()
                st.session_state.last_reload_info = (
                    f"Reloaded `{get_active_dataset_path().as_posix()}`"
                    + (f" ({info['records']} records)" if isinstance(info, dict) and "records" in info else "")
                )
            except Exception as exc:
                st.session_state.last_reload_info = f"Reload failed: {exc}"

        if st.session_state.get("last_reload_info"):
            st.success(st.session_state.last_reload_info)

        if st.button("Model Evaluation", use_container_width=True):
            with st.spinner("Running Recall@3 evaluation on data/test_queries.csv..."):
                try:
                    st.session_state.eval_result = _call_evaluate_recall()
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
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.caption(
            f"Security Shield active: max {MAX_INPUT_CHARS} chars, HTML stripping, "
            f"prompt-injection defense, CNIC/phone redaction, {RATE_LIMIT_MAX_QUERIES} queries/min."
        )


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
        raw_response = search_dataset(validation["sanitized"])
        parsed = normalize_search_response(raw_response)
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

    if parsed["no_match"] or not parsed["results"]:
        log_query(validation["sanitized"], status="NO_MATCH")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "type": "no_match",
                "content": NO_MATCH_REFUSAL,
            }
        )
        return

    top_result = parsed["results"][0]
    log_query(validation["sanitized"], status="OK", top_source_id=top_result["id"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "type": "answer",
            "top_title": top_result.get("title", ""),
            "content": top_result.get("text", ""),
            "results": parsed["results"],
            "has_conflict": parsed["has_conflict"],
            "conflict": parsed["conflict"],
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


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🪪",
        layout="wide",
    )

    init_session_state()
    render_sidebar()

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    # Handle clickable sample question from sidebar
    if st.session_state.pending_query:
        queued = st.session_state.pending_query
        st.session_state.pending_query = None
        process_user_query(queued)

    # Display chat history
    if not st.session_state.messages:
        st.info(
            "Ask a question about Punjab driving licences in English, Roman Urdu, or Urdu, "
            "or pick a sample question from the sidebar."
        )

    total_messages = len(st.session_state.messages)
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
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
