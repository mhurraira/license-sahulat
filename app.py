"""
License Sahulat — Punjab Driving Licence Guide
Clean, modular Streamlit application backed strictly by local CSV data via data_engine.py (no LLM APIs).
"""

from __future__ import annotations

import html
import logging
import math
import re
import time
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
# 5. Streamlit UI Rendering
# =============================================================================

def _format_source_link(url: str) -> str:
    clean_url = str(url or "").strip()
    if clean_url.startswith(("http://", "https://")):
        return f"[{clean_url}]({clean_url})"
    return f"`{clean_url or 'N/A'}` *(unverified / non-URL)*"


def render_conflict_warning(results: list[dict[str, Any]]) -> None:
    """Render a prominent yellow warning banner when conflicting sources are detected."""
    newest = results[0]
    other_sources = results[1:]
    official_badge = (
        "Newest Official Source"
        if is_official_url(newest.get("source_url", ""))
        else "Newest Available Source"
    )

    lines = [
        "**Conflicting Sources Found**",
        "",
        (
            f"Multiple sources with differing information or dates were found for this query. "
            f"The **{official_badge}** (`{newest.get('id', 'N/A')}`, updated "
            f"`{newest.get('last_updated', 'N/A')}`) is shown first below."
        ),
    ]

    if other_sources:
        lines.append("")
        lines.append("**Other / Conflicting Source(s):**")
        for src in other_sources:
            title_part = f" — {src['title']}" if src.get("title") else ""
            lines.append(
                f"- **`{src.get('id', 'N/A')}`{title_part}** "
                f"*(Updated: `{src.get('last_updated', 'N/A')}` | Score: `{float(src.get('score', 0.0)):.3f}`)*"
            )
            lines.append(f"  > {src.get('text', '')}")
            lines.append(f"  Source: {_format_source_link(src.get('source_url', ''))}")

    st.warning("\n".join(lines))


def render_sources_section(results: list[dict[str, Any]], expanded: bool = False) -> None:
    """Render Top 3 sources in an expandable card section."""
    if not results:
        return

    with st.expander("Top 3 Sources", expanded=expanded):
        for rank, src in enumerate(results[:3], start=1):
            with st.container(border=True):
                header_cols = st.columns([3, 1])
                title_part = f" — {src['title']}" if src.get("title") else ""
                header_cols[0].markdown(f"**#{rank} | ID: `{src.get('id', 'N/A')}`{title_part}**")
                header_cols[1].markdown(f"**Score:** `{float(src.get('score', 0.0)):.3f}`")

                st.write(src.get("text", ""))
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

    results = msg.get("results", [])

    # Show conflict warning banner if any result has conflict_warning == True
    if msg.get("has_conflict") and results:
        render_conflict_warning(results)

    # Top answer shown clearly
    top_title = msg.get("top_title", "")
    if top_title:
        st.markdown(f"**{top_title}**")
    st.markdown(msg["content"])

    if msg.get("pii_notice"):
        st.caption("Privacy Shield: Sensitive CNIC or phone number was redacted before processing and logging.")

    render_sources_section(results, expanded=is_latest)


def render_sidebar() -> None:
    """Render sidebar with sample questions, Reload Data, and Model Evaluation controls."""
    with st.sidebar:
        st.header("License Sahulat")
        active_csv = get_active_dataset_path()
        st.caption(f"Dataset: `{active_csv.as_posix()}`")
        st.caption("Engine: `data_engine.py`")

        st.divider()
        st.subheader("Sample Questions")
        for lang_label, question in SAMPLE_QUESTIONS:
            if st.button(f"{lang_label}: {question}", use_container_width=True, key=f"sample_{lang_label}"):
                st.session_state.pending_query = question

        st.divider()
        st.subheader("Data & Evaluation")

        if st.button("Reload Data", use_container_width=True):
            try:
                info = reload_data(str(DATA_DIR))
                loaded_count = info.get("loaded_count") if isinstance(info, dict) else None
                csv_path = info.get("csv_path") if isinstance(info, dict) else get_active_dataset_path().as_posix()
                count_str = f" ({loaded_count} safe records)" if loaded_count is not None else ""
                st.session_state.last_reload_info = f"Reloaded `{csv_path}`{count_str}"
            except Exception as exc:
                st.session_state.last_reload_info = f"Reload failed: {exc}"

        if st.session_state.get("last_reload_info"):
            st.success(st.session_state.last_reload_info)

        if st.button("Model Evaluation", use_container_width=True):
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
