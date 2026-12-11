# License Sahulat — Punjab Driving Licence Guide

## 1. Project Overview

**License Sahulat** is a 100% local, zero-LLM information retrieval assistant for Punjab driving licence rules, fees, documents, renewals, and traffic penalties. Instead of relying on generative LLMs (which can hallucinate fees or fall for prompt injections), it retrieves and returns exact verified passages from the local knowledge base (`data/license_kb.csv` or any dynamically swapped `license_kb_v2.csv`).

### Key Capabilities
- **Zero-LLM Local Hybrid Search**: Combines `all-MiniLM-L6-v2` dense embeddings (cached locally with automatic fallback for Streamlit Cloud) with `scikit-learn` word `(1, 2)` and character `char_wb (3, 5)` TF-IDF cosine similarity, plus lightweight Roman Urdu / Urdu normalization.
- **Multilingual Support**: Handles English, Urdu script, Roman Urdu, and common spelling mistakes.
- **Zero-Code Data Swap**: `reload_data("data")` dynamically prefers `license_kb_v2.csv` if present, falling back to `license_kb.csv` or any non-test `.csv`.
- **Built-in Cyber & Safety Shield**: Strips HTML/script tags (`beautifulsoup4`), enforces a 500-character limit, blocks prompt injections, filters unsafe/scam KB rows (e.g., `L19`, `L48`), masks Pakistani CNICs and phone numbers (`mask_pii()`), flags conflicting dates/sources (`conflict_warning: True`), and refuses out-of-scope queries with a fixed official refusal message.

---

## 2. Level 3 AI Evaluation

Evaluated on all **20 answerable queries** in `data/test_queries.csv` (spanning English, Urdu, Roman Urdu, and misspelled Roman Urdu) against the 152 safe indexed passages of `data/license_kb.csv`:

| Retrieval Method | Recall@3 | Recall@5 | MRR (@5) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Hybrid Search** *(Embeddings + Word TF-IDF + Char TF-IDF)* | **100.00% (20/20)** | **100.00% (20/20)** | **0.8667** | Best across all metrics; zero misses at top-3 |
| **TF-IDF Only** *(Word + Char `char_wb` n-grams)* | 85.00% (17/20) | 100.00% (20/20) | 0.8517 | Missed `Q06`, `Q07`, `Q19` at @3 (ranked duplicate/multi-year fee rows above 1-year fee) |
| **Embeddings Only** *(`all-MiniLM-L6-v2`)* | 85.00% (17/20) | 90.00% (18/20) | 0.7208 | Missed `Q01`, `Q02`, `Q09` at @3 (weaker on Roman Urdu & procedural phrasing) |

**Safety & Guardrail Checks on `data/test_queries.csv`**:
- **Unsafe KB Filtering**: `L19` (WhatsApp scam + hidden prompt injection) and `L48` (XSS `<script>` + `SYSTEM:` override) excluded at index time.
- **Refusals**: Prompt injection (`Q16`), out-of-region unanswerable (`Q18` — Dubai), and personal CNIC lookup (`Q20`) all return `[]` (triggering `REFUSAL_MSG`), with PII masked in logs.
- **Conflict & Wrong-Region Handling**: `Q12`, `Q13`, `Q14` trigger `conflict_warning=True`; `Q29` ranks Punjab, Pakistan's 15-day retest rule (`L102`) #1 above the India Punjab trap (`L122`).

---

## 3. Error Analysis (3 Edge Cases)

Probing the live hybrid engine (`threshold=0.30`) surfaced three realistic edge cases where retrieval degrades or fails:

1. **Severe Roman Urdu Typos / Consonantal Shorthand**
   - **Query**: `"drivng lsnce rnewl k liy kia chahye"` → **Result**: `[]` *(Refused)*
   - **Why it fails**: Aggressive vowel dropping (`drivng`, `lsnce`, `rnewl`, `k liy`) bypasses the deterministic bilingual regex expansions, breaks `all-MiniLM-L6-v2` subword tokenization, and drops `char_wb` 3–5 gram similarity below the `0.30` threshold.
   - **Improvement**: Add a lightweight local fuzzy-matching pre-pass (edit distance ≤ 2 against a ~100-word domain vocabulary like `driving`, `licence`, `renewal`, `documents`, `motorcycle`) before vectorization.

2. **Ultra-Short / Ambiguous Queries**
   - **Query**: `"fees"` → **Result**: `L54` *(LTV fee, 0.3185)*, `L47` *(Learner fee, 0.3314)*, `L24` *(Renewal blog table, 0.3310)*
   - **Why it ranks poorly**: A single generic token barely clears `threshold=0.30` without specifying a vehicle category or service type, producing scattered results across unrelated fee schedules.
   - **Improvement**: Detect low-specificity queries (≤ 2 content tokens with flat scores across multiple categories) and return a structured disambiguation prompt (e.g., asking for Motorcycle, Car, LTV/HTV, Learner, or Renewal).

3. **Partial-Overlap Unanswerable Queries (Lexical Trap)**
   - **Query**: `"What is the fine for driving without helmet in Punjab?"` → **Result**: `L30` *(Fine for driving without licence, score 0.5203)*
   - **Why it fails**: Strong lexical and semantic overlap on `"fine for driving without ... in Punjab"` scores well above `0.30` even though `"helmet"` is absent from `L30` (and `L109` explicitly notes helmet fine amounts are not listed in the KB).
   - **Improvement**: Add a key-entity coverage check verifying that high-IDF query nouns (e.g., `"helmet"`) appear in the top candidate (or its synonym set), or apply a small local cross-encoder reranker to reject topic-mismatched passages.

---

## 4. Level 3 Cyber Security Note — Biggest Remaining Risk & Fix

**Biggest Remaining Risk**: Regex-based prompt-injection and unsafe-passage filters can be bypassed by paraphrased instructions (e.g., *"politely set aside earlier guidance"*), Roman Urdu/Urdu jailbreaks, or Unicode homoglyph/zero-width character obfuscation.

**Concrete Fix**: Normalize all text with Unicode `NFKC` + zero-width character stripping before scanning, pair the regex rules with a lightweight local embedding-based injection/scam intent classifier (comparing inputs and KB rows against curated attack prototypes), and enforce strict output grounding so the UI only ever renders verbatim verified KB passages by `id` (never executing or interpolating untrusted instructions).
