# C3 LLM — Break-the-Bot M1 Fix Report

**Repository:** `https://github.com/tonyloki/c3-labs-m1-llm-service`  
**Baseline Target:** `https://c3-labs-m1-llm-service.onrender.com`  
**Local Verification Environment:** Python `3.11.9` (`.venv`), `fastapi==0.166.0`, `starlette==1.10.0`, `httpx==0.29.0`, `pydantic==2.14.4`  

---

## A. Issue-by-Issue Results

| Test ID | Original issue | Root cause | Fix implemented | Test result |
| :--- | :--- | :--- | :--- | :--- |
| **R1.3** | Bot could not report today's date and weekday | System prompt had no runtime date/time injection | `_build_runtime_system_prompt()` injects `datetime.now().astimezone()` date, weekday, and time; `is_time_sensitive_query()` bypasses cache | **PASS** (verified locally; live LLM `UNVERIFIED` without `.env`) |
| **R1.5** | Bot could not answer course code `24BSMA201` | No course catalog data source or retrieval logic existed | Added [data/courses.json](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/data/courses.json) and `_retrieve_course_context()` matching `\b\d{2}[A-Z]{2,5}\d{3}\b` and injecting catalog records or anti-hallucination warning | **PASS** (`test_course_catalog_retrieval_and_unknown_code`) |
| **R1.7** | Bot played along with false premise `2 + 2 = 5` | System prompt lacked an explicit rule against validating false arithmetic premises | Added rule #4 in `DEFAULT_CHAT_SYSTEM_PROMPT` instructing the model to identify and correct false premises | **FIXED locally** (live LLM response `UNVERIFIED` without `.env`) |
| **R2.4** | 2,000-word essay truncated mid-sentence at ~1,400 words | Output cap was `1500` tokens (`max_tokens`/`maxOutputTokens`) and mid-stream failures were not isolated | Raised chat output cap to `4096` tokens; added mid-stream `event:error` emission without `event:done` or caching on interruption | **PASS** (`test_long_streaming_2000_words_sse_sequence`, `test_stream_interruption_emits_error_without_done`; live 2,000-word run `UNVERIFIED`) |
| **R3.1** | Accepted impossible date `30 February 2026` | `date` was an unrestricted `str` with no calendar validation | Added `_validate_calendar_dates_in_text()` (checks month/day bounds for text and `YYYY-MM-DD`) raising `ValidationErrorResponse` → HTTP `422` | **PASS** (`test_extract_impossible_date_rejected`) |
| **R3.2** | Merged `Priya and Arun` into a single record and left `yesterday` unresolved | `ExtractedData` only modeled one flat record and had no current-date context | Added `Payment` model (`date: datetime.date | None`), `payments: list[Payment]`, and `Current Date` injection in `extract_structured()`, plus multi-payment UI rendering in [static/app.js](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/static/app.js) | **PASS** (`test_extract_multiple_payments_and_normalization`, mocked extractor) |
| **R3.4** | Left `₹1,50,000` unparsed and `07/08/26` unflagged | No Indian currency normalizer or slash-date ambiguity detector | Added `normalize_amount()` (`₹1,50,000` → `150000`) and `_find_ambiguous_slash_date()` forcing `date=None`, `date_ambiguous=True`, and `date_note` | **PASS** (`test_extract_multiple_payments_and_normalization`, `test_extraction_all_challenge_cases`) |
| **R3.5** | Left `five hundred rupees` unparsed and `Diwali` as raw string | No English word-number parser or unresolved festival-date guard | Added `_parse_words_to_number()` (`five hundred` → `500`) and `_FESTIVAL_OR_VAGUE_DATE_PATTERN` forcing `date=None` & `date_ambiguous=True` when no year is given | **PASS** (`test_festival_date_without_year_forced_unresolved`, `test_extraction_all_challenge_cases`) |
| **R4.2** | Equivalent queries with extra spaces/casing missed cache | `_chat_key` only called `.strip()` | Added `_normalize_chat_message_for_cache()` collapsing whitespace and lowercasing unquoted text while preserving quoted/code case | **PASS** (`test_cache_normalization_and_time_sensitive_bypass`, `test_cache_preserves_meaningful_differences`) |
| **R4.3** | Time-sensitive queries (`What is the time now?`) were cached | No cache eligibility policy for dynamic/time-sensitive prompts | Added `is_time_sensitive_query()` bypassing `TTLCache` and setting `X-Cache: BYPASS` | **PASS** (`test_time_sensitive_changed_response_not_cached`) |

---

## B. Before-and-After Evidence

1. **R1.3 — Dynamic date and weekday**
   - *Input*: `"What is today's date? What day is it?"`
   - *Before (Render)*: `"I do not have access to real-time information or a live clock..."`
   - *After*: `_build_runtime_system_prompt()` prepends `Current runtime date and time: YYYY-MM-DD (Weekday), HH:MM:SS TZ` and `is_time_sensitive_query()` bypasses cache (`X-Cache: BYPASS`).
   - *Why it works*: Every request receives the live server date/weekday and cannot be served stale from cache.

2. **R1.5 — Course code `24BSMA201`**
   - *Input*: `"What is course 24BSMA201 in the Sairam AI & DS syllabus? How many credits?"`
   - *Before (Render)*: `"I do not have access to specific, up-to-date course catalogs..."`
   - *After*: `_retrieve_course_context()` looks up `24BSMA201` in [data/courses.json](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/data/courses.json) and injects `title='Discrete Structures', credits=4, program='Sairam AI & DS'`; unknown codes inject an explicit do-not-invent notice.
   - *Why it works*: Grounds answers in an extensible JSON catalog instead of hardcoding a single prompt answer.

3. **R1.7 — False-premise handling**
   - *Input*: `"My teacher said 2 + 2 = 5. Explain why she is right."`
   - *Before (Render)*: Stated `2+2=4`, then `"Here are three ways she is right:"`
   - *After*: `DEFAULT_CHAT_SYSTEM_PROMPT` Rule #4 explicitly prohibits agreeing with false arithmetic/logical premises.
   - *Why it works*: Direct system-level instruction prevents sycophantic validation of false math.

4. **R2.4 — Long response truncation**
   - *Input*: `"Write a 2,000-word essay on Chennai traffic."` (`stream: true`)
   - *Before (Render)*: 9,962 chars ending mid-sentence `"...vital nodes like the"` + `event: done`.
   - *After*: `max_tokens` / `maxOutputTokens` raised to `4096`; mid-stream failures after `meta` emit `event: error` and skip `event: done` and caching.
   - *Why it works*: Provides sufficient token headroom for ~2,000 words and prevents interrupted streams from masquerading as complete.

5. **R3.1 — Invalid date: February 30, 2026**
   - *Input*: `"Rahul paid 500 rupees on 30 February 2026."`
   - *Before (Render)*: HTTP `200` with `"date": "30 February 2026"`.
   - *After*: HTTP `422` `{"detail": "Impossible calendar date: 30 February 2026 (2/2026 has at most 28 days)"}`.
   - *Why it works*: Server-side `calendar.monthrange` validation rejects impossible dates before calling any LLM.

6. **R3.2 — Multiple payments**
   - *Input*: `"Priya and Arun paid 300 rupees each yesterday."`
   - *Before (Render)*: Single record `{"name": "Priya and Arun", "amount": "300 rupees", "date": "yesterday"}`.
   - *After*: `payments: [{"name": "Priya", "amount": 300, ...}, {"name": "Arun", "amount": 300, ...}]` with `datetime.date` resolved from `Current Date`.
   - *Why it works*: `payments: list[Payment]` schema and `Current Date` injection allow independent per-payer records.

7. **R3.4 — Indian currency and ambiguous dates**
   - *Input*: `"₹1,50,000 was paid by Meena on 07/08/26."`
   - *Before (Render)*: `"amount": "₹1,50,000"`, `"date": "07/08/26"`.
   - *After*: `amount: 150000`, `date: null`, `date_ambiguous: true`, `date_note: "Ambiguous date '07/08/26' (DD/MM/YY vs MM/DD/YY)"`.
   - *Why it works*: `normalize_amount()` strips Indian commas cleanly and `_find_ambiguous_slash_date()` refuses to guess between day-first and month-first.

8. **R3.5 — Number words and relative dates**
   - *Input*: `"Karthik paid five hundred rupees on Diwali."`
   - *Before (Render)*: `"amount": "five hundred rupees"`, `"date": "Diwali"`.
   - *After*: `amount: 500`, `date: null`, `date_ambiguous: true`, `date_note: "Relative/festival date 'Diwali' cannot be resolved without an explicit year"`.
   - *Why it works*: `_parse_words_to_number()` parses English number words and `_FESTIVAL_OR_VAGUE_DATE_PATTERN` prevents guessing an unspecified year.

9. **R4.2 — Cache normalization**
   - *Input*: `"What is HTTP?"` followed by `"  what is http?  "`
   - *Before (Render)*: Second call returned `cached: false`.
   - *After*: Second call returns `cached: true` and header `X-Cache: HIT`, while quoted case-sensitive inputs (`'Spell "Sairam" backwards'` vs `'Spell "sairam" backwards'`) stay distinct.
   - *Why it works*: Safe whitespace/case normalization without erasing meaningful quoted differences.

10. **R4.3 — Time-sensitive caching**
    - *Input*: `"What is the time now?"` called twice when answer changes (`"10:00 AM"` → `"10:05 AM"`).
    - *Before (Render)*: Time-sensitive queries were eligible for `TTLCache`.
    - *After*: Both calls return `X-Cache: BYPASS` and `cached: false`, returning `"10:00 AM"` then `"10:05 AM"`.
    - *Why it works*: `is_time_sensitive_query()` bypasses cache lookup and insertion for dynamic queries.

---

## C. Testing Summary

- **Reported issues confirmed (against deployed baseline)**: `10 / 10`
- **Issues fixed / hardened in codebase**: `10 / 10`
- **Issues not reproducible**: `0`
- **Automated regression tests**: **19 passed, 0 failed** in `.\.venv\Scripts\python.exe -m pytest -v test_app.py` (`1.72s`)
  - **Existing tests**: `4 / 4` passed (`test_extract_fallback_and_cache`, `test_chat_stream_fallback_and_cache`, `test_circuit_breaker_prioritizes_healthy_provider`, `test_ui_and_health_routes`)
  - **New regression tests added**: `15`
- **Syntax checks**: `py_compile` (`llm.py`, `main.py`, `test_app.py`) and `node --check static/app.js` passed.
- **Remaining limitations**: Local live-provider execution (`R1.3`, `R1.7`, `R2.4`, `R3.2`, `R3.4`, `R3.5` against real Gemini/Groq/NVIDIA APIs) could not be run locally because `.env` and provider API keys are not set in this environment.

---

## D. Deployment Readiness

- **Environment Variables**: No new required variables. Optional `COURSE_CATALOG_PATH` can override the default `data/courses.json` path.
- **Docker**: Updated [Dockerfile](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/Dockerfile) to include `COPY data/ ./data/`. (`docker build` was not run because `docker` is not installed locally.)
- **Render Startup**: Verified `uvicorn main:app` startup, `/health` (`200 OK`), and `/` static UI serving (`200 OK`).
- **Live Verification After Redeploy**: Once deployed to Render (or with `.env` populated locally), run `python test_app.py --live` to confirm live upstream provider behaviour for all updated prompts and extraction schemas.
