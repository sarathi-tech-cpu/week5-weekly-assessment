# Week 5 - Weekly Assessment (LLM Application Development)

A modular backend backbone covering LLM SDK calls, streaming, retries/async concurrency, tool calling with conversation memory, and a secured FastAPI service with pytest coverage.

## Structure
- `task1/` — `sdk_calls.py` (OpenAI-compatible Gemini calls, token counting, cost logging, streaming benchmark) & `stream_api.py` (SSE `/chat/stream` and `/usage`).
- `task2/` — `reliability_async.py` (tenacity retries for 429/5xx, no retry on 401, `asyncio.gather` + `Semaphore(3)`).
- `task3/` — `tools_and_memory.py` (3 tools with schemas, parallel tool loop, error recovery, `Conversation` sliding window & summarisation).
- `task4/` — `app.py` (secured FastAPI backend with `Depends()`, `x-api-key`, CORS, error handling) & `tests/test_app.py`.

## Setup
```powershell
pip install openai anthropic tiktoken tenacity fastapi uvicorn pydantic python-dotenv pytest pytest-cov httpx
Copy-Item .env.example .env