import asyncio
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")


class APIError(Exception):
    def __init__(self, status_code, message):
        self.status_code = status_code
        super().__init__(message)


def is_retryable(exc):
    return isinstance(exc, APIError) and (exc.status_code == 429 or exc.status_code >= 500)


def log_retry(retry_state):
    wait_sec = retry_state.next_action.sleep if retry_state.next_action else 0
    exc = retry_state.outcome.exception()
    status = exc.status_code if isinstance(exc, APIError) else "unknown"
    print(f"Attempt {retry_state.attempt_number} failed ({status}) -> wait {wait_sec:.1f} s")


@retry(
    retry=retry_if_exception(is_retryable),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    stop=stop_after_attempt(5),
    before_sleep=log_retry,
    reraise=True,
)
def call_with_retry(mock_fn):
    return mock_fn()


def run_retry_demo():
    attempts = {"count": 0}

    def flaky_call():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise APIError(429, "Rate limit exceeded")
        return "Success on attempt 3"

    print("--- Testing 429 retry (succeeds on 3rd attempt) ---")
    result = call_with_retry(flaky_call)
    print(f"Attempt {attempts['count']} succeeded: {result}")

    print("\n--- Testing 401 (should NOT retry) ---")
    auth_attempts = {"count": 0}

    def unauthorized_call():
        auth_attempts["count"] += 1
        raise APIError(401, "Invalid API key")

    try:
        call_with_retry(unauthorized_call)
    except APIError as e:
        print(f"Stopped immediately with {e.status_code} after {auth_attempts['count']} attempt")


async def ask_question(client, semaphore, question, index):
    async with semaphore:
        try:
            if index == 4:
                raise RuntimeError("Simulated single call failure")
            res = await client.chat.completions.create(
                model=GEMINI_MODEL,
                messages=[{"role": "user", "content": question}],
                max_tokens=40,
            )
            return res.choices[0].message.content.strip()
        except Exception as e:
            return f"ERROR on Q{index}: {e}"


async def run_async_benchmark():
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        print("Skipping live async benchmark (GEMINI_API_KEY not set).")
        return

    client = AsyncOpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
    questions = [f"Give one short tip for Python devs (#{i})" for i in range(1, 11)]

    t0 = time.perf_counter()
    seq_results = []
    for i, q in enumerate(questions, 1):
        sem = asyncio.Semaphore(1)
        seq_results.append(await ask_question(client, sem, q, i))
    seq_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    sem = asyncio.Semaphore(3)
    par_results = await asyncio.gather(
        *(ask_question(client, sem, q, i) for i, q in enumerate(questions, 1))
    )
    par_time = time.perf_counter() - t1

    print(f"\nSequential: {seq_time:.2f} s | Parallel (limit 3): {par_time:.2f} s")
    print(f"Completed {len([r for r in par_results if not r.startswith('ERROR')])}/{len(par_results)} calls cleanly.")


if __name__ == "__main__":
    run_retry_demo()
    asyncio.run(run_async_benchmark())

"""
Exponential backoff and jitter (4 lines):
1. Exponential backoff doubles the wait time after each failed attempt (e.g., 1s, 2s, 4s, 8s).
2. This gives an overloaded API breathing room instead of hammering it immediately.
3. Jitter adds a small random delay to each retry wait time.
4. That prevents many failing clients from retrying at the exact same second (thundering herd).
"""