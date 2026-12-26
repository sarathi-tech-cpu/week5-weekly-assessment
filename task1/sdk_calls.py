import json
import os
import time
from datetime import date

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MAX_TOKENS_LIMIT = int(os.getenv("MAX_INPUT_TOKENS", "1000"))
LOG_FILE = "usage_log.jsonl"

PRICING = {
    GEMINI_MODEL: (0.10 / 1_000_000, 0.40 / 1_000_000),
}


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in .env")
    return OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)


def count_tokens(messages, model=GEMINI_MODEL):
    try:
        enc = tiktoken.encoding_for_model("gpt-4o-mini")
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    total = 0
    for msg in messages:
        total += 4
        for value in msg.values():
            total += len(enc.encode(str(value)))
    return total + 2


def calculate_cost(model, prompt_tokens, completion_tokens):
    in_rate, out_rate = PRICING.get(model, (0.10 / 1_000_000, 0.40 / 1_000_000))
    return round((prompt_tokens * in_rate) + (completion_tokens * out_rate), 6)


def log_usage(model, prompt_tokens, completion_tokens, cost):
    entry = {
        "date": str(date.today()),
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost": cost,
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def ask_openai(prompt):
    messages = [{"role": "user", "content": prompt}]
    est_tokens = count_tokens(messages, GEMINI_MODEL)
    if est_tokens > MAX_TOKENS_LIMIT:
        raise ValueError(f"Request too large: {est_tokens} tokens (limit {MAX_TOKENS_LIMIT})")

    client = get_gemini_client()
    res = client.chat.completions.create(model=GEMINI_MODEL, messages=messages)
    answer = res.choices[0].message.content
    prompt_t = res.usage.prompt_tokens if res.usage else est_tokens
    comp_t = res.usage.completion_tokens if res.usage else count_tokens([{"role": "assistant", "content": answer}])
    cost = calculate_cost(GEMINI_MODEL, prompt_t, comp_t)
    log_usage(GEMINI_MODEL, prompt_t, comp_t, cost)
    print(f"[OpenAI-SDK / Gemini] Model: {GEMINI_MODEL} | Tokens: {prompt_t + comp_t} | Cost: ${cost}")
    print(answer)
    return answer


def ask_claude(prompt, system="You are a concise backend assistant."):
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not anthropic_key:
        print("[Claude] ANTHROPIC_API_KEY not set. Skipping Anthropic call.")
        return None
    from anthropic import Anthropic
    client = Anthropic(api_key=anthropic_key)
    res = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=300,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = res.content[0].text
    print(f"[Claude] Tokens: {res.usage.input_tokens + res.usage.output_tokens}")
    print(answer)
    return answer


def benchmark_streaming(prompt):
    client = get_gemini_client()
    messages = [{"role": "user", "content": prompt}]

    t0 = time.perf_counter()
    client.chat.completions.create(model=GEMINI_MODEL, messages=messages)
    non_stream_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    stream = client.chat.completions.create(model=GEMINI_MODEL, messages=messages, stream=True)
    ttft = None
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if ttft is None:
                ttft = time.perf_counter() - t1
    print(f"Non-streaming: first output after {non_stream_time:.2f} s | Streaming: first token after {ttft:.2f} s")


if __name__ == "__main__":
    prompt = "Explain FastAPI StreamingResponse in 2 sentences."
    ask_openai(prompt)
    ask_claude(prompt)
    benchmark_streaming(prompt)