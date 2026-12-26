import json
import os
from datetime import date

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from task1.sdk_calls import (
    GEMINI_MODEL,
    LOG_FILE,
    MAX_TOKENS_LIMIT,
    calculate_cost,
    count_tokens,
    get_gemini_client,
    log_usage,
)

load_dotenv()

app = FastAPI(title="Task 1 Streaming API")


class ChatPrompt(BaseModel):
    prompt: str


def sse_stream(prompt):
    messages = [{"role": "user", "content": prompt}]
    prompt_tokens = count_tokens(messages, GEMINI_MODEL)
    if prompt_tokens > MAX_TOKENS_LIMIT:
        raise HTTPException(status_code=413, detail="Prompt exceeds token limit")

    client = get_gemini_client()
    stream = client.chat.completions.create(model=GEMINI_MODEL, messages=messages, stream=True)
    collected = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            collected.append(delta)
            yield f"data: {json.dumps({'token': delta})}\n\n"

    completion_tokens = count_tokens([{"role": "assistant", "content": "".join(collected)}], GEMINI_MODEL)
    cost = calculate_cost(GEMINI_MODEL, prompt_tokens, completion_tokens)
    log_usage(GEMINI_MODEL, prompt_tokens, completion_tokens, cost)
    yield "data: [DONE]\n\n"


@app.post("/chat/stream")
def chat_stream(body: ChatPrompt):
    return StreamingResponse(sse_stream(body.prompt), media_type="text/event-stream")


@app.get("/usage")
def get_usage():
    today = str(date.today())
    total_tokens = 0
    total_cost = 0.0
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("date") == today:
                    total_tokens += row.get("total_tokens", 0)
                    total_cost += row.get("cost", 0.0)
    return {"date": today, "total_tokens": total_tokens, "total_cost": round(total_cost, 6)}