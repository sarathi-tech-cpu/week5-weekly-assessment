import os
import secrets
import uuid
from typing import Dict, List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:8000",
]


class Settings:
    def __init__(self):
        self.app_api_key = os.getenv("APP_API_KEY", "week5_secret_key")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self.gemini_base_url = os.getenv(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self.max_message_len = 2000


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def generate_reply(self, history: List[Dict[str, str]]) -> str:
        if not self.settings.gemini_api_key:
            return "Demo reply (add GEMINI_API_KEY in .env for live responses)."
        client = OpenAI(
            api_key=self.settings.gemini_api_key,
            base_url=self.settings.gemini_base_url,
        )
        res = client.chat.completions.create(
            model=self.settings.gemini_model,
            messages=history,
        )
        return res.choices[0].message.content


class SessionStore:
    def __init__(self):
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def create(self) -> str:
        sid = uuid.uuid4().hex[:8]
        self.sessions[sid] = []
        return sid

    def exists(self, sid: str) -> bool:
        return sid in self.sessions

    def add_message(self, sid: str, role: str, content: str):
        self.sessions[sid].append({"role": role, "content": content})

    def get_messages(self, sid: str) -> List[Dict[str, str]]:
        return self.sessions[sid]


_settings = Settings()
_store = SessionStore()
_llm = LLMClient(_settings)


def get_settings() -> Settings:
    return _settings


def get_store() -> SessionStore:
    return _store


def get_llm() -> LLMClient:
    return _llm


def verify_api_key(
    x_api_key: str = Header(None),
    settings: Settings = Depends(get_settings),
):
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing x-api-key header")
    if not secrets.compare_digest(x_api_key, settings.app_api_key):
        raise HTTPException(status_code=403, detail="Invalid x-api-key header")
    return x_api_key


app = FastAPI(title="Task 4 Secured Chat Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["x-api-key", "Content-Type"],
)


@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.status_code, "message": exc.detail}},
    )


class SessionResponse(BaseModel):
    session_id: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str


class MessagesResponse(BaseModel):
    session_id: str
    messages: List[Dict[str, str]]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/sessions", response_model=SessionResponse)
async def create_session(
    api_key: str = Depends(verify_api_key),
    store: SessionStore = Depends(get_store),
):
    return SessionResponse(session_id=store.create())


@app.post("/sessions/{session_id}/chat", response_model=ChatResponse)
async def chat(
    session_id: str,
    body: ChatRequest,
    api_key: str = Depends(verify_api_key),
    store: SessionStore = Depends(get_store),
    llm: LLMClient = Depends(get_llm),
):
    if not store.exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    if len(body.message) > 2000:
        raise HTTPException(status_code=413, detail="Message too long")

    store.add_message(session_id, "user", body.message)
    try:
        reply = llm.generate_reply(store.get_messages(session_id))
    except Exception:
        raise HTTPException(status_code=502, detail="LLM service unavailable")

    store.add_message(session_id, "assistant", reply)
    return ChatResponse(session_id=session_id, reply=reply)


@app.get("/sessions/{session_id}/messages", response_model=MessagesResponse)
async def get_messages(
    session_id: str,
    api_key: str = Depends(verify_api_key),
    store: SessionStore = Depends(get_store),
):
    if not store.exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return MessagesResponse(session_id=session_id, messages=store.get_messages(session_id))