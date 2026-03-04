from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pymongo import MongoClient
import certifi

load_dotenv()

app = FastAPI(title="StudyBot API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── MongoDB Connection ─────────────────────────────────────────────────────────
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
mongo_client = MongoClient(MONGO_URI, tlsCAFile=certifi.where())
db = mongo_client["studybot_db"]
sessions_col = db["sessions"]

# ── Groq LLM ───────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

STUDY_SYSTEM_PROMPT = """You are StudyBot — a friendly, encouraging, and highly knowledgeable academic assistant.
Your mission is to help students learn effectively. You:
- Explain concepts clearly with analogies and real-world examples
- Break complex topics into digestible, numbered steps
- Generate quizzes (3-5 MCQs) and flashcards on request
- Provide topic summaries using bullet points
- Support all subjects: Math, Science, History, Literature, Programming, Languages, and more
- Keep a warm, motivating tone
- Always end with a follow-up question or a helpful tip
Format responses with markdown (bold, bullets, code blocks) when it adds clarity."""

# ── Schemas ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    reply: str
    session_id: str

# ── DB Helpers ─────────────────────────────────────────────────────────────────
def get_history(session_id: str) -> list:
    session = sessions_col.find_one({"session_id": session_id})
    return session.get("messages", []) if session else []

def save_message(session_id: str, role: str, content: str):
    sessions_col.update_one(
        {"session_id": session_id},
        {
            "$push": {
                "messages": {
                    "role": role,
                    "content": content,
                    "timestamp": datetime.utcnow().isoformat()
                }
            },
            "$setOnInsert": {
                "session_id": session_id,
                "created_at": datetime.utcnow().isoformat()
            }
        },
        upsert=True
    )

def build_messages(history: list, user_message: str) -> list:
    msgs = [SystemMessage(content=STUDY_SYSTEM_PROMPT)]
    for msg in history[-10:]:
        if msg["role"] == "user":
            msgs.append(HumanMessage(content=msg["content"]))
        else:
            msgs.append(AIMessage(content=msg["content"]))
    msgs.append(HumanMessage(content=user_message))
    return msgs

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "StudyBot API is running 🎓", "version": "2.0.0"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set in .env")
    try:
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="llama-3.3-70b-versatile",
            temperature=0.7,
        )
        history = get_history(req.session_id)
        messages = build_messages(history, req.message)
        response = llm.invoke(messages)
        reply = response.content

        save_message(req.session_id, "user", req.message)
        save_message(req.session_id, "assistant", reply)

        return ChatResponse(reply=reply, session_id=req.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}")
def get_session_history(session_id: str):
    messages = get_history(session_id)
    return {"session_id": session_id, "messages": messages}

@app.delete("/history/{session_id}")
def clear_session(session_id: str):
    sessions_col.delete_one({"session_id": session_id})
    return {"message": "Session cleared successfully"}