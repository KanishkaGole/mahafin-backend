import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
from rag_copilot import MaharashtraFiscalCopilot

# Initialize FastAPI App
app = FastAPI(
    title="Maharashtra Fiscal Policy Copilot API",
    description="FastAPI backend wrapping the Gemini-powered RAG Copilot Class"
)

# Enable CORS for cross-origin access (e.g., Vercel, Localhost, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Copilot instance
api_key = os.environ.get("GOOGLE_API_KEY")
copilot = MaharashtraFiscalCopilot(
    index_dir="faiss_index",
    api_key=api_key,
    model_name="gemini-3.5-flash-lite"
)

# Define Request Schemas
class ChatRequest(BaseModel):
    query: str
    persona: str = "Citizen"

class NeutralizeRequest(BaseModel):
    headline: str

class MemoRequest(BaseModel):
    sim_results: Dict[str, Any]

# Endpoints
@app.get("/")
def health_check():
    return {"status": "ok", "project": "Maharashtra Fiscal Policy AI Copilot"}

@app.post("/api/chat")
def chat_copilot(req: ChatRequest):
    try:
        answer, sources = copilot.ask_copilot(req.query, persona=req.persona)
        return {"answer": answer, "sources": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/neutralize")
def neutralize_headline(req: NeutralizeRequest):
    try:
        verdict, sources = copilot.neutralize_headline(req.headline)
        return {"verdict": verdict, "sources": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/memo")
def generate_memo(req: MemoRequest):
    try:
        memo = copilot.generate_policy_memo(req.sim_results)
        return {"memo": memo}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
