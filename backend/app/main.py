from fastapi import FastAPI, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
app = FastAPI(title="Support Suite", version="1.0.0")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = faiss.IndexFlatIP(384); kb = []
class Ingest(BaseModel): text:str
class Ask(BaseModel): q:str
@app.post("/ingest")
def ingest(inp: Ingest):
    kb.append(inp.text); import numpy as np
    X = model.encode([inp.text], normalize_embeddings=True).astype("float32"); index.add(X)
    return {"kb": len(kb)}
@app.post("/ask")
def ask(inp: Ask):
    if index.ntotal==0: return {"answer":"KB empty"}
    import numpy as np
    q = model.encode([inp.q], normalize_embeddings=True).astype("float32")
    D,I = index.search(q,3); ctx="\n".join(kb[i] for i in I[0]); return {"answer": f"{ctx[:500]}..."}
@app.post("/hooks/slack")
async def slack(_:Request): return {"ok":True}
@app.post("/hooks/whatsapp")
async def whatsapp(_:Request): return {"ok":True}
