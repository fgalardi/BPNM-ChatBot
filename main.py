from fastapi import FastAPI, Request
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from rag_pipeline import graph

app = FastAPI()

# Serve la cartella static (contenente index.html)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve index.html come homepage
@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")

# Middleware CORS (aggiorna per deploy)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # accetta richieste da ovunque (anche da browser)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modello input
class Query(BaseModel):
    question: str

# Endpoint di risposta
@app.post("/ask")
async def ask_question(query: Query):
    state = {"question": query.question}
    result = graph.invoke(state)
    return {"answer": result["answer"]}

if __name__ == "__main__":
    import uvicorn
    import os

    port = int(os.environ.get("PORT", 10000))  # 10000 solo per esecuzioni locali
    uvicorn.run("main:app", host="0.0.0.0", port=port)

