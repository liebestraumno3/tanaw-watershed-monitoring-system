from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routers import auth, watershed

app = FastAPI(title="TANAW API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(watershed.router, prefix="/watershed", tags=["watershed"])


@app.get("/health")
def health():
    return {"status": "ok"}
