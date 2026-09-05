from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from app.api.routers import auth, watershed, alerts, events, dam_levels, flood_reports, scenes
from app.core.rate_limit import limiter

app = FastAPI(title="TANAW API", version="0.1.0")

app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Too many login attempts. Please wait a minute and try again."},
    )


# Only these origins may call the API from a browser. Add your deployed
# frontend URL here once hosted (e.g. Vercel) — never leave this as "*"
# for a system handling government data.
ALLOWED_ORIGINS = [
    "http://localhost:4200",
    "http://127.0.0.1:4200",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(watershed.router, prefix="/watershed", tags=["watershed"])
app.include_router(alerts.router, prefix="/alerts", tags=["alerts"])
app.include_router(events.router, prefix="/events", tags=["events"])
app.include_router(dam_levels.router, prefix="/dam-levels", tags=["dam-levels"])
app.include_router(flood_reports.router, prefix="/flood-reports", tags=["flood-reports"])
app.include_router(scenes.router, prefix="/scenes", tags=["scenes"])


@app.get("/health")
def health():
    return {"status": "ok"}
