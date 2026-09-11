from fastapi import FastAPI
from app.api.routers import dashboard

app = FastAPI()
print("app.routes before include:", len(list(app.routes)))
print("app.router.routes before include:", len(app.router.routes))

app.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
print("app.routes after include:", len(list(app.routes)))
print("app.router.routes after include:", len(app.router.routes))
for i, route in enumerate(app.router.routes):
    p = getattr(route, "path", None)
    m = getattr(route, "methods", None)
    print(f"  [{i}] {type(route).__name__}: path={p} methods={m}")

import sys
sys.path.insert(0, ".")
from app.main import app as main_app
print("\n=== main_app routes ===")
print("len(list(main_app.routes)):", len(list(main_app.routes)))
print("len(main_app.router.routes):", len(main_app.router.routes))
for i, route in enumerate(main_app.router.routes):
    p = getattr(route, "path", None)
    m = getattr(route, "methods", None)
    tn = type(route).__name__
    print(f"  [{i:2d}] {tn:20s} methods={str(m):20s} path={p}")
