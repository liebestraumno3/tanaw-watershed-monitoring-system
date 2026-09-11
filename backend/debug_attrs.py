import sys
from app.main import app

for i, r in enumerate(app.router.routes):
    tn = type(r).__name__
    if tn == "_IncludedRouter":
        print(f"[{i}] {tn}:")
        for attr in sorted(set(dir(r)) - set(dir(object))):
            if not attr.startswith("__"):
                v = getattr(r, attr)
                if not callable(v):
                    print(f"    .{attr} = {type(v).__name__} {str(v)[:80]}")
        # Try common include patterns
        if hasattr(r, "app") and hasattr(r.app, "routes"):
            inner = r.app.routes
            print(f"    -> r.app.routes has {len(inner)} entries")
            for j, rr in enumerate(inner):
                print(f"       [{j}] {type(rr).__name__} path={getattr(rr,'path',None)} methods={getattr(rr,'methods',None)}")
        if hasattr(r, "router") and hasattr(r.router, "routes"):
            inner = r.router.routes
            print(f"    -> r.router.routes has {len(inner)} entries")
        print()
    elif tn == "APIRoute" or tn == "Route":
        if i < 10:
            print(f"[{i}] {tn} path={getattr(r,'path',None)} methods={getattr(r,'methods',None)}")
