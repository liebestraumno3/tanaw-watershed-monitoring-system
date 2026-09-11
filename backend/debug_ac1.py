import sys
from app.main import app

def all_leaf_paths(routes, prefix=""):
    out = set()
    for r in routes:
        tn = type(r).__name__
        if tn == "_IncludedRouter":
            nested = getattr(r, "routes", None) or getattr(getattr(r, "router", None), "routes", [])
            sub_prefix = prefix + (getattr(r, "path", "") or "")
            out |= all_leaf_paths(nested, sub_prefix)
        elif hasattr(r, "path") and r.path is not None:
            out.add(prefix + r.path)
        elif hasattr(r, "mount_path") and r.mount_path:
            nested = getattr(r, "routes", []) or getattr(getattr(r, "app", None), "routes", [])
            out |= all_leaf_paths(nested, prefix + r.mount_path)
    return out
      
routes = all_leaf_paths(app.router.routes)
print("Leaf routes found:", sorted(routes))
print("Count =", len(routes))

expected_no_params = ["/auth/login","/dashboard/summary","/dashboard/map",
    "/imagery/timeline","/events","/notifications/simulate",
    "/public/about","/alerts/summary","/dam-levels","/flood-reports",
    "/scenes","/watershed","/health"]
expected_any = ["/auth/login","/dashboard/summary","/dashboard/map",
    "/imagery/before-after/","/imagery/timeline","/events","/events/",
    "/notifications/simulate","/notifications/preview/","/public/about",
    "/alerts/summary","/alerts/","/dam-levels","/flood-reports",
    "/scenes","/scenes/","/watershed","/health"]

missing_flat = [p for p in expected_no_params if p not in routes]
print("\nMissing non-param (exact match):", missing_flat)
missing_partial = [p for p in expected_any if not any(r.startswith(p) or p in r for r in routes)]
print("Missing (prefix-match check, incl param routes):", missing_partial)
assert not missing_partial, f"Missing: {missing_partial}"
print("\nAC-1 OK (recursive enumeration compatible with FastAPI 0.141 _IncludedRouter)")
