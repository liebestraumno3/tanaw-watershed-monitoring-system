from slowapi import Limiter
from slowapi.util import get_remote_address

# Shared limiter instance across the app. IP-based — good enough for a
# thesis-scale deployment; revisit if this ever sits behind a shared
# NAT/proxy where many real users share one IP.
limiter = Limiter(key_func=get_remote_address)
