"""
Minimal audit logging — writes to console/log file for now.

TODO (before production): move this to a real `audit_logs` table
(user_id, action, ip_address, timestamp) so PDRRMO/DENR admins can
actually query "who logged in when" instead of grepping server logs.
Flag this as a real requirement for a government-facing system, not
just nice-to-have — worth its own Alembic migration later.
"""
import logging

logger = logging.getLogger("tanaw.audit")
logging.basicConfig(level=logging.INFO)


def log_login_attempt(email: str, ip: str, success: bool):
    status = "SUCCESS" if success else "FAILED"
    logger.info(f"LOGIN {status} — email={email} ip={ip}")
