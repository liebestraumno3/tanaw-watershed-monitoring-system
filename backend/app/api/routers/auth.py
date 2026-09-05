from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.models import User
from app.schemas.auth import LoginRequest, LoginResponse
from app.core.security import verify_password, create_access_token
from app.core.rate_limit import limiter
from app.core.audit import log_login_attempt

router = APIRouter()


@router.post("/login", response_model=LoginResponse)
@limiter.limit("5/minute")
def login(request: Request, payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()

    if not user or not verify_password(payload.password, user.hashed_password):
        log_login_attempt(payload.email, request.client.host, success=False)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    log_login_attempt(payload.email, request.client.host, success=True)

    token = create_access_token({
        "sub": str(user.id),
        "office": user.office.value,
        "role": user.role,
        "municipality": user.municipality.value if user.municipality else None,
    })

    return LoginResponse(
        access_token=token,
        office=user.office.value,
        role=user.role,
        municipality=user.municipality.value if user.municipality else None,
    )
