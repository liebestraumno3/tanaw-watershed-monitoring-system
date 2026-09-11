from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.models import User
from app.schemas.auth import LoginRequest, LoginResponse
from app.core.security import verify_password, create_access_token
from app.core.enums import Office

router = APIRouter()


_OFFICE_TO_CHEATSHEET_ROLE = {
    Office.PDRRMO: "pdrrmo",
    Office.DRRMO: "municipal_drrmo",
    Office.DENR: "denr",
}


def _map_office_to_role(user: User) -> str:
    """
    Map the persisted Office enum (PDRRMO / DRRMO / DENR) onto the
    cheatsheet §2 Screen 1 role string: ``pdrrmo | municipal_drrmo | denr``.

    The internal ``user.role`` column ("admin" / "viewer") is intentionally
    preserved for RBAC and is *not* exposed in the login payload — the
    frontend Screen 1 only needs the cheatsheet enum value.

    Note (provisional): cheatsheet §2.2 flags DENR permission matrix as
    provisional pending the Sir Kevin interview. We currently map
    Office.DENR → "denr" with the same access scope as PDRRMO.
    """
    return _OFFICE_TO_CHEATSHEET_ROLE.get(
        user.office,
        user.office.value if hasattr(user.office, "value") else str(user.office),
    )


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    municipality_value = user.municipality.value if user.municipality else None

    token = create_access_token({
        "sub": str(user.id),
        "office": user.office.value,
        "role": user.role,
        "municipality": municipality_value,
    })

    return LoginResponse(
        access_token=token,
        role=_map_office_to_role(user),
        municipality=municipality_value,
    )
