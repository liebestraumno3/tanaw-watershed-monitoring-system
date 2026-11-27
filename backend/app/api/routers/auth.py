from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.core.enums import Office
from app.core.rate_limit import extract_client_ip, login_rate_limiter
from app.core.security import create_access_token, hash_password, verify_password
from app.db.session import get_db
from app.models.models import User
from app.schemas.auth import (
    ChangePasswordRequest,
    ChangePasswordResponse,
    LoginRequest,
    LoginResponse,
    UserCreate,
    UserOut,
    UserUpdate,
)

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


def require_province_admin(current_user: User = Depends(get_current_user)) -> User:
    """Require a province-wide administrator (role == 'admin' and municipality is None)."""
    if current_user.role != "admin" or current_user.municipality is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Province-wide admin permission is required",
        )
    return current_user


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    client_ip = extract_client_ip(request)
    normalized_email = payload.email.strip().lower()
    rate_key = (client_ip, normalized_email)

    allowed, retry_after = login_rate_limiter.check_and_record(rate_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    user = db.query(User).filter(func.lower(User.email) == normalized_email).first()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    # Clear the bucket on valid login so legitimate traffic and tests are never throttled.
    login_rate_limiter.clear(rate_key)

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


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    """Return the authenticated user's profile without sensitive credentials."""
    return current_user


@router.post("/change-password", response_model=ChangePasswordResponse)
def change_password(
    payload: ChangePasswordRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Allow an authenticated user to rotate their own password."""
    if not verify_password(payload.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect",
        )
    current_user.hashed_password = hash_password(payload.new_password)
    db.commit()
    return ChangePasswordResponse(status="password_updated")


@router.get("/users", response_model=list[UserOut])
def list_users(
    db: Session = Depends(get_db),
    _: User = Depends(require_province_admin),
):
    """List all user accounts (province-wide administrators only)."""
    return db.query(User).order_by(User.id.asc()).all()


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_province_admin),
):
    """Create a new user account (province-wide administrators only)."""
    normalized_email = payload.email.strip().lower()
    existing = db.query(User).filter(func.lower(User.email) == normalized_email).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists",
        )

    user = User(
        name=payload.name,
        email=normalized_email,
        office=payload.office,
        municipality=payload.municipality,
        role=payload.role,
        phone=payload.phone,
        hashed_password=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(
    user_id: int,
    payload: UserUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_province_admin),
):
    """Update an existing user account (province-wide administrators only)."""
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one field must be provided for update",
        )

    for required_field in ("name", "email", "office", "role", "password"):
        if required_field in updates and updates[required_field] is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"{required_field} cannot be null",
            )

    if "email" in updates:
        normalized_email = str(updates["email"]).strip().lower()
        duplicate = (
            db.query(User)
            .filter(func.lower(User.email) == normalized_email, User.id != user_id)
            .first()
        )
        if duplicate is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A user with this email already exists",
            )
        user.email = normalized_email

    if "name" in updates:
        user.name = updates["name"]
    if "office" in updates:
        user.office = updates["office"]
    if "municipality" in updates:
        user.municipality = updates["municipality"]
    if "role" in updates:
        user.role = updates["role"]
    if "phone" in updates:
        user.phone = updates["phone"]
    if "password" in updates:
        user.hashed_password = hash_password(updates["password"])

    db.commit()
    db.refresh(user)
    return user
