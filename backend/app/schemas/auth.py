from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.core.enums import Municipality, Office


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class LoginResponse(BaseModel):
    access_token: str
    role: str
    municipality: Optional[str] = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    office: Office
    municipality: Optional[Municipality] = None
    role: str
    phone: Optional[str] = None


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=10)

    @field_validator("new_password")
    @classmethod
    def _validate_non_blank_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("New password must not be blank")
        return value


class ChangePasswordResponse(BaseModel):
    status: str


class UserCreate(BaseModel):
    name: str = Field(..., min_length=1)
    email: EmailStr
    password: str = Field(..., min_length=10)
    office: Office
    municipality: Optional[Municipality] = None
    role: Literal["admin", "reviewer", "viewer"] = "viewer"
    phone: Optional[str] = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Name must not be blank")
        return cleaned

    @field_validator("password")
    @classmethod
    def _validate_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Password must not be blank")
        return value


class UserUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1)
    email: Optional[EmailStr] = None
    office: Optional[Office] = None
    municipality: Optional[Municipality] = None
    role: Optional[Literal["admin", "reviewer", "viewer"]] = None
    phone: Optional[str] = None
    password: Optional[str] = Field(None, min_length=10)

    @field_validator("name")
    @classmethod
    def _validate_optional_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Name must not be blank")
        return cleaned

    @field_validator("password")
    @classmethod
    def _validate_optional_password(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Password must not be blank")
        return value
