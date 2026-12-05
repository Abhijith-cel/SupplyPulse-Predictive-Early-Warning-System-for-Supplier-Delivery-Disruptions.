"""Module 1 - Pydantic models for the authentication and user-management endpoints."""
import datetime as dt
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

RoleName = Literal["Admin", "Manager", "Viewer"]


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    user_id: int
    username: str
    role: RoleName
    full_name: Optional[str] = None
    is_active: bool = True
    created_at: Optional[dt.datetime] = None
    last_login_at: Optional[dt.datetime] = None
    locked: bool = False


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="seconds until the token expires")
    user: UserRead


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)
    role: RoleName
    full_name: Optional[str] = Field(default=None, max_length=100)


class UserUpdate(BaseModel):
    """Any of: role, is_active (false = deactivate), new_password (administrator reset), full_name."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    role: Optional[RoleName] = None
    is_active: Optional[bool] = None
    new_password: Optional[str] = Field(default=None, min_length=1, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=100)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class ActivityRead(BaseModel):
    log_id: int
    created_at: dt.datetime
    user_id: Optional[int] = None
    username: Optional[str] = None
    action: str
    entity_type: Optional[str] = None
    entity_id: Optional[str] = None
    details: Optional[str] = None
    success: bool
    source: str


class AlertStatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["OPEN", "ACKNOWLEDGED", "RESOLVED"]
