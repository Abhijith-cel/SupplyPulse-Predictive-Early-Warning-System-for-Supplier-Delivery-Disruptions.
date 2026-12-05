"""Authentication endpoints: login, current user, and role-check dependencies."""
import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import DUMMY_HASH, create_access_token, decode_access_token, verify_password
from app.database.session import get_db
from app.models.entities import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")
auth_router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    user_id: int
    username: str
    role: str


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    unauthorized = HTTPException(status_code=401, detail="Invalid or expired token.",
                                 headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = decode_access_token(token)
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise unauthorized
    user = db.get(User, user_id)
    if user is None:
        raise unauthorized
    return user


def require_roles(*roles: str):
    """Use as a dependency:  Depends(require_roles("Admin", "Manager"))"""
    def checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="You do not have permission for this action.")
        return user
    return checker


@auth_router.post("/login", response_model=Token, summary="Log in and get an access token")
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == form.username.strip()))
    ok = verify_password(form.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not ok:
        raise HTTPException(status_code=401, detail="Incorrect username or password.",
                            headers={"WWW-Authenticate": "Bearer"})
    return Token(access_token=create_access_token(user.user_id, user.username, user.role))


@auth_router.get("/me", response_model=UserOut, summary="Current logged-in user")
def me(user: User = Depends(get_current_user)):
    return user