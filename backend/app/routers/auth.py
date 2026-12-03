"""Auth: argon2 password hashing + HMAC-signed bearer tokens.

No JWT library is added for this: a signed `payload.signature` token with an
expiry is enough for one service, and it uses only the standard library.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..db.models import User
from ..db.session import get_session
from ..schemas.auth import LoginIn, TokenOut, UserCreate, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])
_hasher = PasswordHasher()
_bearer = HTTPBearer(auto_error=False)
_UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(user_id: int, settings: Settings) -> str:
    payload = _b64e(json.dumps({"sub": user_id, "exp": int(time.time()) + settings.token_ttl_hours * 3600}).encode())
    signature = _b64e(hmac.new(settings.secret_key.encode(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{signature}"


def _decode_token(token: str, settings: Settings) -> int:
    try:
        payload, signature = token.split(".")
        expected = _b64e(hmac.new(settings.secret_key.encode(), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            raise ValueError("bad signature")
        data = json.loads(_b64d(payload))
        if int(data["exp"]) < time.time():
            raise ValueError("token expired")
        return int(data["sub"])
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token", headers=_UNAUTHORIZED)


def get_current_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
                     session: Session = Depends(get_session),
                     settings: Settings = Depends(get_settings)) -> User:
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "authentication required", headers=_UNAUTHORIZED)
    user = session.get(User, _decode_token(credentials.credentials, settings))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user not found or inactive", headers=_UNAUTHORIZED)
    return user


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(payload: UserCreate, session: Session = Depends(get_session)) -> User:
    email = payload.email.strip().lower()
    if session.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "email already registered")
    # first account bootstraps the workspace as admin
    role = "admin" if session.scalar(select(func.count()).select_from(User)) == 0 else "clinician"
    user = User(email=email, full_name=payload.full_name, role=role, password_hash=_hasher.hash(payload.password))
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
def login(payload: LoginIn, session: Session = Depends(get_session), settings: Settings = Depends(get_settings)) -> TokenOut:
    user = session.scalar(select(User).where(User.email == payload.email.strip().lower()))
    try:
        if user is None:
            raise VerifyMismatchError()
        _hasher.verify(user.password_hash, payload.password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong email or password", headers=_UNAUTHORIZED)
    if not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user is inactive", headers=_UNAUTHORIZED)
    return TokenOut(access_token=create_token(user.id, settings))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> User:
    return user
