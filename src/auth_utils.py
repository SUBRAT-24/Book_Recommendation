"""
JWT Authentication, Secure Password Hashing, and Role-Based Access Control (RBAC).
Never exposes password hashes, salts, or signing secrets.
"""
import os
import secrets
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import jwt
from fastapi import Depends, HTTPException, Header

from src.config import DB_PATH, PROCESSED_DATA_DIR

JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 72
SECRET_FILE = PROCESSED_DATA_DIR / ".jwt_secret"


def _get_jwt_secret() -> str:
    """Resolve JWT signing secret from environment variable or persisted local keyfile."""
    env_secret = os.environ.get("BOOKVERSE_JWT_SECRET")
    if env_secret and len(env_secret) >= 16:
        return env_secret
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    if SECRET_FILE.exists():
        val = SECRET_FILE.read_text(encoding="utf-8").strip()
        if len(val) >= 16:
            return val
    generated = secrets.token_urlsafe(48)
    SECRET_FILE.write_text(generated, encoding="utf-8")
    return generated


def create_access_token(user_id: int, username: str, role: str = "user") -> str:
    """Generate a signed JWT access token."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "iat": now,
        "exp": now + timedelta(hours=JWT_EXPIRY_HOURS),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Verify signature & expiry and return decoded JWT claims."""
    try:
        return jwt.decode(token, _get_jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session expired. Please sign in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid authentication token.")


def get_optional_current_user(authorization: Optional[str] = Header(None)) -> Optional[Dict[str, Any]]:
    """Return decoded JWT user claims if Bearer token is provided, else None."""
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    claims = decode_access_token(parts[1])
    return {
        "user_id": int(claims["sub"]),
        "username": claims.get("username", ""),
        "role": claims.get("role", "user"),
    }


def require_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    """FastAPI dependency requiring a valid authenticated JWT Bearer token."""
    if not authorization:
        raise HTTPException(status_code=401, detail="Authentication required.")
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="Invalid Authorization header format.")
    claims = decode_access_token(parts[1])
    return {
        "user_id": int(claims["sub"]),
        "username": claims.get("username", ""),
        "role": claims.get("role", "user"),
    }


def require_admin_user(current_user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    """FastAPI dependency restricting route strictly to administrator accounts."""
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Administrator privileges required.")
    return current_user
