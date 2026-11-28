"""
Authentication & Profile Management Routes (`/api/auth`).
Handles user registration, JWT token login, protected profile updates,
onboarding preferences, and secure password changes.
"""
import re
import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.auth_utils import create_access_token, require_current_user
from src.config import DB_PATH
from src.db import authenticate_user, create_user_account, get_user_rated_books, upsert_user_rating
from src.db_ops import (
    add_book_to_wishlist,
    change_user_password,
    get_user_profile_and_prefs,
    record_user_interaction,
    update_user_profile_and_prefs,
)
from src.engine_state import get_engine, sync_user_cbf_profile, top_cbf_terms_for_user

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterRequest(BaseModel):
    display_name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=150)
    password: str = Field(..., min_length=6, max_length=128)
    username: Optional[str] = Field(None, min_length=2, max_length=40)
    onboarding_books: List[int] = Field(default_factory=list)


class LoginRequest(BaseModel):
    identifier: Optional[str] = Field(None, description="Email or username")
    email: Optional[str] = Field(None, description="Optional explicit email field")
    password: Optional[str] = Field(None)
    reader_id: Optional[int] = Field(None, description="Optional dataset demo reader ID")


class ProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = Field(None, min_length=2, max_length=80)
    email: Optional[str] = Field(None, min_length=5, max_length=150)
    favourite_genres: Optional[List[str]] = None
    favourite_authors: Optional[List[str]] = None
    preferred_categories: Optional[List[str]] = None
    reading_interests: Optional[List[str]] = None
    onboarding_completed: Optional[bool] = None
    onboarding_books: Optional[List[int]] = None


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=6, max_length=128)


@router.post("/register")
def register_user(payload: RegisterRequest):
    """Register a new user, hash password securely, persist to DB, and return JWT token."""
    email = payload.email.strip().lower()
    if not EMAIL_REGEX.match(email):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")

    raw_username = (payload.username or email.split("@")[0]).strip().lower()
    clean_username = re.sub(r"[^a-z0-9_]", "_", raw_username)[:36] or "reader"

    engine = get_engine()
    try:
        user = create_user_account(
            username=clean_username,
            display_name=payload.display_name.strip(),
            email=email,
            password=payload.password,
            role="user",
            db_path=DB_PATH,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="An account with this email or username already exists.")

    uid = int(user["user_id"])
    for bid in payload.onboarding_books[:5]:
        upsert_user_rating(uid, int(bid), 5.0, db_path=DB_PATH)
        try:
            add_book_to_wishlist(uid, int(bid), db_path=DB_PATH)
        except Exception:
            pass
        record_user_interaction(uid, int(bid), "high_rating", db_path=DB_PATH)
        engine["beh_engine"].log_event(uid, int(bid), "high_rating")

    sync_user_cbf_profile(uid, engine)
    profile = get_user_profile_and_prefs(uid, db_path=DB_PATH)
    token = create_access_token(uid, user["username"], role=user["role"])

    return {
        "status": "registered",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            **profile,
            "account_type": "registered",
            "ratings_count": len(payload.onboarding_books[:5]),
            "top_taste_terms": top_cbf_terms_for_user(uid, engine),
        },
    }


@router.post("/login")
def login_user(payload: LoginRequest):
    """Authenticate by email/username & password (or dataset demo reader_id) and issue JWT token."""
    engine = get_engine()

    if payload.reader_id is not None:
        uid = int(payload.reader_id)
        rated = get_user_rated_books(uid, db_path=DB_PATH)
        if not rated and uid not in engine["cf_model"].user2idx:
            raise HTTPException(status_code=404, detail=f"Reader ID #{uid} not found.")
        token = create_access_token(uid, f"reader_{uid}", role="user")
        return {
            "status": "authenticated",
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "user_id": uid,
                "username": f"reader_{uid}",
                "display_name": f"Reader #{uid}",
                "email": f"reader_{uid}@dataset.local",
                "role": "user",
                "account_type": "dataset_reader",
                "ratings_count": len(rated),
                "preferences": {
                    "favourite_genres": [],
                    "favourite_authors": [],
                    "preferred_categories": [],
                    "reading_interests": [],
                    "onboarding_completed": True,
                },
                "top_taste_terms": top_cbf_terms_for_user(uid, engine),
            },
        }

    ident = (payload.identifier or payload.email or "").strip()
    if not ident or not payload.password:
        raise HTTPException(status_code=400, detail="Email/username and password are required.")

    user = authenticate_user(ident, payload.password, db_path=DB_PATH)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    uid = int(user["user_id"])
    sync_user_cbf_profile(uid, engine)
    profile = get_user_profile_and_prefs(uid, db_path=DB_PATH)
    rated = get_user_rated_books(uid, db_path=DB_PATH)
    token = create_access_token(uid, user["username"], role=user.get("role", "user"))

    return {
        "status": "authenticated",
        "access_token": token,
        "token_type": "bearer",
        "user": {
            **profile,
            "account_type": "registered",
            "ratings_count": len(rated),
            "top_taste_terms": top_cbf_terms_for_user(uid, engine),
        },
    }


@router.get("/profile")
def get_my_profile(current_user: Dict[str, Any] = Depends(require_current_user)):
    """Protected route returning the currently authenticated user's profile and preferences."""
    uid = current_user["user_id"]
    profile = get_user_profile_and_prefs(uid, db_path=DB_PATH)
    if not profile:
        # Dataset demo reader
        rated = get_user_rated_books(uid, db_path=DB_PATH)
        return {
            "user_id": uid,
            "username": current_user["username"],
            "display_name": f"Reader #{uid}",
            "role": current_user["role"],
            "account_type": "dataset_reader",
            "ratings_count": len(rated),
            "preferences": {
                "favourite_genres": [],
                "favourite_authors": [],
                "preferred_categories": [],
                "reading_interests": [],
                "onboarding_completed": True,
            },
        }
    return {**profile, "account_type": "registered"}


@router.put("/profile")
def update_my_profile(
    payload: ProfileUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
):
    """Protected route updating user profile & onboarding preferences and refreshing CBF taste centroid."""
    uid = current_user["user_id"]
    if payload.email is not None and not EMAIL_REGEX.match(payload.email.strip().lower()):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")

    try:
        updated = update_user_profile_and_prefs(
            user_id=uid,
            display_name=payload.display_name,
            email=payload.email,
            favourite_genres=payload.favourite_genres,
            favourite_authors=payload.favourite_authors,
            preferred_categories=payload.preferred_categories,
            reading_interests=payload.reading_interests,
            onboarding_completed=payload.onboarding_completed,
            db_path=DB_PATH,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Email is already associated with another account.")
    except ValueError:
        raise HTTPException(status_code=404, detail="Registered user account not found.")

    engine = get_engine()
    if payload.onboarding_books:
        for bid in payload.onboarding_books[:5]:
            upsert_user_rating(uid, int(bid), 5.0, db_path=DB_PATH)
            try:
                add_book_to_wishlist(uid, int(bid), db_path=DB_PATH)
            except Exception:
                pass
            record_user_interaction(uid, int(bid), "high_rating", db_path=DB_PATH)
            engine["beh_engine"].log_event(uid, int(bid), "high_rating")

    sync_user_cbf_profile(uid, engine)
    return {
        "status": "updated",
        "user": {
            **updated,
            "account_type": "registered",
            "top_taste_terms": top_cbf_terms_for_user(uid, engine),
        },
    }


@router.put("/password")
def update_my_password(
    payload: PasswordChangeRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
):
    """Securely change password after verifying the current password."""
    uid = current_user["user_id"]
    ok = change_user_password(uid, payload.current_password, payload.new_password, db_path=DB_PATH)
    if not ok:
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    return {"status": "password_updated"}
