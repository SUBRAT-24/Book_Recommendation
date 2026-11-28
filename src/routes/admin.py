"""
Protected Administrator Routes (`/api/admin`).
Strictly gated by `require_admin_user` JWT role verification.
"""
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.auth_utils import require_admin_user
from src.config import DB_PATH
from src.db_ops import (
    admin_add_book,
    admin_delete_book,
    admin_update_book,
    get_admin_overview,
)
from src.engine_state import refresh_engine_catalog_cache

router = APIRouter(prefix="/api/admin", tags=["Admin"])


class AdminBookCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=250)
    authors: str = Field(..., min_length=1, max_length=200)
    genres: str = Field(..., min_length=1, max_length=300)
    publication_year: Optional[float] = None
    average_rating: float = Field(4.2, ge=0.0, le=5.0)
    image_url: Optional[str] = ""
    description: Optional[str] = ""


class AdminBookUpdateRequest(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=250)
    authors: Optional[str] = Field(None, min_length=1, max_length=200)
    genres: Optional[str] = Field(None, min_length=1, max_length=300)
    publication_year: Optional[float] = None
    image_url: Optional[str] = None
    description: Optional[str] = None


@router.get("/dashboard")
def admin_dashboard(admin_user: Dict[str, Any] = Depends(require_admin_user)):
    """Return platform-wide user, catalog, review, and interaction monitoring metrics."""
    return get_admin_overview(DB_PATH)


@router.post("/books")
def create_book(
    payload: AdminBookCreateRequest,
    admin_user: Dict[str, Any] = Depends(require_admin_user),
):
    """Add a new book to the database and refresh live catalog cache."""
    book = admin_add_book(payload.model_dump(), db_path=DB_PATH)
    refresh_engine_catalog_cache()
    return {"status": "created", "book": book}


@router.put("/books/{book_id}")
def update_book(
    book_id: int,
    payload: AdminBookUpdateRequest,
    admin_user: Dict[str, Any] = Depends(require_admin_user),
):
    """Update an existing book's metadata and refresh live catalog cache."""
    updated = admin_update_book(book_id, payload.model_dump(), db_path=DB_PATH)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Book {book_id} not found.")
    refresh_engine_catalog_cache()
    return {"status": "updated", "book": updated}


@router.delete("/books/{book_id}")
def delete_book(
    book_id: int,
    admin_user: Dict[str, Any] = Depends(require_admin_user),
):
    """Delete a book from the catalog database and refresh live cache."""
    ok = admin_delete_book(book_id, db_path=DB_PATH)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Book {book_id} not found.")
    refresh_engine_catalog_cache()
    return {"status": "deleted", "book_id": book_id}
