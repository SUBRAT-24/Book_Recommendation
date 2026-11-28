"""
SQLAlchemy ORM Database Architecture for BookVerse Hybrid Recommendation System.
Preserves all existing tables and records in recsys.db while enforcing relational entities:
Users, Books, Ratings, Reviews, Wishlist, UserPreferences, and UserInteractions (events).
"""
import os
import sys
from pathlib import Path
from typing import Union

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from src.config import DB_PATH

Base = declarative_base()


class UserORM(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(60), unique=True, nullable=False, index=True)
    display_name = Column(String(120), nullable=False)
    email = Column(String(160), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    salt = Column(String(64), nullable=False)
    role = Column(String(20), nullable=False, default="user")
    created_at = Column(String(32), nullable=False)

    preferences = relationship("UserPreferenceORM", back_populates="user", uselist=False, cascade="all, delete-orphan")
    wishlist_items = relationship("WishlistORM", back_populates="user", cascade="all, delete-orphan")


class BookORM(Base):
    __tablename__ = "books"

    book_id = Column(Integer, primary_key=True)
    goodreads_book_id = Column(Integer, nullable=True)
    title = Column(Text, nullable=False)
    original_title = Column(Text, nullable=True)
    authors = Column(Text, nullable=False)
    original_publication_year = Column(Float, nullable=True)
    average_rating = Column(Float, nullable=False, default=4.0)
    ratings_count = Column(Integer, nullable=False, default=0)
    image_url = Column(Text, nullable=True)
    small_image_url = Column(Text, nullable=True)
    top_tags = Column(Text, nullable=True)
    combined_text = Column(Text, nullable=True)
    description = Column(Text, nullable=True)


class RatingORM(Base):
    __tablename__ = "ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "book_id", name="uq_ratings_user_book"),
    )

    user_id = Column(Integer, primary_key=True)
    book_id = Column(Integer, ForeignKey("books.book_id", ondelete="CASCADE"), primary_key=True)
    rating = Column(Float, nullable=False)


class ReviewORM(Base):
    __tablename__ = "reviews"
    __table_args__ = (
        Index("idx_reviews_book_id", "book_id"),
        Index("idx_reviews_user_id", "user_id"),
    )

    review_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False)
    book_id = Column(Integer, ForeignKey("books.book_id", ondelete="CASCADE"), nullable=False)
    author_name = Column(String(120), nullable=False)
    rating = Column(Float, nullable=False)
    comment = Column(Text, nullable=False)
    created_at = Column(String(32), nullable=False)


class WishlistORM(Base):
    __tablename__ = "wishlist"
    __table_args__ = (
        UniqueConstraint("user_id", "book_id", name="uq_wishlist_user_book"),
        Index("idx_wishlist_user", "user_id"),
    )

    wishlist_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    book_id = Column(Integer, ForeignKey("books.book_id", ondelete="CASCADE"), nullable=False)
    created_at = Column(String(32), nullable=False)

    user = relationship("UserORM", back_populates="wishlist_items")


class UserPreferenceORM(Base):
    __tablename__ = "user_preferences"

    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True)
    favourite_genres = Column(Text, nullable=False, default="[]")
    favourite_authors = Column(Text, nullable=False, default="[]")
    preferred_categories = Column(Text, nullable=False, default="[]")
    reading_interests = Column(Text, nullable=False, default="[]")
    onboarding_completed = Column(Integer, nullable=False, default=0)
    updated_at = Column(String(32), nullable=False)

    user = relationship("UserORM", back_populates="preferences")


class UserInteractionORM(Base):
    __tablename__ = "events"

    event_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, index=True, nullable=False)
    book_id = Column(Integer, index=True, nullable=False)
    event_type = Column(String(40), nullable=False)
    weight = Column(Float, nullable=False)
    timestamp = Column(String(32), nullable=False)
    days_ago = Column(Float, nullable=False, default=0.0)
    is_simulated = Column(Integer, nullable=False, default=0)
    metadata_text = Column(Text, nullable=True)


def get_sqlalchemy_engine(db_path: Union[str, Path] = DB_PATH):
    """Create SQLAlchemy engine bound to SQLite DB with foreign keys enabled."""
    os.makedirs(Path(db_path).parent, exist_ok=True)
    eng = create_engine(f"sqlite:///{Path(db_path).resolve()}", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

    return eng


def migrate_schema(db_path: Union[str, Path] = DB_PATH) -> None:
    """
    Safely apply non-destructive schema upgrades so existing Goodbooks-10k rows
    (books, ratings, events) remain completely intact.
    """
    eng = get_sqlalchemy_engine(db_path)
    Base.metadata.create_all(bind=eng)

    with eng.connect() as conn:
        # Check users table columns for 'role'
        user_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(users)")).fetchall()}
        if "role" not in user_cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN role VARCHAR(20) NOT NULL DEFAULT 'user'"))

        # Check books table columns for 'description'
        book_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(books)")).fetchall()}
        if "description" not in book_cols:
            conn.execute(text("ALTER TABLE books ADD COLUMN description TEXT"))

        # Check events table columns for 'metadata_text'
        ev_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(events)")).fetchall()}
        if "metadata_text" not in ev_cols:
            conn.execute(text("ALTER TABLE events ADD COLUMN metadata_text TEXT"))

        # Ensure users autoincrement starts >= 100001 to prevent Goodbooks ID collision
        max_uid = conn.execute(text("SELECT MAX(user_id) FROM users")).scalar()
        if max_uid is None:
            conn.execute(text("INSERT OR IGNORE INTO sqlite_sequence (name, seq) VALUES ('users', 100000)"))
            conn.execute(text("UPDATE sqlite_sequence SET seq = MAX(seq, 100000) WHERE name = 'users'"))

        conn.commit()
    eng.dispose()


def get_session_factory(db_path: Union[str, Path] = DB_PATH):
    eng = get_sqlalchemy_engine(db_path)
    return sessionmaker(autocommit=False, autoflush=False, bind=eng)
