"""Declarative base. Alembic imports Base.metadata from here."""
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
