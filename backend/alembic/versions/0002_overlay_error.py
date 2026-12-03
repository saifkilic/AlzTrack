"""record ROI overlay render failures on visit_features

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-16

Overlay generation is non-fatal, so a failed render used to leave overlay_path NULL with no
explanation. Store the exception text instead of discarding it.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("visit_features", sa.Column("overlay_error", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("visit_features", "overlay_error")
