"""add fusion interval classification and clinician review status

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-16

- predictions.conversion: fusion_adni_v2's interval judgement (separate from the survival risk)
- predictions.review_status: pending until a clinician reviews; approved / changed / flagged after
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB, "postgresql")


def upgrade() -> None:
    op.add_column("predictions", sa.Column("conversion", JSONType, nullable=True))
    op.add_column("predictions", sa.Column("review_status", sa.String(16), nullable=False,
                                           server_default="pending"))


def downgrade() -> None:
    op.drop_column("predictions", "review_status")
    op.drop_column("predictions", "conversion")
