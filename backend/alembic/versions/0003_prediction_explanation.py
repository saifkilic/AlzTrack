"""store per-visit explanations on predictions

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-16

Stage explanations are exact TreeSHAP values (XGBoost pred_contribs); risk explanations are CoxPH
linear-predictor contributions. Both are stored so the API can explain a score without recomputing.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB, "postgresql")


def upgrade() -> None:
    op.add_column("predictions", sa.Column("explanation", JSONType, nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "explanation")
