"""rename predictions.conversion to interval_progression

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-16

The column holds fusion v2's retrospective judgement of an interval that already elapsed
("did a CDR increase happen between these two visits"), not a forecast. The name now says so.
"""
from __future__ import annotations

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("predictions", "conversion", new_column_name="interval_progression")


def downgrade() -> None:
    op.alter_column("predictions", "interval_progression", new_column_name="conversion")
