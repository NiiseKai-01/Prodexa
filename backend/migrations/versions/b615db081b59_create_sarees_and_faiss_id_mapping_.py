"""create sarees and faiss_id_mapping tables

Revision ID: b615db081b59
Revises:
Create Date: 2026-07-10 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b615db081b59"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sarees",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("serial_number", sa.String(length=64), nullable=False),
        sa.Column("saree_name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("image_path", sa.String(length=512), nullable=False),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("embedding_model", sa.String(length=128), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_sarees_serial_number", "sarees", ["serial_number"], unique=True
    )

    op.create_table(
        "faiss_id_mapping",
        sa.Column("faiss_id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("saree_id", postgresql.UUID(as_uuid=True), nullable=False, unique=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_faiss_id_mapping_saree_id", "faiss_id_mapping", ["saree_id"], unique=True
    )


def downgrade() -> None:
    op.drop_index("ix_faiss_id_mapping_saree_id", table_name="faiss_id_mapping")
    op.drop_table("faiss_id_mapping")

    op.drop_index("ix_sarees_serial_number", table_name="sarees")
    op.drop_table("sarees")
