"""Enforce organization ownership constraints.
Revision ID: 5b727231ab70
Revises: 20261113_01
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "5b727231ab70"
down_revision: Union[str, Sequence[str], None] = "20261113_01"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


TENANT_TABLES = (
    "users",
    "products",
    "suppliers",
    "sales",
    "sale_items",
    "purchase_orders",
    "purchase_order_items",
    "inventory",
    "inventory_movements",
)

AUDIT_TABLE = "audit_logs"


def _add_organization_fk(table_name: str, nullable: bool) -> None:
    """Rebuild a table to enforce its organization relationship."""

    with op.batch_alter_table(table_name) as batch_op:
        batch_op.alter_column(
            "organization_id",
            existing_type=sa.Integer(),
            nullable=nullable,
        )

        batch_op.create_foreign_key(
            f"fk_{table_name}_organization_id_organizations",
            "organizations",
            ["organization_id"],
            ["id"],
        )


def upgrade() -> None:
    # Existing data was backfilled by revision 20261113_01.
    # All tenant tables must have an organization.
    #
    # Remove the old global SKU/barcode constraints from products.
    # The naming convention gives reflected unnamed constraints
    # predictable names during SQLite batch recreation.

    product_naming_convention = {
        "uq": "uq_%(table_name)s_%(column_0_name)s",
    }

    with op.batch_alter_table(
        "products",
        recreate="always",
        naming_convention=product_naming_convention,
    ) as batch_op:
        batch_op.drop_constraint(
            "uq_products_sku",
            type_="unique",
        )
        batch_op.drop_constraint(
            "uq_products_barcode",
            type_="unique",
        )

        batch_op.alter_column(
            "organization_id",
            existing_type=sa.Integer(),
            nullable=False,
        )

        batch_op.create_foreign_key(
            "fk_products_organization_id_organizations",
            "organizations",
            ["organization_id"],
            ["id"],
        )

    # Enforce organization ownership on remaining tenant tables.
    for table_name in (
        "users",
        "suppliers",
        "sales",
        "sale_items",
        "purchase_orders",
        "purchase_order_items",
        "inventory",
        "inventory_movements",
    ):
        _add_organization_fk(table_name, nullable=False)

    # Audit records may legitimately have no organization.
    _add_organization_fk(AUDIT_TABLE, nullable=True)


def downgrade() -> None:
    raise RuntimeError(
        "This migration is intentionally irreversible. "
        "Restore the pre-migration database backup instead."
    )