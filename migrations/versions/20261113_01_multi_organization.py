"""Introduce organization ownership and backfill legacy data.
Revision ID: 20261113_01
Revises:
"""
from alembic import op
import sqlalchemy as sa

revision = "20261113_01"
down_revision = None
branch_labels = None
depends_on = None

TENANT_TABLES = (
    "users", "products", "suppliers", "sales", "sale_items",
    "purchase_orders", "purchase_order_items", "inventory",
    "inventory_movements", "audit_logs",
)


def _columns(bind, table):
    return {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade():
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())
    if "organizations" not in existing:
        op.create_table(
            "organizations",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("name", sa.String(200), nullable=False),
            sa.Column("slug", sa.String(220), nullable=False, unique=True),
            sa.Column("email", sa.String(255), nullable=False, unique=True),
            sa.Column("phone", sa.String(20), nullable=False, server_default=""),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
        )
    org_table = sa.table("organizations", sa.column("id", sa.Integer), sa.column("name", sa.String), sa.column("slug", sa.String), sa.column("email", sa.String), sa.column("phone", sa.String), sa.column("is_active", sa.Boolean))
    legacy_id = bind.execute(sa.select(org_table.c.id).where(org_table.c.slug == "legacy-workspace")).scalar()
    if legacy_id is None:
        bind.execute(org_table.insert().values(name="Legacy Inventra Workspace", slug="legacy-workspace", email="legacy@inventra.local", phone="", is_active=True))
        legacy_id = bind.execute(sa.select(sa.func.max(org_table.c.id))).scalar_one()

    for table in TENANT_TABLES:
        if table not in existing:
            continue
        if "organization_id" not in _columns(bind, table):
            op.add_column(table, sa.Column("organization_id", sa.Integer(), nullable=True))
        op.execute(sa.text(f"UPDATE {table} SET organization_id = :org WHERE organization_id IS NULL").bindparams(org=legacy_id))

    # SQLite can add nullable ownership columns without rebuilding referenced
    # tables. Keep them nullable at the DDL layer for this compatibility step;
    # ORM inserts require a tenant and the application validates ownership.
    # A later maintenance migration can rebuild tables with NOT NULL/composite FKs
    # after all legacy unique indexes and references have been normalized.
    for table in TENANT_TABLES:
        if table not in existing:
            continue
        index_name = f"ix_{table}_organization_id"
        indexes = {idx["name"] for idx in sa.inspect(bind).get_indexes(table)}
        if index_name not in indexes:
            op.create_index(index_name, table, ["organization_id"], unique=False)

    # Remove legacy explicit global unique indexes where SQLite allows it.
    # Product SKU/barcode constraints are unnamed table constraints and require
    # a separate table-rebuild migration; those remain globally unique for now.
    for table, old_index in (("users", "ix_users_username"),
                             ("sales", "ix_sales_invoice_number"),
                             ("purchase_orders", "ix_purchase_orders_order_number")):
        if table in existing:
            indexes = {idx["name"] for idx in sa.inspect(bind).get_indexes(table)}
            if old_index in indexes:
                op.drop_index(old_index, table_name=table)

    # Add tenant-scoped unique indexes. Product SKU/barcode global constraints
    # are retained until a dedicated SQLite rebuild migration is applied.
    for table, name, columns in (
        ("users", "uq_users_organization_username", ["organization_id", "username"]),
        ("products", "uq_products_organization_sku", ["organization_id", "sku"]),
        ("products", "uq_products_organization_barcode", ["organization_id", "barcode"]),
        ("sales", "uq_sales_org_invoice", ["organization_id", "invoice_number"]),
        ("purchase_orders", "uq_purchase_orders_org_number", ["organization_id", "order_number"]),
    ):
        if table in existing:
            indexes = {idx["name"] for idx in sa.inspect(bind).get_indexes(table)}
            if name not in indexes:
                op.create_index(name, table, columns, unique=True)

    # Fresh installations may have no legacy application tables. Create any
    # missing tables from current metadata without altering existing tables.
    import models
    from database.base import Base
    models.register_models()
    Base.metadata.create_all(bind=bind)


def downgrade():
    raise RuntimeError("This data-preserving tenant migration is intentionally irreversible. Restore a verified database backup to roll back.")
