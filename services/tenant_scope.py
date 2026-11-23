"""Tenant boundary helpers. Never accept tenant IDs from model/tool arguments."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from models.organization import Organization
from models.user import User


class TenantAccessError(PermissionError):
    pass


def organization_for_user(session: Session, user_id: int) -> Organization:
    user = session.get(User, user_id)
    if user is None or not user.is_active:
        raise TenantAccessError("Authenticated account is unavailable.")
    organization = session.get(Organization, user.organization_id)
    if organization is None or not organization.is_active:
        raise TenantAccessError("Organization workspace is unavailable.")
    return organization


def require_same_organization(record, organization_id: int, *, label="Record"):
    if record is None or getattr(record, "organization_id", None) != organization_id:
        # Deliberately avoid revealing whether another tenant owns the ID.
        raise TenantAccessError(f"{label} was not found in this workspace.")
    return record


def scoped_statement(model, organization_id: int):
    if isinstance(organization_id, bool) or not isinstance(organization_id, int) or organization_id <= 0:
        raise TenantAccessError("A valid authenticated workspace is required.")
    if not hasattr(model, "organization_id"):
        raise TypeError(f"{model.__name__} is not tenant-scoped")
    return select(model).where(model.organization_id == organization_id)

# SQLAlchemy query-level defense-in-depth for explicitly tenant-bound sessions.
# It protects ORM queries in Copilot tools even when a query builder forgets a filter.
from sqlalchemy import event
from sqlalchemy.orm import Session as SASession, with_loader_criteria


def _apply_tenant_criteria(execute_state):
    if not execute_state.is_select:
        return
    organization_id = execute_state.session.info.get("inventra_organization_id")
    if not organization_id:
        return
    from models.product import Product
    from models.supplier import Supplier
    from models.user import User
    from models.sales import Sale, SaleItem
    from models.purchase_order import PurchaseOrder, PurchaseOrderItem
    from models.inventory import Inventory, InventoryMovement
    from models.audit_log import AuditLog
    for model in (Product, Supplier, User, Sale, SaleItem, PurchaseOrder,
                  PurchaseOrderItem, Inventory, InventoryMovement, AuditLog):
        execute_state.statement = execute_state.statement.options(
            with_loader_criteria(model, model.organization_id == organization_id,
                                 include_aliases=True)
        )


event.listen(SASession, "do_orm_execute", _apply_tenant_criteria)


def bind_session_to_organization(session: Session, organization_id: int) -> None:
    if isinstance(organization_id, bool) or not isinstance(organization_id, int) or organization_id <= 0:
        raise TenantAccessError("A valid authenticated workspace is required.")
    session.info["inventra_organization_id"] = organization_id

from contextlib import contextmanager


@event.listens_for(SASession, "before_flush")
def _enforce_tenant_on_flush(session, flush_context, instances):
    organization_id = session.info.get("inventra_organization_id")
    if not organization_id:
        return
    from models.product import Product
    from models.supplier import Supplier
    from models.user import User
    from models.sales import Sale, SaleItem
    from models.purchase_order import PurchaseOrder, PurchaseOrderItem
    from models.inventory import Inventory, InventoryMovement
    from models.audit_log import AuditLog
    tenant_models = (Product, Supplier, User, Sale, SaleItem, PurchaseOrder,
                     PurchaseOrderItem, Inventory, InventoryMovement, AuditLog)
    for obj in session.new:
        if isinstance(obj, tenant_models):
            current = getattr(obj, "organization_id", None)
            if current is None:
                obj.organization_id = organization_id
            elif current != organization_id:
                raise TenantAccessError("Cannot create a record in another organization.")
    for obj in session.dirty:
        if isinstance(obj, tenant_models) and getattr(obj, "organization_id", None) != organization_id:
            raise TenantAccessError("Cannot modify a record outside this organization.")


@contextmanager
def tenant_session():
    """Open a session bound to the authenticated Streamlit workspace."""
    from database.connection import SessionLocal
    try:
        import streamlit as st
        account = st.session_state.get("inventra_user") or {}
    except Exception:
        account = {}
    organization_id = account.get("organization_id")
    if isinstance(organization_id, bool) or not isinstance(organization_id, int) or organization_id <= 0:
        raise TenantAccessError("Sign in to an organization workspace before accessing business data.")
    session = SessionLocal()
    bind_session_to_organization(session, organization_id)
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
