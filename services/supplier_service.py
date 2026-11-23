from sqlalchemy import select, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from models.supplier import Supplier


class SupplierError(Exception):
    """Base exception for supplier operations."""


class SupplierValidationError(SupplierError):
    """Raised when supplier data is invalid."""


class SupplierNotFoundError(SupplierError):
    """Raised when a supplier cannot be found."""


def _clean_text(value, field_name, required=True, max_length=None):
    if value is None:
        value = ""

    if not isinstance(value, str):
        raise SupplierValidationError(
            f"{field_name} must be text."
        )

    value = value.strip()

    if required and not value:
        raise SupplierValidationError(
            f"{field_name} is required."
        )

    if max_length and len(value) > max_length:
        raise SupplierValidationError(
            f"{field_name} cannot exceed {max_length} characters."
        )

    return value or None


def create_supplier(
    session: Session,
    name: str,
    contact_person: str = "",
    email: str = "",
    phone: str = "",
    address: str = "",
    tax_id: str = "",
):
    name = _clean_text(name, "Supplier name", max_length=150)
    contact_person = _clean_text(
        contact_person, "Contact person", required=False, max_length=150
    )
    email = _clean_text(
        email, "Email", required=False, max_length=254
    )
    phone = _clean_text(
        phone, "Phone", required=False, max_length=30
    )
    address = _clean_text(
        address, "Address", required=False, max_length=500
    )
    tax_id = _clean_text(
        tax_id, "Tax ID", required=False, max_length=50
    )

    if email and ("@" not in email or email.startswith("@")):
        raise SupplierValidationError(
            "Enter a valid email address."
        )

    supplier = Supplier(
        name=name,
        contact_person=contact_person,
        email=email,
        phone=phone,
        address=address,
        tax_id=tax_id,
        is_active=True,
    )

    try:
        session.add(supplier)
        session.commit()
        session.refresh(supplier)
        return supplier

    except IntegrityError as exc:
        session.rollback()
        raise SupplierValidationError(
            "Supplier could not be saved because of a database constraint."
        ) from exc

    except Exception:
        session.rollback()
        raise


def get_supplier(session: Session, supplier_id: int):
    supplier = session.get(Supplier, supplier_id)

    if supplier is None:
        raise SupplierNotFoundError(
            f"Supplier with ID {supplier_id} was not found."
        )

    return supplier


def list_suppliers(
    session: Session,
    search: str = "",
    active_only: bool = False,
):
    statement = select(Supplier)

    if active_only:
        statement = statement.where(Supplier.is_active.is_(True))

    search = search.strip() if search else ""

    if search:
        pattern = f"%{search}%"
        statement = statement.where(
            or_(
                Supplier.name.ilike(pattern),
                Supplier.contact_person.ilike(pattern),
                Supplier.email.ilike(pattern),
                Supplier.phone.ilike(pattern),
            )
        )

    statement = statement.order_by(Supplier.name.asc())

    return list(session.scalars(statement).all())


def update_supplier(
    session: Session,
    supplier_id: int,
    name: str,
    contact_person: str = "",
    email: str = "",
    phone: str = "",
    address: str = "",
    tax_id: str = "",
):
    supplier = get_supplier(session, supplier_id)

    name = _clean_text(name, "Supplier name", max_length=150)
    contact_person = _clean_text(
        contact_person, "Contact person", required=False, max_length=150
    )
    email = _clean_text(
        email, "Email", required=False, max_length=254
    )
    phone = _clean_text(
        phone, "Phone", required=False, max_length=30
    )
    address = _clean_text(
        address, "Address", required=False, max_length=500
    )
    tax_id = _clean_text(
        tax_id, "Tax ID", required=False, max_length=50
    )

    if email and ("@" not in email or email.startswith("@")):
        raise SupplierValidationError(
            "Enter a valid email address."
        )

    supplier.name = name
    supplier.contact_person = contact_person
    supplier.email = email
    supplier.phone = phone
    supplier.address = address
    supplier.tax_id = tax_id

    try:
        session.commit()
        session.refresh(supplier)
        return supplier

    except IntegrityError as exc:
        session.rollback()
        raise SupplierValidationError(
            "Supplier could not be updated because of a database constraint."
        ) from exc

    except Exception:
        session.rollback()
        raise


def deactivate_supplier(session: Session, supplier_id: int):
    supplier = get_supplier(session, supplier_id)

    supplier.is_active = False

    try:
        session.commit()
        session.refresh(supplier)
        return supplier

    except Exception:
        session.rollback()
        raise