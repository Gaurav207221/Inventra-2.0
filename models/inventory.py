from datetime import datetime
from decimal import Decimal
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from database.base import Base


class Inventory(Base):
    """Stores the current stock balance for each product."""

    __tablename__ = "inventory"

    __table_args__ = (
        CheckConstraint(
            "quantity >= 0",
            name="ck_inventory_quantity_nonnegative",
        ),
    )

    organization_id: Mapped[int] = mapped_column(ForeignKey("organizations.id"), nullable=False, index=True)

    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"),
        primary_key=True,
    )

    quantity: Mapped[Decimal] = mapped_column(
        Numeric(14, 3),
        nullable=False,
        default=Decimal("0"),
        server_default="0",
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    product: Mapped["Product"] = relationship(
        back_populates="inventory",
    )

    def __repr__(self) -> str:
        return (
            f"Inventory(product_id={self.product_id}, "
            f"quantity={self.quantity})"
        )


class InventoryMovement(Base):
    """Records every successful inventory movement."""

    __tablename__ = "inventory_movements"

    __table_args__ = (
        CheckConstraint(
            "quantity_delta != 0",
            name="ck_inventory_movement_nonzero",
        ),
        Index(
            "ix_inventory_movements_product_created",
            "product_id",
            "created_at",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    organization_id: Mapped[int] = mapped_column(ForeignKey("organizations.id"), nullable=False, index=True)

    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    # Positive for incoming stock; negative for outgoing stock.
    quantity_delta: Mapped[Decimal] = mapped_column(
        Numeric(14, 3),
        nullable=False,
    )

    # Stock balance immediately after this movement.
    balance_after: Mapped[Decimal] = mapped_column(
        Numeric(14, 3),
        nullable=False,
    )

    movement_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    reference_type: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    reference_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    reason: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.now(),
    )

    product: Mapped["Product"] = relationship(
        back_populates="inventory_movements",
    )

    def __repr__(self) -> str:
        return (
            f"InventoryMovement(id={self.id}, "
            f"product_id={self.product_id}, "
            f"quantity_delta={self.quantity_delta})"
        )