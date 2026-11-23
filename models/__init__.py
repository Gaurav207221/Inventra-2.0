# lazy model exports for Inventra (don't import all ORM modules at once)
# avoids circular import / lock problem between modules
# old style "from models import Product" still works

from importlib import import_module
_MODEL_MODULES = (
    "models.organization",
    "models.supplier",
    "models.product",
    "models.inventory",
    "models.sales",
    "models.purchase_order",
    "models.user",
    "models.audit_log",
)

_MODEL_EXPORTS = {
    "Organization": "models.organization",
    "Product": "models.product",
    "Supplier": "models.supplier",
    "Inventory": "models.inventory",
    "InventoryMovement": "models.inventory",
    "Sale": "models.sales",
    "SaleItem": "models.sales",
    "PurchaseOrder": "models.purchase_order",
    "PurchaseOrderItem": "models.purchase_order",
    "User": "models.user",
    "AuditLog": "models.audit_log",
}

__all__ = list(_MODEL_EXPORTS)


def __getattr__(name: str):
    """Load an exported model only when it is requested."""
    module_name = _MODEL_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(module_name)
    model = getattr(module, name)
    globals()[name] = model
    return model


def __dir__():
    return sorted(set(globals()) | set(__all__))


def register_models() -> None:
    """Import all ORM modules so every table is registered on Base.metadata."""
    for module_name in _MODEL_MODULES:
        import_module(module_name)
