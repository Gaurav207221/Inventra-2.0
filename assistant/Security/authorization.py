from assistant.Security.execution_context import ExecutionContext


class AuthorizationError(PermissionError):
    pass


APPROVED_READ_ONLY_TOOLS = {
    "get_inventory_summary",
    "list_low_stock",
    "find_product",
    "get_product_movements",
    "get_sales_summary",
    "get_purchase_order_summary",
    "get_product_stock_risk",
    "get_product_sales_history",
}

ALLOWED_ROLES = {"Admin", "Manager", "Staff"}


def build_execution_context(
    session,
    authenticated_account,
    conversation_id,
):
    """Build context using the database's current user record."""

    if not isinstance(authenticated_account, dict):
        raise AuthorizationError("Authentication required.")

    user_id = authenticated_account.get("id")

    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise AuthorizationError("Invalid authenticated identity.")

    from models.user import User

    user = session.get(User, user_id)

    if not user or not user.is_active:
        raise AuthorizationError("Account is inactive or unavailable.")

    if user.role not in ALLOWED_ROLES:
        raise AuthorizationError("Copilot access is not permitted.")

    from models.organization import Organization
    organization = session.get(Organization, user.organization_id)
    if not organization or not organization.is_active:
        raise AuthorizationError("Organization workspace is inactive or unavailable.")

    return ExecutionContext.create(
        user_id=user.id,
        organization_id=organization.id,
        username=user.username,
        role=user.role,
        conversation_id=conversation_id,
    )


def authorize_tool_execution(
    session,
    context,
    tool_name,
):
    """Revalidate identity and permissions before every tool execution."""

    if not isinstance(context, ExecutionContext):
        raise AuthorizationError(
            "A trusted execution context is required."
        )

    if tool_name not in APPROVED_READ_ONLY_TOOLS:
        raise AuthorizationError(
            "The requested tool is not approved."
        )

    if context.role not in ALLOWED_ROLES:
        raise AuthorizationError(
            "You do not have permission to use this tool."
        )

    from models.user import User

    user = session.get(User, context.user_id)

    if not user or not user.is_active:
        raise AuthorizationError(
            "The authenticated account is inactive."
        )

    from models.organization import Organization
    organization = session.get(Organization, user.organization_id)
    if (not organization or not organization.is_active
            or user.organization_id != context.organization_id):
        raise AuthorizationError("The authenticated workspace is no longer valid.")

    if (
        user.role != context.role
        or user.username != context.username
    ):
        raise AuthorizationError(
            "The authenticated session is no longer valid."
        )

    return True