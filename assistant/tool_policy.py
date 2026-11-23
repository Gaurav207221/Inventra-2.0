"""Central policy for bounded, read-only Inventra Copilot tools."""
MAX_TOOL_CALLS_PER_REQUEST = 7
MAX_PRODUCT_QUERY_LENGTH = 150
MAX_SEARCH_MATCHES = 10
MAX_LIST_RECORDS = 100
MAX_MOVEMENT_RECORDS = 20
MAX_SALES_HISTORY_RECORDS = 20
MAX_RESULT_BYTES = 64 * 1024
MAX_RESULT_DEPTH = 20

NO_ARGUMENT_TOOLS = frozenset({
    "get_inventory_summary", "list_low_stock", "get_sales_summary",
    "get_purchase_order_summary",
})


def validate_tool_arguments(tool_name, arguments):
    """Validate exact argument shapes before loading/invoking a tool."""
    if not isinstance(arguments, dict):
        return False, "Tool arguments must be provided as an object."
    if tool_name == "find_product":
        expected = {"query"}
    elif tool_name in {"get_product_movements", "get_product_sales_history"}:
        expected = {"query", "limit"}
    elif tool_name == "get_product_stock_risk":
        if set(arguments) not in (set(), {"query"}):
            return False, "Stock-risk lookup accepts either no arguments or one 'query' argument."
        expected = set(arguments)
    elif tool_name in NO_ARGUMENT_TOOLS:
        if arguments:
            return False, f"{tool_name} does not accept arguments."
        return True, None
    else:
        return False, "The selected tool is not approved."

    if set(arguments) != expected:
        return False, "The supplied tool arguments do not match the approved schema."
    if "query" in arguments:
        query = arguments["query"]
        if not isinstance(query, str) or not query.strip():
            return False, "Product identifier must be non-empty text."
        if len(query.strip()) > MAX_PRODUCT_QUERY_LENGTH:
            return False, f"Product queries must be {MAX_PRODUCT_QUERY_LENGTH} characters or fewer."
    if "limit" in arguments:
        limit = arguments["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_SALES_HISTORY_RECORDS:
            return False, f"Tool limit must be a whole number from 1 to {MAX_SALES_HISTORY_RECORDS}."
    return True, None
