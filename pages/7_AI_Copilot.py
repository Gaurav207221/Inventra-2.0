import uuid

import streamlit as st

from assistant.copilot_service import answer_question
from assistant.Security.authorization import build_execution_context
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from ui.theme import apply_theme
from services.auth_service import (
    require_auth,
    require_role,
    current_user,
    audit_action,
)
from components.sidebar import render_sidebar



# PAGE CONFIGURATION

st.set_page_config(
    page_title="AI Copilot | Inventra",
    page_icon="🤖",
    layout="wide",
)

apply_theme()

require_auth()
render_sidebar()

st.title("🤖 Inventra AI Copilot")

st.caption(
    "Ask questions about live products, stock, sales, "
    "purchase orders, and inventory risk. "
    "Copilot provides read-only answers; it does not change inventory."
)


# AUTHENTICATED USER

authenticated_account = require_role(
    "Admin",
    "Manager",
    "Staff",
)

current_identity = (
    authenticated_account["id"],
    authenticated_account["username"],
    authenticated_account["role"],
)



# SESSION AND CONVERSATION ISOLATION
previous_identity = st.session_state.get(
    "inventra_copilot_identity"
)

if previous_identity != current_identity:

    # Invalidate previous user's Copilot state.
    st.session_state["inventra_copilot_identity"] = current_identity

    st.session_state["inventra_copilot_conversation_id"] = str(
        uuid.uuid4()
    )

    st.session_state["inventra_copilot_messages"] = []

    st.session_state["inventra_copilot_context"] = {}


if "inventra_copilot_conversation_id" not in st.session_state:

    st.session_state["inventra_copilot_conversation_id"] = str(
        uuid.uuid4()
    )


if "inventra_copilot_messages" not in st.session_state:

    st.session_state["inventra_copilot_messages"] = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm Inventra Copilot. Ask me about your "
                "inventory, stock risks, sales, purchase orders, "
                "or what needs attention today. "
                "Type **help** for examples."
            ),
        }
    ]


if "inventra_copilot_context" not in st.session_state:

    st.session_state["inventra_copilot_context"] = {}


# SUGGESTED PROMPTS

SUGGESTED_PROMPTS = [
    "What is the inventory summary?",
    "Show low-stock products.",
    "Which products are out of stock?",
    "What should I restock first?",
    "Give me the sales summary.",
    "Show purchase order status.",
    "What needs attention today?",
    "Give me an inventory action plan.",
]


with st.expander("Try a suggested question", expanded=True):

    st.caption(
        "Select a question to send it to Copilot, "
        "or type your own below."
    )

    for row_start in range(0, len(SUGGESTED_PROMPTS), 2):

        columns = st.columns(2)

        for offset, column in enumerate(columns):

            index = row_start + offset

            if index >= len(SUGGESTED_PROMPTS):
                continue

            question = SUGGESTED_PROMPTS[index]

            if column.button(
                question,
                key=f"suggested_prompt_{index}",
                width="stretch",
            ):

                st.session_state["inventra_pending_prompt"] = question
                st.rerun()



# CHAT HISTORY

for message in st.session_state["inventra_copilot_messages"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])



# USER INPUT
typed_prompt = st.chat_input(
    "Ask Inventra about your inventory..."
)

pending_prompt = st.session_state.pop(
    "inventra_pending_prompt",
    None,
)

prompt = pending_prompt or typed_prompt



# COPILOT EXECUTION
if prompt:

    st.session_state["inventra_copilot_messages"].append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Checking Inventra's database..."):

            session = SessionLocal()
            tenant_id = (st.session_state.get("inventra_user") or {}).get("organization_id")
            from services.tenant_scope import bind_session_to_organization
            bind_session_to_organization(session, tenant_id)

            try:

                # Revalidate the authenticated role.
                authenticated_account = require_role(
                    "Admin",
                    "Manager",
                    "Staff",
                )

                # Build trusted execution context from DB identity.
                execution_context = build_execution_context(
                    session=session,
                    authenticated_account=authenticated_account,
                    conversation_id=st.session_state[
                        "inventra_copilot_conversation_id"
                    ],
                )

                # Execute Copilot with trusted identity.
                answer, context = answer_question(
                    session=session,
                    prompt=prompt,
                    context=st.session_state[
                        "inventra_copilot_context"
                    ],
                    execution_context=execution_context,
                )

                st.session_state[
                    "inventra_copilot_context"
                ] = context

                audit_action(
                    "COPILOT_QUESTION",
                    f"question_length={len(prompt)}",
                )

            except Exception as exc:

                session.rollback()

                # Do not expose internal exception details.
                try:

                    audit_action(
                        "COPILOT_ERROR",
                        f"error_type={type(exc).__name__}",
                    )

                except Exception:
                    pass

                answer = (
                    "I couldn't complete that request because "
                    "an internal error occurred. "
                    "Please try again. If the problem continues, "
                    "contact your administrator."
                )

            finally:

                session.close()

            st.markdown(answer)

    st.session_state["inventra_copilot_messages"].append(
        {
            "role": "assistant",
            "content": answer,
        }
    )



# CLEAR CHAT
left, right = st.columns([1, 5])

with left:

    if st.button("Clear chat", width="stretch"):

        st.session_state["inventra_copilot_messages"] = []

        st.session_state["inventra_copilot_context"] = {}

        st.session_state["inventra_copilot_conversation_id"] = str(
            uuid.uuid4()
        )

        st.session_state.pop(
            "inventra_pending_prompt",
            None,
        )

        st.rerun()