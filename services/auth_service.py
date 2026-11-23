"""Authentication helpers for Inventra. Passwords are PBKDF2-SHA256 hashed."""
import base64
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

import streamlit as st
from sqlalchemy import func, select, inspect
from sqlalchemy.exc import IntegrityError

from database.connection import Base, engine, SessionLocal

# Register all ORM models before importing individual models.
import models
models.register_models()

from models.user import User
from models.organization import Organization
from models.audit_log import AuditLog
ROLES = {"Admin", "Manager", "Staff"}
SESSION_TIMEOUT_MINUTES = int(os.getenv("INVENTRA_SESSION_TIMEOUT_MINUTES", "30"))
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 15

def _utcnow_naive():
    """Return current UTC time as a naive datetime for database compatibility."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

def initialize_auth_tables():
    """Verify tenant migration before allowing authentication or writes.

    A truly empty database may be initialized from ORM metadata. Existing
    databases are never silently altered with create_all; they must be migrated.
    """
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    if not tables:
        import models
        models.register_models()
        Base.metadata.create_all(bind=engine)
        return
    required = {"organizations", "users", "products", "suppliers", "sales", "purchase_orders"}
    missing = required - tables
    if missing:
        raise RuntimeError("Database schema is incomplete. Run the Inventra database migration before starting the app.")
    for table in ("users", "products", "suppliers", "sales", "purchase_orders"):
        columns = {column["name"] for column in inspector.get_columns(table)}
        if "organization_id" not in columns:
            raise RuntimeError("This database has not been upgraded for organization workspaces. Back up the database, then run `alembic upgrade head`.")


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)
    return "pbkdf2_sha256$310000$%s$%s" % (
        base64.b64encode(salt).decode(),
        base64.b64encode(digest).decode(),
    )


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt_b64, digest_b64 = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(rounds))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _audit(session, user, action, details=None):
    session.add(
        AuditLog(
            organization_id=user.organization_id if user else None,
            user_id=user.id if user else None,
            username=user.username if user else "anonymous",
            action=action,
            details=details,
        )
    )


def create_first_admin(username: str, password: str):
    """Backward-compatible bootstrap: create a default workspace and its Admin."""
    username = username.strip()
    if len(username) < 3:
        raise ValueError("Username must contain at least 3 characters.")
    if len(password) < 12:
        raise ValueError("Use a password with at least 12 characters.")
    with SessionLocal() as session:
        if session.scalar(select(func.count(User.id))) != 0:
            raise ValueError("Initial administrator setup has already been completed.")
        org = Organization(name="My Business", slug="my-business", email="owner@inventra.local", phone="")
        session.add(org)
        session.flush()
        user = User(organization_id=org.id, username=username, password_hash=_hash_password(password), role="Admin", is_active=True)
        session.add(user)
        session.flush()
        _audit(session, user, "INITIAL_ADMIN_CREATED")
        session.commit()


def register_organization(name: str, email: str, phone: str, username: str, password: str):
    """Create an isolated organization and its first Admin atomically."""
    name, email, username = (name or "").strip(), (email or "").strip().lower(), (username or "").strip()
    phone = (phone or "").strip()
    if len(name) < 2 or len(name) > 200:
        raise ValueError("Business name must contain 2 to 200 characters.")
    if "@" not in email or len(email) > 255:
        raise ValueError("Enter a valid organization email address.")
    if len(username) < 3 or len(username) > 80:
        raise ValueError("Username must contain 3 to 80 characters.")
    if len(password) < 12:
        raise ValueError("Use a password with at least 12 characters.")
    import re
    slug_base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:180] or "workspace"
    slug = f"{slug_base}-{hashlib.sha256(email.encode()).hexdigest()[:8]}"
    with SessionLocal() as session:
        org = Organization(name=name, slug=slug, email=email, phone=phone)
        session.add(org)
        try:
            session.flush()
            user = User(organization_id=org.id, username=username, password_hash=_hash_password(password), role="Admin", is_active=True)
            session.add(user)
            session.flush()
            _audit(session, user, "ORGANIZATION_REGISTERED", f"Organization={name}")
            session.commit()
            return {"id": user.id, "username": user.username, "role": user.role, "organization_id": org.id, "organization_name": org.name, "organization_email": org.email}
        except IntegrityError:
            session.rollback()
            raise ValueError("That organization email or workspace name is already registered.") from None

def create_user(username: str, password: str, role: str, actor_id: int):
    """Allow an active Admin to create Manager and Staff accounts only."""

    username = (username or "").strip()

    if len(username) < 3:
        raise ValueError("Username must contain at least 3 characters.")

    if len(username) > 80:
        raise ValueError("Username cannot exceed 80 characters.")

    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    if role not in {"Manager", "Staff"}:
        raise ValueError("Only Manager and Staff accounts can be created.")

    with SessionLocal() as session:
        actor = session.get(User, actor_id)

        if not actor or not actor.is_active or actor.role != "Admin":
            raise PermissionError("Only an active Admin can create users.")

        existing_user = session.scalar(
            select(User.id).where(
                User.organization_id == actor.organization_id,
                func.lower(User.username) == username.lower(),
            )
        )

        if existing_user is not None:
            raise ValueError("That username already exists.")

        user = User(
            organization_id=actor.organization_id,
            username=username,
            password_hash=_hash_password(password),
            role=role,
            is_active=True,
        )

        session.add(user)

        try:
            session.flush()

            _audit(
                session,
                actor,
                "USER_CREATED",
                f"Created username={username}; role={role}",
            )

            session.commit()

        except IntegrityError:
            session.rollback()
            raise ValueError("That username already exists.") from None

        return user.id
def set_user_active(target_user_id: int, is_active: bool, actor_id: int):
    """Activate/deactivate an account, protecting the current and last active Admin."""
    with SessionLocal() as session:
        actor = session.get(User, actor_id)
        target = session.scalar(select(User).where(User.id == target_user_id, User.organization_id == actor.organization_id))
        if not actor or not actor.is_active or actor.role != "Admin":
            raise PermissionError("Only an active Admin can manage users.")
        if not target:
            raise ValueError("User account was not found.")
        if target.id == actor.id and not is_active:
            raise ValueError("You cannot deactivate your own account.")
        if target.role == "Admin" and target.is_active and not is_active:
            active_admins = session.scalar(
                select(func.count(User.id)).where(User.organization_id == actor.organization_id, User.role == "Admin", User.is_active.is_(True))
            ) or 0
            if active_admins <= 1:
                raise ValueError("You cannot deactivate the last active Admin account.")
        target.is_active = bool(is_active)
        if not is_active:
            target.failed_login_attempts = 0
            target.locked_until = None
        _audit(
            session,
            actor,
            "USER_ACTIVATED" if is_active else "USER_DEACTIVATED",
            f"Target user id={target.id}; username={target.username}",
        )
        session.commit()


def authenticate_in_organization(organization_email: str, username: str, password: str):
    """Authenticate with organization email + username + password."""
    org_email = (organization_email or "").strip().lower()
    username = (username or "").strip()
    now = _utcnow_naive()
    with SessionLocal() as session:
        org = session.scalar(select(Organization).where(func.lower(Organization.email) == org_email, Organization.is_active.is_(True)))
        if org is None:
            _audit(session, None, "LOGIN_FAILED", "Unknown organization")
            session.commit()
            return None, "Invalid organization or login credentials."
        user = session.scalar(select(User).where(User.organization_id == org.id, func.lower(User.username) == username.lower()))
        if user is None:
            _audit(session, None, "LOGIN_FAILED", f"Unknown username for organization_id={org.id}")
            session.commit()
            return None, "Invalid username or password."
        if not user.is_active:
            _audit(session, user, "LOGIN_BLOCKED", "Inactive account"); session.commit()
            return None, "This account is disabled. Contact your administrator."
        if user.locked_until and user.locked_until > now:
            _audit(session, user, "LOGIN_BLOCKED", "Account temporarily locked"); session.commit()
            return None, "Too many failed attempts. Please try again later."
        if not _verify_password(password, user.password_hash):
            user.failed_login_attempts += 1
            if user.failed_login_attempts >= MAX_FAILED_ATTEMPTS:
                user.locked_until = now + timedelta(minutes=LOCKOUT_MINUTES); user.failed_login_attempts = 0
            _audit(session, user, "LOGIN_FAILED", "Invalid password"); session.commit()
            return None, "Invalid username or password."
        user.failed_login_attempts = 0; user.locked_until = None; user.last_login_at = now
        _audit(session, user, "LOGIN_SUCCESS"); session.commit()
        return {"id": user.id, "username": user.username, "role": user.role, "organization_id": org.id, "organization_name": org.name, "organization_email": org.email}, None


def authenticate(username: str, password: str, selected_role: str | None = None):
    """Authenticate credentials and optionally enforce the role selected on the login screen."""
    if selected_role is not None and selected_role not in ROLES:
        return None, "Choose a valid login role."

    now = _utcnow_naive()
    with SessionLocal() as session:
        matches = list(session.scalars(select(User).where(func.lower(User.username) == username.strip().lower()).limit(2)).all())
        user = matches[0] if len(matches) == 1 else None
        if user is None:
            _audit(session, None, "LOGIN_FAILED", "Unknown username")
            session.commit()
            return None, "Invalid username or password."
        if not user.is_active:
            _audit(session, user, "LOGIN_BLOCKED", "Inactive account")
            session.commit()
            return None, "This account is disabled. Contact an administrator."
        if user.locked_until and user.locked_until > now:
            _audit(session, user, "LOGIN_BLOCKED", "Account temporarily locked")
            session.commit()
            return None, "Too many failed attempts. Please try again later."
        if not _verify_password(password, user.password_hash):
            user.failed_login_attempts += 1
            if user.failed_login_attempts >= MAX_FAILED_ATTEMPTS:
                user.locked_until = now + timedelta(minutes=LOCKOUT_MINUTES)
                user.failed_login_attempts = 0
            _audit(session, user, "LOGIN_FAILED", "Invalid password")
            session.commit()
            return None, "Invalid username or password."
        # The selected login option is a check, not a way to grant a role.
        # Verify the stored role only after the password has been validated.
        if selected_role is not None and user.role != selected_role:
            _audit(
                session,
                user,
                "LOGIN_ROLE_MISMATCH",
                f"Selected role={selected_role}; actual role={user.role}",
            )
            session.commit()
            return None, (
                "These credentials do not belong to the selected role. "
                "Choose the correct login option."
            )

        user.failed_login_attempts = 0
        user.locked_until = None
        user.last_login_at = now
        _audit(session, user, "LOGIN_SUCCESS")
        session.commit()
        return {"id": user.id, "username": user.username, "role": user.role}, None

def _login_screen():
    """Organization registration and tenant-qualified sign-in screen."""
    initialize_auth_tables()

    st.markdown("# ◇ INVENTRA")
    st.caption("Secure Inventory Intelligence Workspace")

    login_tab, register_tab = st.tabs(
        ["Sign In", "Register Organization"]
    )

    # ---------------- SIGN IN ----------------
    with login_tab:
        st.subheader("Sign in to your workspace")

        with st.form("inventra_login"):
            org_email = st.text_input("Organization email")
            username = st.text_input("Username", max_chars=80)
            password = st.text_input("Password", type="password")

            submitted = st.form_submit_button(
                "Sign In",
                type="primary",
                width="stretch",
            )

        if submitted:
            account, error = authenticate_in_organization(
                org_email,
                username,
                password,
            )

            if error:
                st.error(error)
            else:
                st.session_state["inventra_user"] = account
                st.session_state["inventra_login_at"] = (
                    _utcnow_naive().isoformat()
                )
                st.rerun()

    # ORGANIZATION REGISTRATION
    with register_tab:
        st.subheader("Create your business workspace")
        st.caption(
            "Register your organization and become its first administrator."
        )

        with st.form("organization_registration"):
            org_name = st.text_input(
                "Business / organization name",
                max_chars=200,
            )
            org_email = st.text_input("Organization email")
            phone = st.text_input("Phone number")
            username = st.text_input("Admin username", max_chars=80)

            password = st.text_input(
                "Password (minimum 12 characters)",
                type="password",
            )
            confirm = st.text_input(
                "Confirm password",
                type="password",
            )

            submitted = st.form_submit_button(
                "Create Workspace",
                type="primary",
                width="stretch",
            )

        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    account = register_organization(
                        org_name,
                        org_email,
                        phone,
                        username,
                        password,
                    )

                    st.session_state["inventra_user"] = account
                    st.session_state["inventra_login_at"] = (
                        _utcnow_naive().isoformat()
                    )

                    st.success("Workspace created successfully.")
                    st.rerun()

                except ValueError as exc:
                    st.error(str(exc))

def require_auth(allowed_roles=None):
    """Render login gate; stop page execution until authenticated and authorized."""
    initialize_auth_tables()
    account = st.session_state.get("inventra_user")
    login_at = st.session_state.get("inventra_login_at")
    if account:
        if not login_at:
            st.session_state.pop("inventra_user", None)
            st.session_state.pop("inventra_login_at", None)
            st.warning("Session is invalid. Please sign in again.")
            account = None
        else:
            try:
                expired = _utcnow_naive() - datetime.fromisoformat(login_at) > timedelta(
                    minutes=SESSION_TIMEOUT_MINUTES
                )
            except (ValueError, TypeError):
                expired = True

            if expired:
                st.session_state.pop("inventra_user", None)
                st.session_state.pop("inventra_login_at", None)
                st.warning("Your session expired. Please sign in again.")
                account = None
    if not account:
        _login_screen()
        st.stop()

    # Refresh account status and role from database on every page run.
    with SessionLocal() as session:
        user = session.get(User, account.get("id"))
        if not user or not user.is_active:
            st.session_state.pop("inventra_user", None)
            st.session_state.pop("inventra_login_at", None)
            st.error("Your account is no longer active. Please sign in again.")
            st.stop()
        org = session.get(Organization, user.organization_id)
        if not org or not org.is_active:
            st.session_state.pop("inventra_user", None)
            st.session_state.pop("inventra_login_at", None)
            st.error("This organization workspace is disabled. Contact support.")
            st.stop()
        current = {"id": user.id, "username": user.username, "role": user.role, "organization_id": org.id, "organization_name": org.name, "organization_email": org.email}
    st.session_state["inventra_user"] = current
    if allowed_roles and current["role"] not in set(allowed_roles):
        st.error("You do not have permission to access this page.")
        st.stop()


def current_user():
    return st.session_state.get("inventra_user")


def require_role(*roles):
    user = current_user()
    if not user or user.get("role") not in roles:
        raise PermissionError("You do not have permission to perform this action.")
    return user


def audit_action(action: str, details: str | None = None):
    user = current_user()
    with SessionLocal() as session:
        db_user = session.get(User, user["id"]) if user else None
        _audit(session, db_user, action, details)
        session.commit()
