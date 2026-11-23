from dataclasses import dataclass
from datetime import datetime, timezone
import secrets


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    user_id: int
    organization_id: int
    username: str
    role: str
    conversation_id: str
    issued_at: str
    nonce: str

    @classmethod
    def create(
        cls,
        user_id: int,
        username: str,
        role: str,
        conversation_id: str,
        organization_id: int | None = None,
    ):
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            raise ValueError("Invalid authenticated user.")

        if isinstance(organization_id, bool) or not isinstance(organization_id, int) or organization_id <= 0:
            raise ValueError("Invalid authenticated organization.")

        if not username or not role or not conversation_id:
            raise ValueError("Incomplete execution identity.")

        return cls(
            user_id=user_id,
            organization_id=organization_id,
            username=username,
            role=role,
            conversation_id=conversation_id,
            issued_at=datetime.now(timezone.utc).isoformat(),
            nonce=secrets.token_urlsafe(24),
        )