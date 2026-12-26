"""Fail-closed tool policy and per-call human approval boundary."""
from dataclasses import dataclass
from enum import Enum
from typing import Callable


class ToolPermission(Enum):
    DENY = "deny"
    READ_ONLY = "read_only"
    APPROVAL_REQUIRED = "approval_required"


@dataclass(frozen=True)
class ApprovalRequest:
    """Exact proposed tool call; may contain sensitive input."""

    tool: str
    text: str


ApprovalCallback = Callable[[ApprovalRequest], bool]


class ApprovalRequiredError(PermissionError):
    """No trusted approval callback is available."""


class PermissionDeniedError(PermissionError):
    """Policy or the approver denied the call."""


def require_permission(
    permission: ToolPermission,
    request: ApprovalRequest,
    approval: ApprovalCallback | None,
) -> None:
    """Allow only explicitly read-only tools or an explicitly approved call."""
    if permission is ToolPermission.READ_ONLY:
        return
    if permission is not ToolPermission.APPROVAL_REQUIRED:
        raise PermissionDeniedError("Tool permission denied")
    if approval is None:
        raise ApprovalRequiredError("Human approval required")
    try:
        approved = approval(request)
    except Exception:
        raise PermissionDeniedError("Approval failed") from None
    # Reject truthy strings/objects and never cache a previous decision.
    if approved is not True:
        raise PermissionDeniedError("Tool approval denied")
