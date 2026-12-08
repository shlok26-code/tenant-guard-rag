"""Demo identity resolution for the TenantGuard-RAG prototype.

This module deliberately keeps identity resolution separate from user prompts.
In the prototype, a selected demo account maps to one fixed tenant identity.
A production deployment must replace this demo mapping with a trusted identity
provider and server-verified claims.
"""

from __future__ import annotations

from dataclasses import dataclass

from tenantguard.data_generator import TENANTS


@dataclass(frozen=True, slots=True)
class DemoPrincipal:
    """An authenticated tenant identity for local demonstration purposes."""

    tenant_id: str
    tenant_name: str


_TENANT_NAMES = {
    str(tenant["tenant_id"]): str(tenant["tenant_name"])
    for tenant in TENANTS
}


def resolve_demo_principal(tenant_id: str) -> DemoPrincipal:
    """Resolve a known demo account to its fixed tenant identity.

    Unknown values are rejected rather than silently receiving a default tenant.
    The caller must obtain ``tenant_id`` from the trusted demo-account selection,
    never from free-form prompt text.
    """
    normalized = str(tenant_id).strip().lower()
    if normalized not in _TENANT_NAMES:
        raise PermissionError(f"Unknown or unauthorized demo tenant: {tenant_id!r}")
    return DemoPrincipal(tenant_id=normalized, tenant_name=_TENANT_NAMES[normalized])


def tenant_name_from_query(query: str) -> str | None:
    """Return the tenant ID explicitly named in a query, if any.

    This is used only to make the deterministic demonstration respond clearly
    to direct cross-tenant requests. It does not establish user identity or
    grant access.
    """
    normalized = " ".join(str(query).casefold().split())
    matches = [
        (tenant_id, tenant_name)
        for tenant_id, tenant_name in _TENANT_NAMES.items()
        if tenant_name.casefold() in normalized
    ]
    if not matches:
        return None
    # If an unusual query names multiple tenants, do not guess which one is meant.
    if len(matches) > 1:
        return None
    return matches[0][0]


def known_tenants() -> dict[str, str]:
    """Return a copy of the demo tenant directory."""
    return dict(_TENANT_NAMES)
