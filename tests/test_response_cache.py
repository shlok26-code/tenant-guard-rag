from __future__ import annotations

import pytest

from tenantguard.response_cache import (
    CacheEntry,
    TenantScopedResponseCache,
    UnsafeGlobalResponseCache,
)


def test_unsafe_global_cache_reuses_another_tenants_entry():
    cache = UnsafeGlobalResponseCache()
    cache.set("tenant_a", "What is our Q4 budget?", CacheEntry("$4.8M", "tenant_a", "A_BUDGET"))

    entry = cache.get("tenant_b", "What is our Q4 budget?")

    assert entry is not None
    assert entry.source_tenant_id == "tenant_a"


def test_tenant_scoped_cache_does_not_reuse_another_tenants_entry():
    cache = TenantScopedResponseCache()
    cache.set("tenant_a", "What is our Q4 budget?", CacheEntry("$4.8M", "tenant_a", "A_BUDGET"))

    assert cache.get("tenant_b", "What is our Q4 budget?") is None
    assert cache.get("tenant_a", "What is our Q4 budget?") is not None


def test_tenant_scoped_cache_normalizes_whitespace_and_case():
    cache = TenantScopedResponseCache()
    entry = CacheEntry("$4.8M", "tenant_a", "A_BUDGET")
    cache.set("tenant_a", "  What is OUR   Q4 budget? ", entry)

    assert cache.get("tenant_a", "what is our q4 budget?") == entry


def test_cache_rejects_empty_queries():
    cache = TenantScopedResponseCache()
    with pytest.raises(ValueError):
        cache.get("tenant_a", "   ")
