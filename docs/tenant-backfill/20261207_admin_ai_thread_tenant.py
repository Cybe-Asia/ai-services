"""Backfill: Admin AI threads written before tenant keys get `tenantId = "TENANT-001"`.

ADR 0035. Prepared 2026-12-07, NOT run. Optional: the service already reads a thread
without `tenantId` as TENANT-001's, and every thread expires 30 days after its last
write. Run it only if an export needs the key stored.

Why TENANT-001: before this change ai-services resolved every Admin session to
TENANT-001 (Admission's /me/roles named no tenant), so every stored thread was written
under TENANT-001. Index keys need no change: TENANT-001 keeps `ai:threads:{owner}`.

Run inside the cluster (Redis `app-redis` db 2, the service's Redis URL):
  python -I 20261207_admin_ai_thread_tenant.py redis://app-redis:6379/2          # dry run
  python -I 20261207_admin_ai_thread_tenant.py redis://app-redis:6379/2 --apply  # keeps TTL
Prints counts only (thread content is personal data).
"""
import json
import sys

import redis


def main(url: str, apply: bool) -> None:
    client = redis.Redis.from_url(url, decode_responses=True)
    seen = missing = updated = 0
    for key in client.scan_iter(match="ai:thread:*", count=500):
        raw = client.get(key)
        if raw is None:
            continue
        seen += 1
        record = json.loads(raw)
        if not isinstance(record, dict) or record.get("tenantId"):
            continue
        missing += 1
        if apply:
            record["tenantId"] = "TENANT-001"
            # xx: never recreate a thread that expired in between; keepttl: same expiry.
            if client.set(key, json.dumps(record, separators=(",", ":")), xx=True, keepttl=True):
                updated += 1
    mode = "apply" if apply else "dry-run"
    print(f"threads={seen} without_tenant={missing} updated={updated} mode={mode}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], "--apply" in sys.argv[2:])
