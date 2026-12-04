"""Part A, Task 2: fetch every ticket from the paginated, rate-limited service.

fetch_all(api, per_page=50, sleep=time.sleep) -> (rows, stats)
Run directly to write outputs/ingest_report.json:  python part_a_ingest.py
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


def _auth_headers():
    # The token is read from the environment; the public demo-key is only a default.
    # It is never printed, logged or written anywhere.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch pages 1, 2, 3, ... until the first empty page. Returns (rows, stats).

    429  -> wait Retry-After seconds (or 1, 2, 4, ... when absent) and retry the same page.
    Timeout -> wait 1, 2, 4, ... seconds and retry the same page.
    400 / 401 -> RuntimeError immediately, no retry.
    5 consecutive failures on one page -> RuntimeError.
    """
    if headers is None:
        headers = _auth_headers()
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
             "simulated_wait_seconds": 0, "waits": []}
    rows = []
    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("page %d failed %d times in a row" % (page, failures))
                wait = 2 ** (failures - 1)
                stats["waits"].append(wait)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if resp.status_code in (400, 401):
                raise RuntimeError("HTTP %d on page %d (not retried)" % (resp.status_code, page))
            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("page %d failed %d times in a row" % (page, failures))
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
                stats["waits"].append(wait)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if not resp.ok:
                raise RuntimeError("HTTP %d on page %d" % (resp.status_code, page))
            break
        data = resp.json()
        if not data:
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1
    return rows, stats


def dedupe(rows):
    """Drop repeated ticket_id values, keeping the first occurrence."""
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] in seen:
            continue
        seen.add(r["ticket_id"])
        out.append(r)
    return out


def auth_failure_probe():
    """Call a fresh API once without the header through the same error handling."""
    api = MockTicketAPI()
    status, retried = None, False
    try:
        fetch_all(api, sleep=lambda s: None, headers={})
    except RuntimeError as exc:
        status = int(str(exc).split()[1])
    retried = api.calls > 1
    return status, retried


def fetch_clean_tickets():
    """Fetch and de-duplicate tickets; returns (unique_rows, report)."""
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    unique = dedupe(rows)
    status, retried = auth_failure_probe()
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique), "api_calls": stats["api_calls"],
              "pages_with_data": stats["pages_with_data"], "rate_limited_429": stats["rate_limited_429"],
              "timeouts": stats["timeouts"], "simulated_wait_seconds": stats["simulated_wait_seconds"],
              "auth_failure_status": status, "auth_failure_retried": retried}
    return unique, report


def main():
    os.makedirs("outputs", exist_ok=True)
    _, report = fetch_clean_tickets()
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
