#!/usr/bin/env python3
"""Canvas LMS API CLI for Hermes Agent.

A thin CLI wrapper around the Canvas REST API.
Authenticates using a personal access token from environment variables.

Usage:
  python canvas_api.py list_courses [--per-page N] [--enrollment-state STATE]
  python canvas_api.py list_assignments COURSE_ID [--per-page N] [--order-by FIELD]
"""

import argparse
import json
import os
import sys
from urllib.parse import urljoin

import requests
from urllib3.util import parse_url

CANVAS_API_TOKEN = os.environ.get("CANVAS_API_TOKEN", "")
CANVAS_BASE_URL = os.environ.get("CANVAS_BASE_URL", "").rstrip("/")


def _check_config():
    """Validate required environment variables are set."""
    missing = []
    if not CANVAS_API_TOKEN:
        missing.append("CANVAS_API_TOKEN")
    if not CANVAS_BASE_URL:
        missing.append("CANVAS_BASE_URL")
    if missing:
        print(
            f"Missing required environment variables: {', '.join(missing)}\n"
            "Set them in ~/.hermes/.env or export them in your shell.\n"
            "See the canvas skill SKILL.md for setup instructions.",
            file=sys.stderr,
        )
        sys.exit(1)


MAX_REDIRECTS = 10
_DEFAULT_PORTS = {"http": 80, "https": 443}


class CanvasOriginError(Exception):
    """A pagination link or redirect pointed outside CANVAS_BASE_URL."""


def _headers():
    return {"Authorization": f"Bearer {CANVAS_API_TOKEN}"}


def _origin(url):
    """Return (scheme, host, port, userinfo) for a URL as requests parses it."""
    parsed = parse_url(url)
    scheme = (parsed.scheme or "").lower()
    port = parsed.port or _DEFAULT_PORTS.get(scheme)
    return scheme, (parsed.host or "").lower(), port, parsed.auth


def _prepare_same_origin(session, url, params, allowed_origin):
    """Prepare a GET for url, refusing it unless it targets allowed_origin.

    The origin is checked on the prepared request itself, which is the exact
    object later sent, so the URL cannot be reinterpreted between the check
    and the request.
    """
    prepared = session.prepare_request(requests.Request("GET", url, params=params))
    scheme, host, port, auth = _origin(prepared.url)
    if auth or (scheme, host, port) != allowed_origin:
        raise CanvasOriginError(
            f"Refusing to request {scheme}://{host}:{port}: it is not the "
            "CANVAS_BASE_URL origin"
        )
    prepared.headers.update(_headers())
    return prepared


def _get_same_origin(session, url, params, allowed_origin):
    """GET url with the Canvas token, following only same-origin redirects."""
    for _ in range(MAX_REDIRECTS + 1):
        prepared = _prepare_same_origin(session, url, params, allowed_origin)
        settings = session.merge_environment_settings(prepared.url, {}, None, None, None)
        resp = session.send(prepared, allow_redirects=False, timeout=30, **settings)
        if not resp.is_redirect:
            return resp
        url = urljoin(prepared.url, resp.headers["Location"])
        params = None
        resp.close()
    raise requests.TooManyRedirects(f"Exceeded {MAX_REDIRECTS} redirects")


def _paginated_get(url, params=None, max_items=200):
    """Fetch all pages up to max_items, following Canvas Link headers.

    Every request, including Link "next" pages and redirects, must stay on the
    scheme, host and port of CANVAS_BASE_URL, since each carries the token.
    """
    scheme, host, port, _ = _origin(requests.Request("GET", CANVAS_BASE_URL).prepare().url)
    allowed_origin = (scheme, host, port)
    results = []
    with requests.Session() as session:
        while url and len(results) < max_items:
            resp = _get_same_origin(session, url, params, allowed_origin)
            resp.raise_for_status()
            results.extend(resp.json())
            params = None  # params are included in the Link URL for subsequent pages
            next_url = resp.links.get("next", {}).get("url")
            url = urljoin(resp.url, next_url) if next_url else None
    return results[:max_items]


# =========================================================================
# Commands
# =========================================================================


def list_courses(args):
    """List enrolled courses."""
    _check_config()
    url = f"{CANVAS_BASE_URL}/api/v1/courses"
    params = {"per_page": args.per_page}
    if args.enrollment_state:
        params["enrollment_state"] = args.enrollment_state
    try:
        courses = _paginated_get(url, params)
    except requests.HTTPError as e:
        print(f"API error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)
    except (CanvasOriginError, requests.TooManyRedirects) as e:
        print(f"API error: {e}", file=sys.stderr)
        sys.exit(1)
    output = [
        {
            "id": c["id"],
            "name": c.get("name", ""),
            "course_code": c.get("course_code", ""),
            "enrollment_term_id": c.get("enrollment_term_id"),
            "start_at": c.get("start_at"),
            "end_at": c.get("end_at"),
            "workflow_state": c.get("workflow_state", ""),
        }
        for c in courses
    ]
    print(json.dumps(output, indent=2))


def list_assignments(args):
    """List assignments for a course."""
    _check_config()
    url = f"{CANVAS_BASE_URL}/api/v1/courses/{args.course_id}/assignments"
    params = {"per_page": args.per_page}
    if args.order_by:
        params["order_by"] = args.order_by
    try:
        assignments = _paginated_get(url, params)
    except requests.HTTPError as e:
        print(f"API error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)
    except (CanvasOriginError, requests.TooManyRedirects) as e:
        print(f"API error: {e}", file=sys.stderr)
        sys.exit(1)
    output = [
        {
            "id": a["id"],
            "name": a.get("name", ""),
            "description": (a.get("description") or "")[:500],
            "due_at": a.get("due_at"),
            "points_possible": a.get("points_possible"),
            "submission_types": a.get("submission_types", []),
            "html_url": a.get("html_url", ""),
            "course_id": a.get("course_id"),
        }
        for a in assignments
    ]
    print(json.dumps(output, indent=2))


# =========================================================================
# CLI parser
# =========================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Canvas LMS API CLI for Hermes Agent"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- list_courses ---
    p = sub.add_parser("list_courses", help="List enrolled courses")
    p.add_argument("--per-page", type=int, default=50, help="Results per page (default 50)")
    p.add_argument(
        "--enrollment-state",
        default="",
        help="Filter by enrollment state (active, invited_or_pending, completed)",
    )
    p.set_defaults(func=list_courses)

    # --- list_assignments ---
    p = sub.add_parser("list_assignments", help="List assignments for a course")
    p.add_argument("course_id", help="Canvas course ID")
    p.add_argument("--per-page", type=int, default=50, help="Results per page (default 50)")
    p.add_argument(
        "--order-by",
        default="",
        help="Order by field (due_at, name, position)",
    )
    p.set_defaults(func=list_assignments)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
