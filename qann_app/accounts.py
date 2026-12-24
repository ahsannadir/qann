"""Google sign-in helpers for QANN.

The OAuth 2.0 authorization-code flow runs on the server:

  1. authorize_url() sends the browser to Google with a random state value.
  2. Google sends the browser back to /auth/google/callback with a code.
  3. exchange_code() swaps the code for an access token (server to server).
  4. fetch_userinfo() reads the Google subject id, email, name and picture.

Local runs use urllib. The hosted Worker has no urllib, so its branch uses the
Workers `fetch` API through pyodide.ffi.run_sync, the same way cloud.py talks
to D1 and R2.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from .storage import cloud

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
SCOPES = "openid email profile"


class GoogleAuthError(Exception):
    """A Google sign-in step failed; the message is safe to show to the user."""


def authorize_url(client_id, redirect_uri, state):
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": SCOPES,
        "state": state,
        "prompt": "select_account",
        "access_type": "online",
    }
    return AUTH_URL + "?" + urllib.parse.urlencode(params)


def exchange_code(client_id, client_secret, redirect_uri, code):
    """Swap the callback code for an access token. Returns the token string."""
    payload = _http_json(
        TOKEN_URL,
        method="POST",
        headers={"Accept": "application/json"},
        form={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
    )
    token = payload.get("access_token")
    if not token:
        raise GoogleAuthError("Google did not return an access token.")
    return str(token)


def fetch_userinfo(access_token):
    """Read the signed-in Google profile: sub, email, name, picture."""
    payload = _http_json(
        USERINFO_URL,
        method="GET",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {access_token}",
        },
    )
    if not isinstance(payload, dict):
        raise GoogleAuthError("Google returned an unexpected profile response.")
    return payload


def _http_json(url, method="GET", headers=None, form=None):
    if cloud.ACTIVE:
        return _cloud_json(url, method, headers, form)
    return _local_json(url, method, headers, form)


def _parse_json(body):
    try:
        return json.loads(body) if body else {}
    except ValueError:
        raise GoogleAuthError("Google returned a response that is not JSON.") from None


def _local_json(url, method, headers, form):
    data = urllib.parse.urlencode(form).encode("utf-8") if form is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=dict(headers or {}))
    if data is not None:
        request.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise GoogleAuthError(
            f"Google returned HTTP {exc.code}. Check the client ID, client secret "
            "and redirect URI."
        ) from None
    except OSError as exc:
        raise GoogleAuthError(f"Could not reach Google: {exc}") from None
    payload = _parse_json(body)
    if isinstance(payload, dict) and payload.get("error") and not payload.get("access_token"):
        detail = payload.get("error_description") or payload.get("error")
        raise GoogleAuthError(f"Google rejected the request: {detail}")
    return payload


def _cloud_json(url, method, headers, form):
    from js import fetch
    from pyodide.ffi import run_sync, to_js

    options = {"method": method, "headers": dict(headers or {})}
    if form is not None:
        options["headers"]["Content-Type"] = "application/x-www-form-urlencoded"
        options["body"] = urllib.parse.urlencode(form)
    try:
        response = run_sync(fetch(url, to_js(options)))
        status = int(response.status)
        body = run_sync(response.text())
    except Exception as exc:  # noqa: BLE001 - keep the sign-in failure readable
        raise GoogleAuthError(f"Could not reach Google: {exc}") from None
    if status >= 400:
        raise GoogleAuthError(
            f"Google returned HTTP {status}. Check the client ID, client secret "
            "and redirect URI."
        )
    payload = _parse_json(body)
    if isinstance(payload, dict) and payload.get("error") and not payload.get("access_token"):
        detail = payload.get("error_description") or payload.get("error")
        raise GoogleAuthError(f"Google rejected the request: {detail}")
    return payload
