"""Login and audit log for the risk simulator.

Login mode = env HIGHCOST_AUTH, or `auth` under [app] in .streamlit/secrets.toml:

  oidc      Single sign-on (Microsoft Entra ID, Okta, Google ...) through Streamlit's
            st.login. Configure the [auth] section of .streamlit/secrets.toml, see
            .streamlit/secrets.toml.example. Optional allow-list: [app] allowed_emails
            and/or allowed_domains.
  password  One shared password: env HIGHCOST_APP_PASSWORD or [app] password.
            Users also type their name, so the audit log says who it was.
  none      No login, for a laptop with synthetic data only.

Default: oidc if an [auth] section exists, else password if one is set, else none.
On a shared server set HIGHCOST_REQUIRE_AUTH=1: the app then refuses to start in mode none.

Audit log: one JSON line per event (login, failed login, patient viewed, file uploaded)
in logs/app_audit.jsonl (env HIGHCOST_AUDIT_LOG). It records who, when and what kind of
action - never MRNs, file names or visit data.
"""
from __future__ import annotations

import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


def _secret(section: str, key: str | None = None):
    """Read st.secrets without failing when there is no secrets.toml."""
    try:
        if section not in st.secrets:
            return None
        return st.secrets[section] if key is None else st.secrets[section].get(key)
    except Exception:
        return None


def _as_list(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        value = value.split(",")
    return [v.strip().lower() for v in value if v.strip()]


def auth_mode() -> str:
    mode = os.getenv("HIGHCOST_AUTH") or _secret("app", "auth")
    if not mode:
        mode = "oidc" if _secret("auth") else "password" if _password() else "none"
    mode = mode.lower()
    if mode not in ("oidc", "password", "none"):
        raise ValueError(f"Unknown HIGHCOST_AUTH mode {mode!r} (use oidc, password or none)")
    return mode


def _password() -> str | None:
    return os.getenv("HIGHCOST_APP_PASSWORD") or _secret("app", "password")


def audit(user: str, action: str, **fields) -> None:
    path = Path(os.getenv("HIGHCOST_AUDIT_LOG") or ROOT / "logs" / "app_audit.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "user": user,
             "action": action, **fields}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, default=str) + "\n")


def _allowed(email: str) -> bool:
    emails = _as_list(_secret("app", "allowed_emails") or os.getenv("HIGHCOST_ALLOWED_EMAILS"))
    domains = _as_list(_secret("app", "allowed_domains") or os.getenv("HIGHCOST_ALLOWED_DOMAINS"))
    if not emails and not domains:
        return True
    email = (email or "").lower()
    return email in emails or email.rsplit("@", 1)[-1] in domains


def require_login() -> str:
    """Show the login screen until the user is signed in; returns the user's identity."""
    mode = auth_mode()
    if mode == "none":
        if os.getenv("HIGHCOST_REQUIRE_AUTH") == "1":
            st.error("Login is required on this server (HIGHCOST_REQUIRE_AUTH=1) but none is "
                     "configured. Set HIGHCOST_AUTH=oidc (with [auth] in secrets.toml) or a password.")
            st.stop()
        st.sidebar.warning("No login configured: for local use with synthetic data only.")
        return "local"

    if mode == "oidc":
        if not st.user.is_logged_in:
            st.title("🏥 High-cost risk simulator")
            st.info("Sign in with your organization account to continue.")
            st.button("Sign in", on_click=st.login, type="primary")
            st.stop()
        email = st.user.get("email") or st.user.get("name") or "unknown"
        if not _allowed(email):
            if not st.session_state.get("_denied_logged"):
                audit(email, "access_denied")
                st.session_state["_denied_logged"] = True
            st.error(f"{email} is not allowed to use this app. Ask the model owner for access.")
            st.button("Sign out", on_click=st.logout)
            st.stop()
        user = email
    else:
        user = _password_gate()

    if not st.session_state.get("_login_logged"):
        audit(user, "login", mode=mode)
        st.session_state["_login_logged"] = True
    st.sidebar.caption(f"Signed in as **{user}**")
    if st.sidebar.button("Sign out"):
        audit(user, "logout")
        for k in ("_auth_user", "_login_logged"):
            st.session_state.pop(k, None)
        if mode == "oidc":
            st.logout()
        st.rerun()
    return user


def _password_gate() -> str:
    if st.session_state.get("_auth_user"):
        return st.session_state["_auth_user"]
    expected = _password()
    if not expected:
        st.error("HIGHCOST_AUTH=password but no password is set (HIGHCOST_APP_PASSWORD or [app] password).")
        st.stop()
    st.title("🏥 High-cost risk simulator")
    with st.form("login"):
        name = st.text_input("Your name")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if name.strip() and hmac.compare_digest(password.encode(), expected.encode()):
            st.session_state["_auth_user"] = name.strip()
            st.rerun()
        audit(name.strip() or "(blank)", "login_failed")
        st.error("Wrong name or password.")
    st.stop()
