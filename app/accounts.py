"""Accounts, plans and monthly usage (SQLite). Passwords are stored as scrypt hashes, never in clear.
Enabled with ACCOUNTS=1. Without it the app keeps the old single-password / open modes."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

TERMS_VERSION = "2026-12-21"
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,24}$")
DEFAULT_PLANS = {                       # units per month: 1 unit = one AI image (render, object edit, AI sky); no-AI tools are free
    "free": {"label": "Free", "units": 15},
    "pro": {"label": "Pro", "units": 300},
    "studio": {"label": "Studio", "units": 1500},
}


PLANS_FILE = None                       # set by the app: where the admin screen saves the plan list
_KEY = re.compile(r"^[a-z0-9_]{2,20}$")


def clean_plans(raw):
    """Validate an admin-edited plan list. Returns {key: {label, units, price, stripe_price}}; raises ValueError with a plain message."""
    if not isinstance(raw, dict) or "free" not in raw:
        raise ValueError("There must be a plan called 'free'.")
    out = {}
    for k, v in raw.items():
        if not _KEY.match(str(k)):
            raise ValueError(f"Plan id '{k}' must be 2-20 lowercase letters, digits or _.")
        if not isinstance(v, dict):
            raise ValueError(f"Plan '{k}' is not valid.")
        try:
            units = float(v.get("units", 0))
        except (TypeError, ValueError):
            raise ValueError(f"Plan '{k}': images per month must be a number.")
        if not (0 <= units <= 1e6):
            raise ValueError(f"Plan '{k}': images per month must be between 0 and 1,000,000.")
        label = str(v.get("label", "") or k).strip()[:30] or k
        out[k] = {"label": label, "units": units, "price": str(v.get("price", "") or "").strip()[:24], "stripe_price": str(v.get("stripe_price", "") or "").strip()[:80]}
    if len(out) > 12:
        raise ValueError("At most 12 plans.")
    return out


def plans():
    base = {k: dict(v, price=v.get("price", ""), stripe_price="") for k, v in DEFAULT_PLANS.items()}
    try:
        extra = json.loads(os.getenv("PLANS_JSON", "") or "{}")
        base = {**base, **{k: {"label": str(v.get("label", k)), "units": float(v.get("units", 0)), "price": str(v.get("price", "")), "stripe_price": ""} for k, v in extra.items()}}
    except Exception:
        pass
    try:
        if PLANS_FILE and Path(PLANS_FILE).is_file():
            return clean_plans(json.loads(Path(PLANS_FILE).read_text()))      # the admin screen's list wins
    except Exception:
        pass
    return base


def save_plans(raw):
    clean = clean_plans(raw)
    Path(PLANS_FILE).write_text(json.dumps(clean, indent=1))
    return clean


class Accounts:
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._db() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, email TEXT UNIQUE, salt TEXT, pw TEXT, created REAL, plan TEXT DEFAULT 'free',
                is_admin INTEGER DEFAULT 0, terms_at REAL, terms_version TEXT, stripe_customer TEXT DEFAULT '', disabled INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS usage(user_id TEXT, month TEXT, units REAL DEFAULT 0, PRIMARY KEY(user_id, month));""")

    def _db(self):
        c = sqlite3.connect(self.path, timeout=15); c.row_factory = sqlite3.Row
        return c

    @staticmethod
    def _hash(pw, salt):
        return hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1, dklen=32).hex()

    def create(self, email, password, accept_terms, admin=False, plan="free"):
        email = (email or "").strip().lower()
        if not EMAIL_RE.match(email):
            raise ValueError("Enter a valid email address.")
        if len(password or "") < 8:
            raise ValueError("The password needs at least 8 characters.")
        if not accept_terms:
            raise ValueError("Please accept the terms of use.")
        uid = secrets.token_hex(8); salt = secrets.token_hex(16)
        try:
            with self._lock, self._db() as c:
                c.execute("INSERT INTO users(id,email,salt,pw,created,plan,is_admin,terms_at,terms_version) VALUES(?,?,?,?,?,?,?,?,?)",
                          (uid, email, salt, self._hash(password, salt), time.time(), plan, int(admin), time.time(), TERMS_VERSION))
        except sqlite3.IntegrityError:
            raise ValueError("An account with this email already exists.")
        return uid

    def authenticate(self, email, password):
        with self._db() as c:
            r = c.execute("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
        if not r or r["disabled"]:
            self._hash(password or "", "00" * 16)          # same work either way: no hint whether the email exists
            return None
        return r["id"] if hmac.compare_digest(self._hash(password or "", r["salt"]), r["pw"]) else None

    def get(self, uid):
        with self._db() as c:
            r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        return dict(r) if r else None

    def by_email(self, email):
        with self._db() as c:
            r = c.execute("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
        return dict(r) if r else None

    def set_plan(self, uid, plan, customer=None):
        with self._lock, self._db() as c:
            c.execute("UPDATE users SET plan=? WHERE id=?", (plan, uid))
            if customer: c.execute("UPDATE users SET stripe_customer=? WHERE id=?", (customer, uid))

    def users(self):
        with self._db() as c:
            return [dict(r) for r in c.execute("SELECT id,email,plan,is_admin,created,disabled FROM users ORDER BY created")]

    # ---- usage ----
    @staticmethod
    def month():
        return time.strftime("%Y-%m", time.gmtime())

    def used(self, uid):
        with self._db() as c:
            r = c.execute("SELECT units FROM usage WHERE user_id=? AND month=?", (uid, self.month())).fetchone()
        return float(r["units"]) if r else 0.0

    def limit(self, user):
        if user.get("is_admin"):
            return None
        return plans().get(user.get("plan") or "free", plans()["free"])["units"]

    def refund(self, uid, units):
        with self._lock, self._db() as c:
            c.execute("UPDATE usage SET units=MAX(0, units-?) WHERE user_id=? AND month=?", (units, uid, self.month()))

    def can_use(self, uid, units):
        """(ok, used, limit). Unlimited when limit is None."""
        u = self.get(uid)
        if not u:
            return False, 0.0, 0.0
        lim = self.limit(u); used = self.used(uid)
        return (lim is None or used + units <= lim), used, lim

    def charge(self, uid, units):
        if units <= 0:
            return
        with self._lock, self._db() as c:
            c.execute("INSERT INTO usage(user_id,month,units) VALUES(?,?,?) ON CONFLICT(user_id,month) DO UPDATE SET units=units+?",
                      (uid, self.month(), units, units))


# ---- tokens: u.<uid>.<expiry>.<signature> ----
def make_user_token(secret, uid, days=30):
    exp = int(time.time() + 86400 * days)
    body = f"{uid}.{exp}"
    return f"u.{body}.{hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()[:32]}"


def read_user_token(secret, token):
    """uid if the token is genuine and unexpired, else None."""
    try:
        tag, uid, exp, sig = token.split(".")
        if tag != "u":
            return None
        good = hmac.new(secret.encode(), f"{uid}.{exp}".encode(), hashlib.sha256).hexdigest()[:32]
        return uid if hmac.compare_digest(sig, good) and int(exp) > time.time() and re.fullmatch(r"[a-f0-9]{16}", uid) else None
    except Exception:
        return None


# ---- Stripe (no SDK: plain HTTPS). Built from Stripe's public docs; not exercised against a live Stripe account. ----
def stripe_verify(payload: bytes, header: str, secret: str, tolerance=300):
    """Check a webhook's `Stripe-Signature: t=...,v1=...` header (HMAC-SHA256 over "t.payload")."""
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        t = parts["t"]
        if abs(time.time() - int(t)) > tolerance:
            return False
        want = hmac.new(secret.encode(), t.encode() + b"." + payload, hashlib.sha256).hexdigest()
        return any(hmac.compare_digest(want, v) for k, v in (p.split("=", 1) for p in header.split(",")) if k == "v1")
    except Exception:
        return False
