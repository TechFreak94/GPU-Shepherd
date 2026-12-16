"""Password hashing (scrypt, standard library), the first-run admin password, what keeps a login
valid (session_stamp), the limit on wrong logins (LoginLimiter), the API token and the limited
token for AI agents (agent token)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import threading
import time
from pathlib import Path

from .config import Settings, Store

# OWASP's minimum for scrypt (Password Storage Cheat Sheet): N=2^17, r=8, p=1, about 128 MB and a
# few tenths of a second per hash. A hash keeps its own cost, so older ones (2^14) still verify, and
# a login with one saves a new hash (needs_rehash). At most HASHING hashes run at once, so a burst
# of logins can't take more than a few hundred MB.
COST = 2 ** 17
N, R, P = COST, 8, 1
HASHING = threading.BoundedSemaphore(2)
MIN_LENGTH = 10           # for a password the admin picks (Settings, or --reset-password)
# No look-alikes (0/O, 1/l/I) and no punctuation: the first password is often read off a terminal
# and typed in by hand on another machine.
ALPHABET = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def generate_password(length: int = 16) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(length))


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int, dklen: int) -> bytes:
    if n > 2 ** 20 or r > 32 or p > 16:          # a hand-edited settings file can't ask for gigabytes
        raise ValueError("scrypt cost out of range")
    with HASHING:
        return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, dklen=dklen,
                              maxmem=256 * r * n + 2 ** 20)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, N, R, P, 32)
    return "scrypt${}${}${}${}${}".format(N, R, P, base64.b64encode(salt).decode(), base64.b64encode(digest).decode())


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        calc = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p), len(base64.b64decode(digest)))
        return hmac.compare_digest(calc, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


def needs_rehash(stored: str) -> bool:
    """True when a hash was made with less work than hash_password does today."""
    try:
        algo, n, r, p, _salt, _digest = stored.split("$")
        return algo != "scrypt" or int(n) < N or int(r) < R or int(p) < P
    except ValueError:
        return True


def same(a: str, b: str) -> bool:
    """Compare two strings without telling how much of them matched (any characters, not only ASCII)."""
    return hmac.compare_digest(a.encode(), b.encode())


def session_stamp(settings: Settings) -> str:
    """What a login cookie must carry to still count. It changes when the password does (changed
    under Settings, or reset with --reset-password) and at every logout (session_epoch), so a
    cookie copied before that stops working although its signature is still good."""
    text = f"{settings.session_epoch}:{settings.password_hash}".encode()
    return hmac.new(settings.session_secret.encode(), text, hashlib.sha256).hexdigest()[:32]


class LoginLimiter:
    """Slows down password guessing: after MAX wrong logins from one address within WINDOW
    seconds, that address waits until the oldest of them is WINDOW old. A second, higher limit
    counts every address together, for a guesser who has many. Kept in memory: a restart clears
    it, and --reset-password never goes through it."""
    MAX, MAX_ALL, WINDOW = 5, 50, 300

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._failed: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, now: float) -> None:
        for client, times in list(self._failed.items()):
            times[:] = [t for t in times if now - t < self.WINDOW]
            if not times:
                del self._failed[client]

    def wait(self, client: str) -> int:
        """Seconds this address has to wait before its next try (0 = it may try now)."""
        with self._lock:
            now = self.clock()
            self._recent(now)
            own = self._failed.get(client, [])
            everyone = sorted(t for times in self._failed.values() for t in times)
            if len(own) >= self.MAX:
                return max(int(self.WINDOW - (now - own[-self.MAX])) + 1, 1)
            if len(everyone) >= self.MAX_ALL:
                return max(int(self.WINDOW - (now - everyone[-self.MAX_ALL])) + 1, 1)
            return 0

    def failed(self, client: str) -> None:
        with self._lock:
            self._failed.setdefault(client, []).append(self.clock())

    def passed(self, client: str) -> None:
        with self._lock:
            self._failed.pop(client, None)


def initial_password_file(store: Store) -> Path:
    return store.root / "INITIAL_PASSWORD.txt"


def _write_initial(store: Store, user: str, password: str) -> None:
    path = initial_password_file(store)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)    # never readable by others, even briefly
    os.fchmod(fd, 0o600)                                                 # an older file keeps its mode otherwise
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"GPU Shepherd first login\nuser: {user}\npassword: {password}\n"
                "Change it under Settings; this file is deleted when you do.\n")


def ensure_admin(store: Store) -> str | None:
    """Make sure an admin password exists. Returns the password if one was just generated."""
    settings = store.settings()
    if settings.password_hash:
        return None
    password = os.environ.get("SHEPHERD_ADMIN_PASSWORD") or generate_password()
    settings.password_hash = hash_password(password)
    store.save_settings(settings)
    if os.environ.get("SHEPHERD_ADMIN_PASSWORD"):
        initial_password_file(store).unlink(missing_ok=True)   # left from an earlier run: no longer true
        return None
    _write_initial(store, settings.admin_user, password)
    return password


def reset_admin(store: Store, password: str = "") -> tuple[str, str]:
    """Give the admin a new password (for a lost one): the one given, or a generated one when none
    is. A generated one is also kept in INITIAL_PASSWORD.txt; a chosen one is not written anywhere,
    and an old INITIAL_PASSWORD.txt is deleted, as it no longer holds the password. Returns
    (user, password)."""
    if password and len(password) < MIN_LENGTH:
        raise ValueError(f"Use at least {MIN_LENGTH} characters.")
    settings = store.settings()
    chosen = bool(password)
    password = password or generate_password()
    settings.password_hash = hash_password(password)
    store.save_settings(settings)
    if chosen:
        initial_password_file(store).unlink(missing_ok=True)
    else:
        _write_initial(store, settings.admin_user, password)
    return settings.admin_user, password


# --------------------------------------------------------------------------- API token
# The JSON API (api.py) and the `gpu-shepherd` command authenticate with one token, kept in the data
# folder readable only by its owner: whoever can read it can already change everything there.

def api_token_file(store: Store) -> Path:
    return store.root / "api-token"


def api_token(store: Store) -> str:
    """The API token, made on first use."""
    path = api_token_file(store)
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        token = ""
    return token or new_api_token(store)


def new_api_token(store: Store) -> str:
    """Replace the API token; the old one stops working at once."""
    token = "gs-" + secrets.token_urlsafe(32)
    path = api_token_file(store)
    tmp = path.with_name(".api-token.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token + "\n")
    tmp.replace(path)
    return token


def check_api_token(store: Store, presented: str) -> bool:
    return bool(presented) and hmac.compare_digest(presented.encode(), api_token(store).encode())


# --------------------------------------------------------------------------- agent token
# A second token for AI agents (the MCP server, mcp.py): it is accepted only by /api/v1/mcp, whose
# tools leave out passwords, folders, updates' branch, power and deleting. Only its SHA-256 is kept
# (the token is random, so a plain hash is enough), and it is shown once, when it is made.

def agent_token_file(store: Store) -> Path:
    return store.root / "agent-token.sha256"


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def has_agent_token(store: Store) -> bool:
    return agent_token_file(store).is_file()


def new_agent_token(store: Store) -> str:
    """Make the agent token (replacing any earlier one) and return it; only its hash is kept."""
    token = "gsa-" + secrets.token_urlsafe(32)
    path = agent_token_file(store)
    tmp = path.with_name(".agent-token.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(_digest(token) + "\n")
    tmp.replace(path)
    return token


def remove_agent_token(store: Store) -> bool:
    """Forget the agent token; True if there was one."""
    try:
        agent_token_file(store).unlink()
        return True
    except FileNotFoundError:
        return False


def check_agent_token(store: Store, presented: str) -> bool:
    if not presented.startswith("gsa-"):
        return False
    try:
        kept = agent_token_file(store).read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return bool(kept) and hmac.compare_digest(_digest(presented).encode(), kept.encode())
