"""Per-user data folders. The rest of the app keeps writing to `OUT / "file.png"`; these path objects resolve to the signed-in
user's own folder (outputs/users/<id>/...) through a context variable set for each request. With no user (single-password or
open mode) they resolve to the plain outputs folder, exactly as before."""
import contextvars
import os
import re
from pathlib import Path

CURRENT_USER = contextvars.ContextVar("facade_user", default="")
_UID = re.compile(r"^[a-f0-9]{8,32}$")


def user_base(root, uid):
    root = Path(root)
    if not uid:
        return root
    if not _UID.match(uid):
        raise ValueError("bad user id")
    return root / "users" / uid


class UserPath(os.PathLike):
    """A folder (or, with leaf=True, a file path) inside the current user's data folder."""

    def __init__(self, root, sub="", leaf=False):
        self._root, self._sub, self._leaf = Path(root), sub, leaf

    def real(self):
        base = user_base(self._root, CURRENT_USER.get())
        if self._leaf:
            base.mkdir(parents=True, exist_ok=True)
            return base / self._sub
        p = base / self._sub if self._sub else base
        p.mkdir(parents=True, exist_ok=True)
        return p

    def __truediv__(self, other):
        return self.real() / other

    def __fspath__(self):
        return str(self.real())

    def __str__(self):
        return str(self.real())

    def __getattr__(self, name):
        return getattr(self.real(), name)


def all_user_dirs(root):
    """Every data folder that exists: the shared one and each user's."""
    root = Path(root)
    dirs = [root]
    u = root / "users"
    if u.is_dir():
        dirs += [d for d in sorted(u.iterdir()) if d.is_dir() and _UID.match(d.name)]
    return dirs
