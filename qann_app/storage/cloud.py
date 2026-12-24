"""Cloudflare storage layer for QANN: D1 (metadata) + R2 (files).

Local runs keep using SQLite and the disk (`cloud.ACTIVE` is False). The
hosted Worker sets QANN_STORAGE=cloud; then:

  * `DB` is a marker object passed as the DB path to db.py, which swaps its
    SQLite connection for a D1 connection.
  * `CloudPath` behaves like the small part of pathlib the app uses, but
    stores every object in the R2 bucket (keys are "data/...").

D1 and R2 calls are async in Cloudflare Workers. Flask handlers are
synchronous, so each call goes through `pyodide.ffi.run_sync`.
"""

from __future__ import annotations

import io
import os
from pathlib import Path, PurePosixPath

ACTIVE = os.environ.get("QANN_STORAGE", "local").strip().lower() == "cloud"

BOOTED = False
_state = {"env": None}


# --------------------------------------------------------------- bindings

def set_env(env):
    _state["env"] = env


def env():
    current = _state["env"]
    if current is None:
        raise RuntimeError("Cloudflare bindings are not ready on this request.")
    return current


def env_text(name):
    """Read a text/secret binding, or None when it is missing."""
    current = _state["env"]
    if current is None:
        return None
    try:
        value = getattr(current, name)
    except Exception:  # noqa: BLE001 - missing binding
        return None
    if value is None:
        return None
    return str(value)


def _run(awaitable):
    from pyodide.ffi import run_sync
    return run_sync(awaitable)


def _scalar(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _uint8(bytes(value))
    return value


def _as_python(value):
    """Convert a binding result to plain Python when it is still a JS proxy."""
    if value is None:
        return None
    if isinstance(value, (dict, list, str, int, float, bool, bytes, bytearray, memoryview)):
        return value
    to_py = getattr(value, "to_py", None)
    if to_py is not None:
        try:
            return to_py()
        except Exception:  # noqa: BLE001
            pass
        try:
            return to_py(default_converter=lambda obj, convert, cache: getattr(obj, "to_py", lambda: obj)())
        except Exception:  # noqa: BLE001
            pass
    return value


# --------------------------------------------------------------------- D1

def d1_execute(sql, params=()):
    """Run one statement. Returns {'rows': [...], 'last_row_id': int}."""
    db = env().DB
    stmt = db.prepare(sql)
    if params:
        stmt = stmt.bind(*[_scalar(p) for p in params])
    head = ""
    for token in str(sql).split():
        head = token.upper()
        break
    if head in ("SELECT", "WITH", "PRAGMA", "EXPLAIN"):
        result = _run(stmt.all())
    else:
        result = _run(stmt.run())
    result = _as_python(result)
    if not isinstance(result, dict):
        try:
            result = dict(result)
        except Exception:  # noqa: BLE001
            result = {}
    meta = _as_python(result.get("meta")) or {}
    rows = _as_python(result.get("results")) or []
    return {
        "rows": [_plain(row) for row in rows],
        "last_row_id": int(meta.get("last_row_id") or meta.get("lastRowId") or 0),
    }


def _plain(row):
    row = _as_python(row)
    if isinstance(row, dict):
        return {str(key): value for key, value in row.items()}
    try:
        keys = list(row.keys())
        return {str(key): row[key] for key in keys}
    except Exception:  # noqa: BLE001
        return {}


class DB:
    """Marker used as DB_PATH in cloud mode; db.py maps it to D1."""


# --------------------------------------------------------------------- R2

def _bucket():
    return env().FILES


def r2_get(key):
    obj = _run(_bucket().get(key))
    if obj is None:
        return None
    raw = _as_python(_run(obj.arrayBuffer()))
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    from js import Uint8Array
    return bytes(Uint8Array.new(raw).to_py())


def r2_head(key):
    obj = _run(_bucket().head(key))
    if obj is None:
        return None
    return obj


def r2_put(key, data):
    payload = data if isinstance(data, str) else bytes(data)
    _run(_bucket().put(key, payload))


def r2_delete(key):
    _run(_bucket().delete(key))


def r2_list(prefix):
    from pyodide.ffi import to_js
    keys = []
    cursor = None
    while True:
        options = {"prefix": prefix, "limit": 1000}
        if cursor:
            options["cursor"] = cursor
        result = _run(_bucket().list(to_js(options)))
        data = _as_python(result)
        if not isinstance(data, dict):
            data = dict(data)
        for entry in data.get("objects") or []:
            if isinstance(entry, dict):
                key = entry.get("key")
            else:
                key = entry.key
            if key:
                keys.append(str(key))
        if not data.get("truncated"):
            break
        cursor = data.get("cursor")
        if not cursor:
            break
    return keys


def r2_delete_tree(prefix):
    if not prefix:
        return
    for key in r2_list(prefix + "/"):
        r2_delete(key)
    if r2_head(prefix) is not None:
        r2_delete(prefix)


# ------------------------------------------------------------ path objects

class _Sink(io.BytesIO):
    """BytesIO that writes back to R2 when the handle closes."""

    def __init__(self, path, initial=b"", append=False):
        super().__init__(initial)
        if append:
            self.seek(0, io.SEEK_END)
        self._target = path

    def close(self):
        if not self.closed:
            self._target.write_bytes(self.getvalue())
        super().close()


class CloudPath:
    """A path-like handle for R2 objects under a root prefix ("data/...")."""

    def __init__(self, key):
        self._key = str(key).strip("/")

    # --- path-like behaviour
    def __truediv__(self, other):
        other = str(other)
        if not self._key:
            return CloudPath(other)
        return CloudPath(self._key + "/" + other)

    def __str__(self):
        return self._key

    def __repr__(self):
        return f"CloudPath({self._key!r})"

    def __eq__(self, other):
        return isinstance(other, CloudPath) and other._key == self._key

    def __hash__(self):
        return hash(self._key)

    def __lt__(self, other):
        return str(self._key) < str(other)

    @property
    def name(self):
        return PurePosixPath(self._key).name

    @property
    def stem(self):
        return PurePosixPath(self._key).stem

    @property
    def suffix(self):
        return PurePosixPath(self._key).suffix

    @property
    def parent(self):
        parent = str(PurePosixPath(self._key).parent)
        return CloudPath("" if parent == "." else parent)

    @property
    def parts(self):
        return tuple(p for p in self._key.split("/") if p)

    def with_suffix(self, suffix):
        return CloudPath(str(PurePosixPath(self._key).with_suffix(suffix)))

    def with_name(self, name):
        return CloudPath(str(PurePosixPath(self._key).with_name(name)))

    def relative_to(self, root):
        root_key = root._key if isinstance(root, CloudPath) else str(root).strip("/")
        prefix = root_key + "/" if root_key else ""
        if not self._key.startswith(prefix):
            raise ValueError(f"{self._key} is not under {root_key}")
        return PurePosixPath(self._key[len(prefix):])

    def as_posix(self):
        return self._key

    # --- queries
    def is_file(self):
        if not self._key:
            return False
        return r2_head(self._key) is not None

    def is_dir(self):
        prefix = (self._key + "/") if self._key else ""
        return bool(r2_list(prefix))

    def exists(self):
        return self.is_dir() or self.is_file()

    def stat(self):
        obj = r2_head(self._key) if self._key else None
        size = int(obj.size) if obj is not None else 0
        return _Stat(size)

    # --- reading / writing
    def read_bytes(self):
        data = r2_get(self._key) if self._key else None
        if data is None:
            raise FileNotFoundError(self._key)
        return data

    def write_bytes(self, data):
        r2_put(self._key, bytes(data))
        return len(data)

    def read_text(self, encoding=None, errors=None):
        return self.read_bytes().decode(encoding or "utf-8", errors or "strict")

    def write_text(self, data, encoding=None, errors=None, newline=None):
        text = str(data)
        if newline is not None:
            text = text.replace("\r\n", "\n").replace("\n", newline)
        return self.write_bytes(text.encode(encoding or "utf-8", errors or "strict"))

    def open(self, mode="r", encoding=None, errors=None, newline=None):
        binary = "b" in mode
        if "r" in mode and "+" not in mode:
            data = b""
            if self.is_file():
                data = self.read_bytes()
            if binary:
                return io.BytesIO(data)
            return io.StringIO(
                data.decode(encoding or "utf-8", errors or "strict"),
                newline=newline,
            )
        initial = b""
        if ("a" in mode or "+" in mode) and self.is_file():
            initial = self.read_bytes()
        sink = _Sink(self, initial, append=("a" in mode))
        if binary:
            return sink
        return io.TextIOWrapper(
            sink, encoding=encoding or "utf-8", errors=errors, newline=newline
        )

    # file-object methods so zipfile.ZipFile(path) can read from R2
    def _buffer(self):
        buf = getattr(self, "_cache", None)
        if buf is None:
            buf = io.BytesIO(self.read_bytes() if self.is_file() else b"")
            self._cache = buf
        return buf

    def read(self, size=-1):
        return self._buffer().read(size)

    def seek(self, offset, whence=0):
        return self._buffer().seek(offset, whence)

    def tell(self):
        return self._buffer().tell()

    def seekable(self):
        return True

    def readable(self):
        return True

    def writable(self):
        return False

    # --- listing / deleting
    def iterdir(self):
        prefix = (self._key + "/") if self._key else ""
        children = {}
        for key in r2_list(prefix):
            rest = key[len(prefix):]
            if not rest:
                continue
            head, sep, _tail = rest.partition("/")
            children[head] = children.get(head, False) or bool(sep)
        return [CloudPath(prefix + name) for name in sorted(children)]

    def rglob(self, pattern="*"):
        prefix = (self._key + "/") if self._key else ""
        return [CloudPath(key) for key in r2_list(prefix) if key != self._key]

    def glob(self, pattern):
        return self.rglob(pattern)

    def unlink(self, missing_ok=False):
        if r2_head(self._key) is None:
            if missing_ok:
                return
            raise FileNotFoundError(self._key)
        r2_delete(self._key)

    def mkdir(self, parents=False, exist_ok=False):
        return None

    def delete_tree(self):
        r2_delete_tree(self._key)


class _Stat:
    def __init__(self, size):
        self.st_size = size


def rmtree(path, ignore_errors=False):
    """shutil.rmtree for both disk paths and CloudPath."""
    if isinstance(path, CloudPath):
        try:
            path.delete_tree()
        except Exception:  # noqa: BLE001
            if not ignore_errors:
                raise
        return
    import shutil
    shutil.rmtree(path, ignore_errors=ignore_errors)
