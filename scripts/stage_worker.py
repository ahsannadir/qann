#!/usr/bin/env python3
"""Prepare the Cloudflare Worker bundle sources.

Wrangler uploads every file below the entrypoint folder (worker/) as Python
modules, so worker/ must contain ONLY what the Worker needs:

  * copies of the pure-Python app modules
  * templates + static files embedded as a Python module (qann_assets.py),
    because a Worker has no filesystem to read them from
  * NOT .venv, data/, node_modules or the local trainer files

Flask and its pure-Python dependencies are copied to python_modules/ at the
repo root, which Wrangler includes as vendored packages.

Run:  .venv/bin/python scripts/stage_worker.py     (then: npx cf deploy)
"""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKER = ROOT / "worker"

MODULES = [
    "app.py",
    "qann_app/__init__.py",
    "qann_app/accounts.py",
    "qann_app/datasets.py",
    "qann_app/storage/__init__.py",
    "qann_app/storage/cloud.py",
    "qann_app/storage/db.py",
    "qann_app/specs/__init__.py",
    "qann_app/specs/detection_spec.py",
    "qann_app/specs/gan_spec.py",
    "qann_app/specs/model_spec.py",
    "qann_app/specs/text_spec.py",
    "qann_app/specs/detection_graphs.json",
]

PACKAGES = [
    "flask",
    "werkzeug",
    "jinja2",
    "markupsafe",
    "itsdangerous",
    "click",
    "blinker",
]

# Source files served to the `qann` library: `/api/jobs/<id>/code` (trainer),
# `/api/jobs/<id>/app` (local app) and `/qann.zip` (the client package).
SOURCE_FILES = [
    "app.py",
    "qann_app/__init__.py", "qann_app/accounts.py", "qann_app/datasets.py",
    "qann_app/storage/__init__.py", "qann_app/storage/cloud.py",
    "qann_app/storage/db.py",
    "qann_app/specs/__init__.py", "qann_app/specs/detection_spec.py",
    "qann_app/specs/gan_spec.py",
    "qann_app/specs/model_spec.py", "qann_app/specs/text_spec.py",
    "qann_app/specs/detection_graphs.json",
    "qann_app/engines/__init__.py", "qann_app/engines/training.py",
    "qann_app/engines/inference.py",
    "qann_app/engines/gan_training.py", "qann_app/engines/gan_inference.py",
    "qann_app/engines/text_training.py", "qann_app/engines/text_inference.py",
    "qann_app/engines/detection_training.py",
    "qann_app/engines/detection_inference.py",
    "schema.sql", "requirements.txt",
    "requirements-colab.txt", "pyproject.toml",
    "qann_core/__init__.py", "qann_core/api_client.py", "qann_core/infer.py",
    "qann_core/train.py",
    "qann/__init__.py", "qann/__main__.py", "qann/client.py",
    "qann/local.py", "qann/serve.py", "qann/train.py",
]


def qann_package_zip():
    """Zip of pyproject.toml + qann/*.py; pip installs it straight from the site."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "pyproject.toml", "pyproject.toml")
        for path in sorted((ROOT / "qann").glob("*.py")):
            archive.write(path, f"qann/{path.name}")
    return buf.getvalue()


def write_source():
    files = {}
    for name in SOURCE_FILES:
        files[name] = (ROOT / name).read_text(encoding="utf-8")
    package = base64.b64encode(qann_package_zip()).decode("ascii")
    lines = [
        '"""Training/app source served to the qann library (generated file)."""\n',
        "\n",
        f"FILES = {files!r}\n",
        f"QANN_ZIP_B64 = {package!r}\n",
    ]
    (WORKER / "qann_source.py").write_text("".join(lines), encoding="utf-8")
    return len(files), len(qann_package_zip())


def package_dirs(site_packages: Path, name: str):
    found = []
    for entry in sorted(site_packages.iterdir()):
        lowered = entry.name.lower()
        if lowered == name.lower() or lowered.startswith(name.lower() + "-") and lowered.endswith(".dist-info"):
            if entry.is_dir():
                found.append(entry)
    return found


def write_assets():
    templates = {}
    for path in sorted((ROOT / "templates").glob("*.html")):
        templates[path.name] = path.read_text(encoding="utf-8")

    static = {}
    static_root = ROOT / "static"
    for path in sorted(static_root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            rel = path.relative_to(static_root).as_posix()
            static[rel] = base64.b64encode(path.read_bytes()).decode("ascii")

    lines = [
        '"""Templates and static files embedded for the Worker (generated file)."""\n',
        "import base64\n",
        "\n",
        f"TEMPLATES = {templates!r}\n",
        f"STATIC_B64 = {static!r}\n",
        "STATIC = {name: base64.b64decode(data) for name, data in STATIC_B64.items()}\n",
    ]
    (WORKER / "qann_assets.py").write_text("".join(lines), encoding="utf-8")
    return len(templates), len(static)


def sync_python_modules():
    site = ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if not site.is_dir():
        matches = sorted((ROOT / ".venv" / "lib").glob("python*/site-packages"))
        if not matches:
            raise SystemExit(f"No .venv site-packages found under {ROOT / '.venv'}")
        site = matches[0]
    target = ROOT / "python_modules"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    def ignore(directory, names):
        skip = set()
        for name in names:
            if name == "__pycache__" or name.endswith((".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib")):
                skip.add(name)
        return skip

    copied = []
    for package in PACKAGES:
        dirs = package_dirs(site, package)
        if not dirs:
            raise SystemExit(f"Package {package!r} is not installed in {site}")
        for source in dirs:
            shutil.copytree(source, target / source.name, ignore=ignore)
            copied.append(source.name)
    # The Python Worker runtime SDK (`from workers import wsgi`). Pip picks the
    # wheel that matches Python Workers; --no-deps keeps the folder small.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
         "--target", str(target), "workers-runtime-sdk>=1.9"],
        check=True,
    )
    copied.append("workers-runtime-sdk")
    return copied


def main():
    WORKER.mkdir(exist_ok=True)
    # remove staged copies from earlier runs (worker/worker.py stays)
    for path in WORKER.rglob("*.py"):
        if path == WORKER / "worker.py":
            continue
        path.unlink()
    for path in sorted(WORKER.rglob("*"), reverse=True):
        if path.is_dir() and path != WORKER and not any(path.iterdir()):
            path.rmdir()
    for name in MODULES:
        target = WORKER / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    t_count, s_count = write_assets()
    src_count, zip_size = write_source()
    copied = sync_python_modules()
    size = sum(p.stat().st_size for p in WORKER.rglob("*") if p.is_file())
    pm_size = sum(p.stat().st_size for p in (ROOT / "python_modules").rglob("*") if p.is_file())
    print(f"worker/: {len(MODULES)} modules, {t_count} templates, {s_count} static files ({size/1024:.0f} KB)")
    print(f"source: {src_count} files + qann.zip ({zip_size/1024:.0f} KB)")
    print(f"python_modules/: {len(copied)} folders ({pm_size/1024:.0f} KB)")
    print("next: npx cf deploy")


if __name__ == "__main__":
    main()
