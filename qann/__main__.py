"""Command line for the qann library: python -m qann train|serve|app ..."""

from __future__ import annotations

import argparse
import sys

from . import QannError, app, serve, train


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qann", description="Run QANN training jobs and download the QANN app")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "serve", "app"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--api", default="", help="Base URL of the QANN site (or QANN_API_URL)")
        cmd.add_argument("--job", default="", help="Job id shown by the site (or QANN_JOB_ID)")
        cmd.add_argument("--key", default="", help="Job key (or QANN_JOB_KEY)")
        if name == "train":
            cmd.add_argument("--workdir", default="qann_job", help="Folder for the dataset, logs and checkpoint")
            cmd.add_argument("--poll", type=float, default=2.0, help="Seconds between state posts")
        elif name == "serve":
            cmd.add_argument("--workdir", default="qann_job", help="Folder that holds the trained checkpoint")
            cmd.add_argument("--poll", type=float, default=1.0, help="Seconds between inference polls")
        else:
            cmd.add_argument("--dest", default="qann-local", help="Folder for app.py and its data")
            cmd.add_argument("--force", action="store_true", help="Overwrite a non-empty dest folder")
            cmd.add_argument("--run", action="store_true", help="Start the downloaded app")
            cmd.add_argument("--port", type=int, default=5000)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            status = train(api=args.api, job=args.job, key=args.key,
                           workdir=args.workdir, poll=args.poll)
            return 0 if status == "completed" else 1
        if args.command == "serve":
            serve(api=args.api, job=args.job, key=args.key,
                  workdir=args.workdir, poll=args.poll)
            return 0
        app(api=args.api, job=args.job, key=args.key, dest=args.dest,
            force=args.force, run=args.run, port=args.port)
        return 0
    except QannError as exc:
        print(f"qann: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
