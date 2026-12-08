"""Run the local SecondLook server: ``python -m secondlook.app [--host H] [--port P]``.

Serves on loopback only (``127.0.0.1`` by default; ``localhost`` is also accepted) with one
Uvicorn worker. Sets the offline environment and installs the loopback-only network guard
before anything else is imported, then loads the models in the background after startup.
"""

from __future__ import annotations

import argparse
import logging
import sys

from secondlook.app import guard
from secondlook.app.settings import DEFAULT_HOST, DEFAULT_PORT, SettingsError, check_bind_host


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m secondlook.app",
        description=(
            "SecondLook local API: a local uncertainty signal, not a truth detector. "
            "Serves on loopback only; models are loaded offline from the local cache."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="127.0.0.1 (default) or localhost")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (default 8765)")
    args = parser.parse_args(argv)
    try:
        host = check_bind_host(args.host)
    except SettingsError as exc:
        parser.error(str(exc))
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")

    guard.apply_offline_environment()
    guard.install_loopback_guard()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    from secondlook.app.runtime import (
        AnalyzerRuntime,
        production_analyzer_loader,
        production_artifact_loader,
    )
    from secondlook.app.server import create_app
    from secondlook.app.settings import AppSettings

    try:
        settings = AppSettings.from_environment()
    except SettingsError as exc:
        parser.error(str(exc))
    runtime = AnalyzerRuntime(
        load_artifacts=production_artifact_loader(settings.project_root),
        load_analyzer=production_analyzer_loader(settings.model_cache),
    )
    app = create_app(settings=settings, runtime=runtime)
    uvicorn.run(
        app,
        host=host,
        port=args.port,
        workers=1,
        proxy_headers=False,
        server_header=False,
        access_log=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
