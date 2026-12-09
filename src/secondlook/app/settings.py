"""Local application settings (``docs/API_CONTRACT.md``).

Environment variables (all optional):

- ``SECONDLOOK_APP_DB``: history database file (default ``artifacts/app/secondlook_app.duckdb``).
- ``SECONDLOOK_MODEL_CACHE``: local Hugging Face cache holding the pinned models (default
  ``hf_cache``). Nothing is ever downloaded.
- ``SECONDLOOK_HISTORY_LIMIT``: saved results kept (default 200).
- ``SECONDLOOK_FRONTEND_DIST``: the built frontend served at ``/`` (default ``frontend/dist``).
  When it holds no ``index.html`` the server runs API-only: ``/v1`` works and ``/`` answers
  404 ``frontend_not_built``.

Relative paths resolve against the repository root. No path is ever sent to a client. The host
and port come from the command line; only loopback hosts are accepted.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from secondlook.app.about import DEFAULT_HISTORY_LIMIT
from secondlook.app.store import MAX_RETENTION_LIMIT

PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE: Final = Path("artifacts") / "app" / "secondlook_app.duckdb"
DEFAULT_MODEL_CACHE: Final = Path("hf_cache")
DEFAULT_FRONTEND_DIST: Final = Path("frontend") / "dist"
DEFAULT_HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 8765
BIND_HOSTS: Final = frozenset({"127.0.0.1", "localhost"})
TRUSTED_HOSTS: Final = frozenset({"127.0.0.1", "localhost"})


class SettingsError(ValueError):
    pass


def check_bind_host(host: str) -> str:
    """Only loopback serving is allowed; there is no override in this version."""
    if host not in BIND_HOSTS:
        raise SettingsError(
            "SecondLook serves on loopback only (127.0.0.1 or localhost); "
            "it has no authentication and must not be exposed to a network"
        )
    return host


@dataclass(frozen=True, slots=True)
class AppSettings:
    project_root: Path
    database_path: Path
    model_cache: Path
    history_limit: int = DEFAULT_HISTORY_LIMIT
    # The built frontend served outside /v1; None serves the API only (tests, API-only use).
    frontend_dist: Path | None = None

    def __post_init__(self) -> None:
        if type(self.history_limit) is not int or not 1 <= self.history_limit <= (
            MAX_RETENTION_LIMIT
        ):
            raise SettingsError(f"history limit must be between 1 and {MAX_RETENTION_LIMIT}")

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None, *, project_root: Path = PROJECT_ROOT
    ) -> AppSettings:
        env = os.environ if environ is None else environ
        root = project_root.resolve()

        def path(name: str, default: Path) -> Path:
            value = Path(env.get(name) or default)
            return value if value.is_absolute() else root / value

        raw_limit = env.get("SECONDLOOK_HISTORY_LIMIT")
        try:
            limit = DEFAULT_HISTORY_LIMIT if not raw_limit else int(raw_limit)
        except ValueError as exc:
            raise SettingsError("SECONDLOOK_HISTORY_LIMIT must be an integer") from exc
        return cls(
            project_root=root,
            database_path=path("SECONDLOOK_APP_DB", DEFAULT_DATABASE),
            model_cache=path("SECONDLOOK_MODEL_CACHE", DEFAULT_MODEL_CACHE),
            history_limit=limit,
            frontend_dist=path("SECONDLOOK_FRONTEND_DIST", DEFAULT_FRONTEND_DIST),
        )
