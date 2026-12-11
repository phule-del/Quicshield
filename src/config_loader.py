"""
QUICShield AI — Shared configuration loader.

All modules import `get_config()` from here; paths/credentials never
come from hardcoded strings inside src/.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# The config file path can be overridden with an environment variable
_CONFIG_ENV_VAR = "QUICSHIELD_CONFIG"
_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


@lru_cache(maxsize=1)
def get_config(config_path: str | None = None) -> dict[str, Any]:
    """
    Load and return the master config dict.

    Resolution order:
    1. ``config_path`` argument
    2. ``QUICSHIELD_CONFIG`` environment variable
    3. ``<repo_root>/config/config.yaml``
    """
    path = (
        Path(config_path)
        if config_path
        else Path(os.environ.get(_CONFIG_ENV_VAR, _DEFAULT_CONFIG_PATH))
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            "Copy config/config.yaml.example to config/config.yaml and edit it."
        )

    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)

    logger.debug("Loaded config from %s", path)
    return cfg


def get_path(key: str, config_path: str | None = None) -> Path:
    """
    Return a Path for a key inside cfg['paths'], resolved relative to repo root.
    """
    cfg = get_config(config_path)
    raw = cfg["paths"][key]
    # If already absolute, use as-is; otherwise resolve from repo root.
    p = Path(raw)
    if not p.is_absolute():
        repo_root = Path(__file__).parent.parent
        p = repo_root / p
    return p


def resolve_tshark_binary(configured_path: str | None = None) -> str:
    """
    Resolve a valid, executable tshark binary path for the active runtime OS.

    Handles cross-platform differences:
    - Host Windows: resolves Windows executable (e.g. P:\\wireshark\\tshark.exe or PATH).
    - Linux / Docker container: resolves container executable (/usr/bin/tshark or PATH).
      Detects and ignores invalid Windows drive paths (e.g., P:\\...) when inside Linux.
    - Environment variable override: TSHARK_BINARY or QUICSHIELD_TSHARK_BINARY.

    Returns
    -------
    str
        Path or command string for the tshark binary.

    Raises
    ------
    FileNotFoundError
        If no viable tshark binary can be found for the active environment.
    """
    # 1. Environment variable override
    env_bin = (
        os.environ.get("TSHARK_BINARY")
        or os.environ.get("QUICSHIELD_TSHARK_BINARY")
        or ""
    ).strip()
    if env_bin:
        p_env = Path(env_bin)
        if p_env.is_file() or shutil.which(env_bin):
            return env_bin

    is_windows = platform.system() == "Windows"
    raw = (configured_path or "").strip()

    # 2. Check if the configured path is directly usable on this OS
    if raw:
        is_windows_path = (
            ":" in raw
            or "\\" in raw
            or raw.lower().endswith(".exe")
        )
        if is_windows or not is_windows_path:
            p = Path(raw)
            if p.is_file():
                return str(p)
            which_p = shutil.which(raw)
            if which_p:
                return which_p

    # 3. Running inside Linux / Docker container
    if not is_windows:
        candidates = ["tshark", "/usr/bin/tshark", "/usr/local/bin/tshark"]
        for cand in candidates:
            which_cand = shutil.which(cand)
            if which_cand:
                return which_cand
            cand_path = Path(cand)
            if cand_path.is_file() and os.access(cand_path, os.X_OK):
                return str(cand_path)
        raise FileNotFoundError(
            f"tshark binary not found inside container (configured: '{raw}').\n"
            "  Inside Docker, tshark is expected at /usr/bin/tshark or in PATH.\n"
            "  Ensure tshark is installed in the container image ('apt-get install -y tshark') "
            "and set paths.tshark_binary in config/config.yaml."
        )

    # 4. Running on Windows: look for known Windows installation locations
    windows_candidates = [
        raw if (raw and not raw.startswith("/")) else None,
        r"P:\wireshark\tshark.exe",
        r"C:\Program Files\Wireshark\tshark.exe",
        r"C:\Program Files (x86)\Wireshark\tshark.exe",
        shutil.which("tshark"),
    ]
    for cand in windows_candidates:
        if cand and Path(cand).is_file():
            return str(cand)

    raise FileNotFoundError(
        f"tshark binary not found on Windows (configured: '{raw}').\n"
        "  Install Wireshark (e.g. at P:\\wireshark\\tshark.exe) and set paths.tshark_binary in config/config.yaml."
    )


def setup_logging(config_path: str | None = None) -> None:
    """Configure root logger from config."""
    cfg = get_config(config_path)
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    log_file = log_cfg.get("log_file", "logs/quicshield.log")

    repo_root = Path(__file__).parent.parent
    log_path = repo_root / log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    handlers.append(fh)

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
    )
