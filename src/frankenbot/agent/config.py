"""Agent / LLM settings: config file + environment + command line.

Precedence (highest first):
    command-line flag  >  environment variable  >  config file  >  default

The config file is INI (stdlib configparser). Default location:
    config/agent_config.ini      (git-ignored; copy from agent_config.example.ini)
"""

from __future__ import annotations

import configparser
import os
import stat
from pathlib import Path

PROJECT_ROOT = Path.cwd()
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "agent_config.ini"

DEFAULTS = {
    "brain": "agent",
    "orchestrator": "rule",
    "instruction": None,
    "llm_url": "http://localhost:11434/v1",
    "llm_model": "qwen2.5:7b-instruct",
    "llm_api_key": None,
    "llm_timeout": 30.0,
    # Overlap decisions with motion (LLM orchestrator only).
    "prefetch": True,
    # Camera frames for the orchestrator (LLM orchestrator only).
    "vision": False,
    "vision_cameras_next": "overview,chassis_fp",
    "vision_cameras_recovery": "overview,chassis_fp,gripper_cam",
    "vision_cameras_speculative": "overview",
    "vision_width": 448,
    "vision_height": 280,
    # Task planner brain (--brain planner)
    # Camera image for the planner's VLM (plan + escalation calls). Separate from "vision" above, which
    # belongs to --brain agent, so turning one on does not change the other.
    "planner_vision": False,
    "perception_mode": "oracle",   # oracle | ideal-local (agent/local_perception.py)
    "planner_camera": "vlm_front",
    "planner_image_width": 960,
    "planner_image_height": 540,
    "decision_log_dir": "logs",
    "perception_noise": 0.0,       # std-dev (m) of seeded noise on observed positions
}

BOOL_SETTINGS = ("prefetch", "vision", "planner_vision")
LIST_SETTINGS = ("vision_cameras_next", "vision_cameras_recovery",
                 "vision_cameras_speculative")
INT_SETTINGS = ("vision_width", "vision_height", "planner_image_width", "planner_image_height")
FLOAT_SETTINGS = ("perception_noise",)

# setting -> (section, option) in the INI file
FILE_KEYS = {
    "brain": ("agent", "brain"),
    "orchestrator": ("agent", "orchestrator"),
    "instruction": ("agent", "instruction"),
    "llm_url": ("llm", "base_url"),
    "llm_model": ("llm", "model"),
    "llm_api_key": ("llm", "api_key"),
    "llm_timeout": ("llm", "timeout_s"),
    "prefetch": ("agent", "prefetch"),
    "vision": ("vision", "enabled"),
    "vision_cameras_next": ("vision", "cameras_next"),
    "vision_cameras_recovery": ("vision", "cameras_recovery"),
    "vision_cameras_speculative": ("vision", "cameras_speculative"),
    "vision_width": ("vision", "width"),
    "vision_height": ("vision", "height"),
    "decision_log_dir": ("planner", "decision_log_dir"),
    "planner_vision": ("planner", "vision"),
    "perception_mode": ("planner", "perception_mode"),
    "planner_camera": ("planner", "camera"),
    "planner_image_width": ("planner", "image_width"),
    "planner_image_height": ("planner", "image_height"),
    "perception_noise": ("planner", "perception_noise"),
}

# setting -> environment variables, first non-empty wins
ENV_KEYS = {
    "llm_url": ("AGENT_LLM_URL",),
    "llm_model": ("AGENT_LLM_MODEL",),
    "llm_api_key": ("AGENT_LLM_API_KEY", "OPENAI_API_KEY"),
    "llm_timeout": ("AGENT_LLM_TIMEOUT",),
    "planner_vision": ("AGENT_PLANNER_VISION",),
    "perception_mode": ("AGENT_PERCEPTION_MODE",),
}


class ConfigError(ValueError):
    pass


def _clean(value):
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _to_bool(value, name, source):
    if isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be true or false, got {value!r} (from {source})")


def load_config_file(path=None, required=False) -> dict:
    """
    Read the INI file into {setting: value}. Empty values are dropped.
    A missing file returns {} unless required=True.
    """
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        if required:
            raise ConfigError(f"config file not found: {path}")
        return {}

    parser = configparser.ConfigParser(interpolation=None)  # keys may contain '%'
    try:
        parser.read(path, encoding="utf-8")
    except configparser.Error as e:
        raise ConfigError(f"cannot parse {path}: {e}") from None

    values = {}
    for setting, (section, option) in FILE_KEYS.items():
        v = _clean(parser.get(section, option, fallback=None))
        if v is not None:
            values[setting] = v

    if "llm_api_key" in values and os.name == "posix":
        mode = path.stat().st_mode
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            print(f"[config] warning: {path} holds an API key and is readable by "
                  f"other users; run: chmod 600 \"{path}\"")
    values["_path"] = str(path)
    return values


def resolve(cli=None, file_values=None) -> dict:
    """
    Merge settings. Returns {setting: value, "_sources": {setting: source}}.
    """
    cli = cli or {}
    file_values = file_values or {}
    out, sources = {}, {}
    for setting, default in DEFAULTS.items():
        value, source = _clean(cli.get(setting)), "command line"
        if value is None:
            for env in ENV_KEYS.get(setting, ()):
                value = _clean(os.environ.get(env))
                if value is not None:
                    source = f"${env}"
                    break
        if value is None:
            value = file_values.get(setting)
            source = "config file"
        if value is None:
            value, source = default, "default"
        out[setting] = value
        sources[setting] = source

    try:
        out["llm_timeout"] = float(out["llm_timeout"])
    except (TypeError, ValueError):
        raise ConfigError(f"llm timeout must be a number, got {out['llm_timeout']!r} "
                          f"(from {sources['llm_timeout']})") from None
    if out["llm_timeout"] <= 0:
        raise ConfigError("llm timeout must be > 0")

    for name in BOOL_SETTINGS:
        out[name] = _to_bool(out[name], name, sources[name])
    for name in LIST_SETTINGS:
        out[name] = [c.strip() for c in str(out[name]).split(",") if c.strip()]
    for name in INT_SETTINGS:
        try:
            out[name] = int(out[name])
        except (TypeError, ValueError):
            raise ConfigError(f"{name} must be an integer, got {out[name]!r} "
                              f"(from {sources[name]})") from None

    for name in FLOAT_SETTINGS:
        try:
            out[name] = float(out[name])
        except (TypeError, ValueError):
            raise ConfigError(f"{name} must be a number, got {out[name]!r} "
                              f"(from {sources[name]})") from None
        if out[name] < 0:
            raise ConfigError(f"{name} must be >= 0")
    out["_sources"] = sources
    return out
