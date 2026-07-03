"""Feature flags for vibe-thinker (Phase 7).

Standardizes on three feature-flag environment variables:

  - ``FEATURE_RUVLLM``     : enable the RuvLLM in-process binding
  - ``FEATURE_FEDERATION`` : enable the federation server / job queue
  - ``FEATURE_WEBUI``      : enable the web UI / REST API

Each flag accepts ``"true"``/``"false"`` (case-insensitive), ``"1"``/``"0"``,
or ``"yes"``/``"no"``. Unset defaults to ``False`` (feature off).

Backward compatibility:
  - ``VIBE_RUVLLM=enabled`` is treated as an alias for ``FEATURE_RUVLLM=true``.
    The old name still works but ``FEATURE_RUVLLM`` takes precedence.
  - ``RFSN_FEDERATION_URL`` being set implies ``FEATURE_FEDERATION=true``
    unless explicitly overridden.

Usage:
    from feature_flags import (
        is_ruvllm_enabled,
        is_federation_enabled,
        is_webui_enabled,
    )

    if is_ruvllm_enabled():
        # use RuvLLM binding
    if is_federation_enabled():
        # start federation server
    if is_webui_enabled():
        # serve the web UI
"""

from __future__ import annotations

import os


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable.

    Accepts: true/false, 1/0, yes/no, on/off (case-insensitive).
    Returns the default if the variable is not set.
    """
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("true", "1", "yes", "on", "enabled")


def is_ruvllm_enabled() -> bool:
    """Check if the RuvLLM feature flag is enabled.

    Precedence:
      1. ``FEATURE_RUVLLM`` (new standard name)
      2. ``VIBE_RUVLLM=enabled`` (legacy alias)
    """
    if "FEATURE_RUVLLM" in os.environ:
        return _env_bool("FEATURE_RUVLLM")
    # Legacy alias: VIBE_RUVLLM=enabled
    return os.environ.get("VIBE_RUVLLM", "disabled").lower() in (
        "enabled", "true", "1", "yes", "on",
    )


def is_federation_enabled() -> bool:
    """Check if the federation feature flag is enabled.

    Precedence:
      1. ``FEATURE_FEDERATION`` (new standard name)
      2. ``FEDERATION_URL`` being set (implicit enable)
    """
    if "FEATURE_FEDERATION" in os.environ:
        return _env_bool("FEATURE_FEDERATION")
    # Implicit: if FEDERATION_URL is set, federation is enabled
    return bool(os.environ.get("FEDERATION_URL", "").strip())


def is_webui_enabled() -> bool:
    """Check if the web UI feature flag is enabled.

    Precedence:
      1. ``FEATURE_WEBUI`` (new standard name)
      2. Default: True (the web UI is the primary interface)
    """
    return _env_bool("FEATURE_WEBUI", default=True)
