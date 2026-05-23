import os
import re
import json
from urllib.parse import unquote
import pandas as pd
from datetime import date, timedelta, datetime
from typing import Annotated

SavePathType = Annotated[str, "File path to save data. If None, data is not saved."]

# Tickers can contain letters, digits, dot, dash, underscore, caret
# (^GSPC and other index symbols), and equals sign. '=' is required by
# Yahoo Finance for futures (BZ=F, GC=F, CL=F) and FX pairs (EURUSD=X);
# it has no special meaning in any modern filesystem and cannot enable
# directory traversal. Anything else is rejected so the value never
# escapes a containing directory when interpolated into a path.
_TICKER_PATH_RE = re.compile(r"^[A-Za-z0-9._\-\^=]+$")


def safe_ticker_component(value: str, *, max_len: int = 32) -> str:
    """Validate ``value`` is safe to interpolate into a filesystem path.

    Tickers come from user CLI input or from LLM tool calls, both of which
    can be influenced by attacker-controlled content (e.g. prompt injection
    embedded in fetched news). Without validation, a value like
    ``"../../../etc/foo"`` flows into ``os.path.join`` / ``Path /`` and
    escapes the configured cache, checkpoint, or results directory.

    Percent-encoded values like ``"%5EGSPC"`` (URL-encoded ``^GSPC``) are
    auto-decoded before validation — common when a ticker is copy-pasted
    from a Yahoo URL. Critically, the regex check runs AFTER decoding so an
    attacker can't smuggle dangerous chars (``%2E%2E%2F`` for ``../``)
    through the validator.

    Returns the canonical (decoded) ticker when valid; raises ``ValueError``
    otherwise.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"ticker must be a non-empty string, got {value!r}")
    # URL-decode but DO NOT strip — leading/trailing whitespace ('AAPL\n',
    # '\tAAPL') is a user/LLM input bug worth rejecting loudly. The regex
    # below catches it after decoding.
    decoded = unquote(value)
    if not decoded:
        raise ValueError(f"ticker decodes to empty: {value!r}")
    if len(decoded) > max_len:
        raise ValueError(f"ticker exceeds {max_len} chars: {decoded!r}")
    if not _TICKER_PATH_RE.fullmatch(decoded):
        raise ValueError(
            f"ticker contains characters not allowed in a filesystem path: {decoded!r}"
        )
    # The regex above allows '.', so values like '.', '..', '...' would pass,
    # and as a path component they traverse the parent directory. Reject any
    # value that's only dots.
    if set(decoded) == {"."}:
        raise ValueError(f"ticker cannot consist solely of dots: {decoded!r}")
    return decoded


def save_output(data: pd.DataFrame, tag: str, save_path: SavePathType = None) -> None:
    if save_path:
        data.to_csv(save_path, encoding="utf-8")
        print(f"{tag} saved to {save_path}")


def get_current_date():
    return date.today().strftime("%Y-%m-%d")


def decorate_all_methods(decorator):
    def class_decorator(cls):
        for attr_name, attr_value in cls.__dict__.items():
            if callable(attr_value):
                setattr(cls, attr_name, decorator(attr_value))
        return cls

    return class_decorator


def get_next_weekday(date):

    if not isinstance(date, datetime):
        date = datetime.strptime(date, "%Y-%m-%d")

    if date.weekday() >= 5:
        days_to_add = 7 - date.weekday()
        next_weekday = date + timedelta(days=days_to_add)
        return next_weekday
    else:
        return date
