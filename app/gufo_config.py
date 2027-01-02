"""gufo engine configuration: the compose `command:` line is the engine's only config.

This module is pure logic (stdlib only, no docker / fastapi / pydantic) so it is testable
anywhere and the compose round-trip can be characterised exactly:

  * ``parse_command`` / ``render_command`` split the ``gufo serve llm ...`` command line into
    a preserved prefix (``serve --host ... llm``), a set of TYPED fields the form edits, and an
    ordered list of EXTRA ``(flag, value)`` pairs for every flag without a typed row. Round-trip
    is order-stable for the extras and only reorders the typed flags into canonical order.
  * ``extract_command`` / ``replace_compose_command`` read and rewrite the single ``command:``
    scalar of a compose file WITHOUT a YAML library and without reformatting the rest of the
    file. The scalar may span lines (YAML folds them); the rewrite collapses it to one quoted
    line and leaves every other byte untouched.
  * ``read_text`` / ``write_text_inplace`` do the file IO. The write is a truncate+write on the
    SAME inode (never temp+rename): the compose file is a single-file bind mount inside the
    model-loader container, and an atomic replace would desync that mount.

Assumptions, all true of the deployed gufo compose: exactly one ``command:`` key; its value is a
single- or double-quoted YAML scalar (not a flow list); model paths contain no whitespace.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "GufoConfig", "GufoConfigError", "TYPED", "TYPED_ORDER",
    "parse_command", "render_command",
    "extract_command", "replace_compose_command",
    "read_text", "write_text_inplace", "load_engines_yaml",
]


class GufoConfigError(RuntimeError):
    """The compose file or command line is not the shape this module edits."""


# Typed fields: canonical render spelling + every alias gufo's --help accepts for it.
# Aliases are matched on parse; render always emits the canonical spelling.
TYPED: dict[str, dict] = {
    "model":            {"flags": {"--model", "-m"},               "render": "--model"},
    "served_model_name": {"flags": {"--served-model-name"},         "render": "--served-model-name"},
    "context":          {"flags": {"-c", "--context"},              "render": "-c"},
    "parallel":         {"flags": {"-j", "--sessions"},             "render": "-j"},
    "cache_ram_bytes":  {"flags": {"--cache-ram-bytes"},            "render": "--cache-ram-bytes"},
    "cache_disk":       {"flags": {"--cache-disk"},                 "render": "--cache-disk"},
    "cache_disk_bytes": {"flags": {"--cache-disk-bytes"},           "render": "--cache-disk-bytes"},
    "speculative":      {"flags": {"--speculative"},                "render": "--speculative"},
}
TYPED_ORDER = ["model", "served_model_name", "context", "parallel",
               "cache_ram_bytes", "cache_disk", "cache_disk_bytes", "speculative"]

_FLAG_TO_FIELD: dict[str, str] = {}
for _f, _spec in TYPED.items():
    for _flag in _spec["flags"]:
        _FLAG_TO_FIELD[_flag] = _f


@dataclass
class GufoConfig:
    """The editable shape of a gufo command line.

    ``prefix`` holds everything before the first typed flag (``serve --host 0.0.0.0 --port 8080
    llm``) verbatim, so host/port/subcommand survive untouched. ``extras`` holds every other flag
    as an ordered ``[flag, value_or_None]`` pair and round-trips as-is.
    """
    prefix: str = "serve --host 0.0.0.0 --port 8080 llm"
    model: str = ""
    served_model_name: str = ""
    context: str = ""
    parallel: str = ""
    cache_ram_bytes: str = ""
    cache_disk: str = ""
    cache_disk_bytes: str = ""
    speculative: str = ""
    extras: list = field(default_factory=list)

    def as_dict(self) -> dict[str, str]:
        return {f: getattr(self, f) for f in TYPED_ORDER}


def _is_flag(tok: str) -> bool:
    """A token that starts a new flag, as opposed to a value. Negative numbers (-1, -0.5) are
    values, not flags, so a digit right after the dash means value."""
    return tok.startswith("-") and len(tok) > 1 and not tok[1].isdigit()


def parse_command(cmd: str) -> GufoConfig:
    tokens = shlex.split(cmd or "")
    cfg = GufoConfig()
    i = 0
    prefix: list[str] = []
    while i < len(tokens) and tokens[i] not in _FLAG_TO_FIELD:
        prefix.append(tokens[i])
        i += 1
    cfg.prefix = " ".join(prefix)
    while i < len(tokens):
        tok = tokens[i]
        fld = _FLAG_TO_FIELD.get(tok)
        if fld is not None:
            if i + 1 < len(tokens) and not _is_flag(tokens[i + 1]):
                setattr(cfg, fld, tokens[i + 1])
                i += 2
            else:
                setattr(cfg, fld, "")
                i += 1
        else:
            if _is_flag(tok):
                if i + 1 < len(tokens) and not _is_flag(tokens[i + 1]):
                    cfg.extras.append([tok, tokens[i + 1]])
                    i += 2
                else:
                    cfg.extras.append([tok, None])
                    i += 1
            else:
                # A stray non-flag token after the prefix (should not happen); keep it so the
                # round-trip does not silently drop it.
                cfg.extras.append([tok, None])
                i += 1
    return cfg


def render_command(cfg: GufoConfig) -> str:
    parts = shlex.split(cfg.prefix) if cfg.prefix else []
    for f in TYPED_ORDER:
        v = getattr(cfg, f)
        if v not in ("", None):
            parts.append(TYPED[f]["render"])
            parts.append(str(v))
    for pair in cfg.extras:
        flag = pair[0]
        val = pair[1] if len(pair) > 1 else None
        parts.append(flag)
        if val not in ("", None):
            parts.append(str(val))
    return shlex.join(parts)


# ---------------------------------------------------------------- compose `command:` scalar

_CMD_KEY_RE = re.compile(r"(?m)^([ \t]*)command:[ \t]*")


def _scan_quoted(text: str, start: int) -> int:
    """Index just past the closing quote of a quoted scalar beginning at ``start``."""
    q = text[start]
    j = start + 1
    n = len(text)
    while j < n:
        c = text[j]
        if q == "'":
            if c == "'":
                if j + 1 < n and text[j + 1] == "'":
                    j += 2                      # '' is an escaped quote, stay inside
                    continue
                return j + 1
            j += 1
        else:                                   # double-quoted: backslash escapes
            if c == "\\":
                j += 2
                continue
            if c == '"':
                return j + 1
            j += 1
    raise GufoConfigError("unterminated command: scalar in compose file")


def _find_command_span(text: str) -> tuple[int, int]:
    m = _CMD_KEY_RE.search(text)
    if not m:
        raise GufoConfigError("no 'command:' key found in compose file")
    val_start = m.end()
    if val_start >= len(text):
        raise GufoConfigError("'command:' key has no value")
    ch = text[val_start]
    if ch in ("'", '"'):
        return val_start, _scan_quoted(text, val_start)
    if ch == "[":
        raise GufoConfigError("command: is a YAML list; this editor handles a quoted string only")
    nl = text.find("\n", val_start)             # plain (unquoted) scalar: to end of line
    return val_start, (nl if nl != -1 else len(text))


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        body = raw[1:-1]
        out: list[str] = []
        i = 0
        while i < len(body):
            c = body[i]
            if c == "\\" and i + 1 < len(body):
                nxt = body[i + 1]
                out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                i += 2
                continue
            out.append(c)
            i += 1
        return "".join(out)
    return raw.strip()


def extract_command(text: str) -> str:
    """The current ``command:`` value, whitespace-folded to one line (YAML folds newlines)."""
    vs, ve = _find_command_span(text)
    return " ".join(_unquote(text[vs:ve]).split())


def replace_compose_command(text: str, new_command: str) -> str:
    """Return ``text`` with its ``command:`` scalar replaced by ``new_command`` (single-quoted,
    one line). Every other byte is preserved, including multi-line continuations of the old
    scalar, which collapse away."""
    vs, ve = _find_command_span(text)
    quoted = "'" + new_command.replace("'", "''") + "'"
    return text[:vs] + quoted + text[ve:]


# ---------------------------------------------------------------- file IO

def read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise GufoConfigError(f"cannot read {path}: {e}") from e


def write_text_inplace(path: Path, text: str) -> None:
    """Truncate+write on the same inode. Never temp+rename: the path is a single-file bind mount
    inside the container, and replacing the inode would desync it."""
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
    except OSError as e:
        raise GufoConfigError(f"cannot write {path}: {e}") from e

def load_engines_yaml(path: Path) -> dict[str, Path]:
    """container name -> compose path (container side) from the engines YAML file.

    Shape::

        engines:
          gufo-engine:
            compose: /gufo-compose/engine.yaml

    Missing file or malformed shape yields an empty mapping; the router then shows an
    error instead of guessing a container.
    """
    import yaml
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except OSError:
        return {}
    engines = data.get("engines") or {}
    out: dict[str, Path] = {}
    for name, cfg in engines.items():
        if isinstance(cfg, dict) and cfg.get("compose"):
            out[str(name)] = Path(str(cfg["compose"]))
    return out
