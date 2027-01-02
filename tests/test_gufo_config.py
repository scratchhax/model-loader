"""Characterisation of the gufo command/compose round-trip (app/gufo_config.py).

No docker, no network: this module is pure stdlib, so the tests are too. The command used here is
the deployed gufo-engine one, verbatim, plus the compose shape its file actually has (a
single-quoted `command:` scalar that spans lines).
"""
from __future__ import annotations

import os

import pytest

from app import gufo_config as gc

REAL_CMD = ("serve --host 0.0.0.0 --port 8080 llm "
            "--model /models/Swift/Swift-00001-of-00002.gguf "
            "--served-model-name swift-qwen4-35b-a3b "
            "--cache-ram-bytes off --cache-disk /cache-disk "
            "--cache-disk-bytes 34359738368 --speculative mtp -j 2 -c 524288")

COMPOSE = """services:
  gufo:
    container_name: gufo-engine
    command: '""" + REAL_CMD + """

      '
    image: ghcr.io/gufo-org/toolboxes/gufo-runtime:latest
"""


class TestParseRender:
    def test_typed_fields_are_picked_out(self):
        cfg = gc.parse_command(REAL_CMD)
        assert cfg.prefix == "serve --host 0.0.0.0 --port 8080 llm"
        assert cfg.model == "/models/Swift/Swift-00001-of-00002.gguf"
        assert cfg.served_model_name == "swift-qwen4-35b-a3b"
        assert cfg.cache_ram_bytes == "off"
        assert cfg.cache_disk == "/cache-disk"
        assert cfg.cache_disk_bytes == "34359738368"
        assert cfg.speculative == "mtp"
        assert cfg.parallel == "2"
        assert cfg.context == "524288"
        assert cfg.extras == []

    def test_round_trip_is_semantically_stable(self):
        cfg = gc.parse_command(REAL_CMD)
        again = gc.parse_command(gc.render_command(cfg))
        assert again.as_dict() == cfg.as_dict()
        assert again.prefix == cfg.prefix
        assert again.extras == cfg.extras

    def test_aliases_parse_to_the_same_fields(self):
        cfg = gc.parse_command("serve llm -m /models/a.gguf --context 4096 --sessions 3")
        assert cfg.model == "/models/a.gguf"
        assert cfg.context == "4096"
        assert cfg.parallel == "3"

    def test_render_uses_canonical_spellings(self):
        cfg = gc.parse_command("serve llm -m /models/a.gguf --context 4096 --sessions 3")
        out = gc.render_command(cfg)
        assert "--model /models/a.gguf" in out
        assert "-c 4096" in out
        assert "-j 3" in out

    def test_extras_round_trip_in_order(self):
        cmd = ("serve llm --model /models/a.gguf --flash-attn on --no-mmap "
               "--log-level debug --seed -1")
        cfg = gc.parse_command(cmd)
        assert ["--flash-attn", "on"] in cfg.extras
        assert ["--no-mmap", None] in cfg.extras
        assert ["--log-level", "debug"] in cfg.extras
        assert ["--seed", "-1"] in cfg.extras          # a negative number is a value, not a flag
        again = gc.parse_command(gc.render_command(cfg))
        assert again.extras == cfg.extras

    def test_a_new_typed_field_is_appended(self):
        cfg = gc.parse_command("serve llm --model /models/a.gguf")
        cfg.context = "8192"
        out = gc.render_command(cfg)
        assert "-c 8192" in out
        assert gc.parse_command(out).context == "8192"

    def test_an_emptied_typed_field_is_dropped(self):
        cfg = gc.parse_command(REAL_CMD)
        cfg.cache_disk = ""
        assert gc.parse_command(gc.render_command(cfg)).cache_disk == ""


class TestComposeScalar:
    def test_extract_folds_the_multiline_scalar(self):
        assert gc.extract_command(COMPOSE) == REAL_CMD

    def test_replace_leaves_everything_else_intact(self):
        new = "serve --host 0.0.0.0 --port 8080 llm --model /models/b.gguf -c 2048"
        out = gc.replace_compose_command(COMPOSE, new)
        assert f"command: '{new}'" in out
        assert "image: ghcr.io/gufo-org/toolboxes/gufo-runtime:latest" in out
        assert "container_name: gufo-engine" in out
        assert "-c 524288" not in out                 # the old continuation is gone
        assert gc.extract_command(out) == new

    def test_replace_is_idempotent_on_an_already_single_line_file(self):
        text = "services:\n  gufo:\n    command: 'serve llm --model /models/a.gguf'\n    image: x\n"
        out = gc.replace_compose_command(text, "serve llm --model /models/b.gguf")
        assert "command: 'serve llm --model /models/b.gguf'" in out
        assert out.count("\n") == text.count("\n")     # same line count, only the value changed

    def test_single_quotes_inside_the_command_are_escaped(self):
        out = gc.replace_compose_command(COMPOSE, "serve llm --model /models/a'b.gguf")
        assert "a''b" in out
        assert gc.extract_command(out) == "serve llm --model /models/a'b.gguf"

    def test_double_quoted_scalar(self):
        text = 'services:\n  gufo:\n    command: "serve llm --model /models/a.gguf"\n'
        assert gc.extract_command(text) == "serve llm --model /models/a.gguf"

    def test_missing_command_key_raises(self):
        with pytest.raises(gc.GufoConfigError):
            gc.extract_command("services:\n  gufo:\n    image: x\n")

    def test_flow_list_command_raises(self):
        with pytest.raises(gc.GufoConfigError):
            gc.extract_command("services:\n  gufo:\n    command: [serve, llm]\n")


class TestWriteInPlace:
    def test_write_keeps_the_same_inode(self, tmp_path):
        p = tmp_path / "compose.yaml"
        p.write_text("original\n")
        before = os.stat(p).st_ino
        gc.write_text_inplace(p, "new content\n")
        assert os.stat(p).st_ino == before            # truncate+write, never rename
        assert p.read_text() == "new content\n"

    def test_read_missing_raises(self, tmp_path):
        with pytest.raises(gc.GufoConfigError):
            gc.read_text(tmp_path / "nope.yaml")

def test_load_engines_yaml(tmp_path):
    from pathlib import Path
    p = tmp_path / "engines.yaml"
    p.write_text(
        "engines:\n"
        "  gufo-engine:\n"
        "    compose: /gufo-compose/engine.yaml\n"
        "  gufo-mistral:\n"
        "    compose: /gufo-compose/mistral.yaml\n"
    )
    engines = gc.load_engines_yaml(p)
    assert engines["gufo-engine"] == Path("/gufo-compose/engine.yaml")
    assert engines["gufo-mistral"] == Path("/gufo-compose/mistral.yaml")
    assert gc.load_engines_yaml(tmp_path / "missing.yaml") == {}
