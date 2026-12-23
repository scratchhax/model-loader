"""The speculative-decoding chips must agree with the values autoconfig writes.

A GGUF with `<arch>.nextn_predict_layers` >= 1 carries its own MTP layer, and llama.cpp drafts
against the target file with no separate head. The value generator already honoured that (it
wrote spec-type = draft-mtp), while the panel looked only for a head beside the weights and
rendered Balanced / Coding / Creative writing disabled under "No draft head shipped".
Seen 2026-12-23 on Hemmingway-1.5-Unlocked-Core-MTP-Q6_K (qwen35, 64 + 1 MTP block).
"""
from __future__ import annotations

import re

from app import autoconfig as ac
from app.web import templates

GiB = 1024 ** 3

DRAFT_PROFILES = ("balanced", "coding", "writing")


def mtp_summary(**over):
    model = dict(block_count=65, attention_head_count=32, embedding_length=5120,
                 attention_head_count_kv=8, context_length=262144)
    model.update(over)
    return {"arch": "qwen35", "model": model, "chat_template": ""}


def backend():
    return [dict(name="llama", vendor="rocm", vram_gb=64.0, gpu_count=2,
                 card_vram_gb=[32.0, 32.0], host_ram_gb=128.0, baseline={})]


def analyze(summary, spec_profile=""):
    return ac.analyze(summary=summary, file_size=22 * GiB, backends=backend(),
                      section_name="Hemmingway-MTP", spec_profile=spec_profile)


def render(rec):
    return templates.env.get_template("_autoconfig_panel.html").render(
        rec=rec, section_name="Hemmingway-MTP", model_display="h.gguf", file_size=22 * GiB,
        arch="qwen35", params=None, ctx_columns=[], plan_row_map={}, vram_breakdown=None,
        format_ctx=ac.format_ctx, vision_cost=None, vision_q="", tel=None, cfgh=None)


def chip(html, key):
    """The <button> for one spec profile, found by its hx-get (enabled) or its label."""
    label = ac.SPEC_PROFILE_BY_KEY[key].label
    # Only the speculative block: the offload presets above it have a "Balanced" chip too.
    spec = html[html.index("Speculative decoding"):]
    for m in re.finditer(r"<button\b[^>]*>.*?</button>", spec, re.S):
        if f"&spec={key}&" in m.group(0) or label in m.group(0):
            return m.group(0)
    raise AssertionError(f"no chip for {key}")


def test_internal_mtp_is_reported_and_drives_the_values():
    rec = analyze(mtp_summary(nextn_predict_layers=1))
    assert rec.spec_internal_mtp is True
    assert rec.spec_head_rel == ""
    assert rec.active_spec_profile == "balanced"
    assert rec.values["spec-type"] == "draft-mtp"
    assert rec.values["spec-draft-n-max"] == "4" and rec.values["spec-draft-p-min"] == "0.25"


def test_internal_mtp_enables_the_draft_chips():
    html = render(analyze(mtp_summary(nextn_predict_layers=1)))
    for key in DRAFT_PROFILES:
        b = chip(html, key)
        assert "hx-get=" in b and "disabled" not in b, key
    assert "built-in MTP layer" in html
    assert "No draft head shipped" not in html


def test_creative_writing_profile_is_selectable_with_internal_mtp():
    rec = analyze(mtp_summary(nextn_predict_layers=1), spec_profile="writing")
    assert rec.active_spec_profile == "writing"
    assert rec.values["spec-type"] == "draft-mtp"


def test_without_mtp_or_head_the_draft_chips_stay_blocked():
    rec = analyze(mtp_summary(block_count=64))
    assert rec.spec_internal_mtp is False and rec.spec_head_rel == ""
    assert rec.active_spec_profile == "off"
    html = render(rec)
    for key in DRAFT_PROFILES:
        b = chip(html, key)
        assert "disabled" in b and "hx-get=" not in b, key
    assert "no built-in MTP layer" in html
    assert "hx-get=" in chip(html, "ngram")


def test_zero_nextn_layers_is_not_mtp():
    assert analyze(mtp_summary(nextn_predict_layers=0)).spec_internal_mtp is False
