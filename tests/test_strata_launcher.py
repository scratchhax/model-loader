"""Strata's launcher families (Qwen4-35B-A3B, Inkling 2 Mini, ...): tag splitting, the per-model
settings file the wrapper sources, and which builds are already downloaded."""
from app import strata_models as sm
from app.routers import strata as strata_router


def test_launcher_pair_splits_on_family_name():
    assert sm.launcher_pair("qwen4-35b-a3b-ud-q4_k_xl") == ("qwen4-35b-a3b", "UD-Q4_K_XL")
    assert sm.launcher_pair("inkling-2-mini-sq-20") == ("inkling-2-mini", "SQ-20")
    assert sm.launcher_pair("ling-3.2-air-q4") == ("ling-3.2-air", "Q4")


def test_launcher_pair_leaves_flash_next_tags_alone():
    for tag in ("iq3_s", "swift-iq3_s", "unsloth-ud-q4_k_xl", "gyro-gyro-s", "qwen4-35b-a3b", ""):
        assert sm.launcher_pair(tag) is None


def test_ensure_model_env_writes_defaults_once(tmp_path):
    path, written = sm.ensure_model_env(tmp_path, "qwen4-35b-a3b", "UD-Q4_K_XL")
    assert written and path.endswith("model-env/qwen4-35b-a3b-ud-q4_k_xl.env")
    body = (tmp_path / "model-env" / "qwen4-35b-a3b-ud-q4_k_xl.env").read_text()
    assert "CONTEXT=256k" in body and "PARALLEL=1" in body and "STRATA_SET=\n" in body
    # The user's edits survive: an existing file is never rewritten.
    (tmp_path / "model-env" / "qwen4-35b-a3b-ud-q4_k_xl.env").write_text("CONTEXT=512k\n")
    path2, written2 = sm.ensure_model_env(tmp_path, "qwen4-35b-a3b", "UD-Q4_K_XL")
    assert path2 == path and not written2
    assert (tmp_path / "model-env" / "qwen4-35b-a3b-ud-q4_k_xl.env").read_text() == "CONTEXT=512k\n"


def test_ensure_model_env_inkling_gets_its_own_preset(tmp_path):
    sm.ensure_model_env(tmp_path, "inkling-2-mini", "SQ-20")
    body = (tmp_path / "model-env" / "inkling-2-mini-sq-20.env").read_text()
    assert "PRESET=inkling" in body and "CONTEXT=128k" in body


def test_ensure_model_env_ignores_flash_next_families(tmp_path):
    assert sm.ensure_model_env(tmp_path, "unsloth", "UD-Q4_K_XL") == (None, False)
    assert sm.ensure_model_env(tmp_path, "qwen", "IQ3_S") == (None, False)
    assert not (tmp_path / "model-env").exists()


def test_ensure_model_env_rejects_odd_names(tmp_path):
    assert sm.ensure_model_env(tmp_path, "qwen4-35b-a3b", "../x") == (None, False)


def test_launcher_downloaded_needs_the_finished_file(tmp_path):
    cat = {"qwen4-35b-a3b": {"files": {
        "UD-Q4_K_XL": ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"],
        "UD-IQ4_XS": ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"],
        "Compact": ["Qwen4-35B-A3B-Compact.strata"]}}}
    folder = tmp_path / "Strata-data" / "models" / "qwen4-35b-a3b"
    folder.mkdir(parents=True)
    (folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").write_bytes(b"x")
    (folder / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf.part").write_bytes(b"x")
    assert sm.launcher_downloaded(cat, tmp_path) == {"qwen4-35b-a3b": {"UD-Q4_K_XL"}}


def test_selection_for_tag_knows_launcher_installs(monkeypatch):
    monkeypatch.setattr(sm, "catalog", lambda *a, **k: [])
    monkeypatch.setattr(sm, "installed", lambda *a, **k: {"inkling-2-mini-sq-20": {}})
    monkeypatch.setattr(sm, "provenance", lambda: {})
    assert strata_router.selection_for_tag("inkling-2-mini-sq-20") == ("inkling-2-mini", "SQ-20", "")


def test_apply_selection_writes_model_env(tmp_path, monkeypatch):
    env = tmp_path / "strata.env"
    env.write_text("GPUS=0,1\nFAMILY=unsloth\nMODEL=UD-Q4_K_XL\nGGUF_DIR=/gguf-root/x\n")
    monkeypatch.setattr(strata_router, "STRATA_ENV_FILE", str(env))
    ok, msg = strata_router.apply_selection("qwen4-35b-a3b", "UD-Q4_K_XL", "")
    assert ok, msg
    text = env.read_text()
    assert "FAMILY=qwen4-35b-a3b" in text and "MODEL=UD-Q4_K_XL" in text and "GGUF_DIR=\n" in text
    assert (tmp_path / "model-env" / "qwen4-35b-a3b-ud-q4_k_xl.env").exists()
    assert "model-env/qwen4-35b-a3b-ud-q4_k_xl.env" in msg


# ---------------------------------------------------------------- Muse-Glimmer 1.5 30B

def test_nemochonk_is_no_longer_offered(tmp_path):
    # Mistral 5 Nano was removed on the user's word (2026-12-23).
    assert "nemochonk" not in sm.LAUNCHER_FAMILIES
    assert sm.launcher_pair("nemochonk-ultra") is None
    assert sm.ensure_model_env(tmp_path, "nemochonk", "Ultra") == (None, False)


def test_launcher_pair_glimmer():
    assert sm.launcher_pair("glimmer-ud-q4_k_xl") == ("glimmer", "UD-Q4_K_XL")
    assert sm.launcher_pair("glimmer-gsq-rco-iq3_s") == ("glimmer", "GSQ-RCO-IQ3_S")


def test_ensure_model_env_glimmer_defaults(tmp_path):
    path, written = sm.ensure_model_env(tmp_path, "glimmer", "UD-Q4_K_XL")
    assert written and path.endswith("model-env/glimmer-ud-q4_k_xl.env")
    body = (tmp_path / "model-env" / "glimmer-ud-q4_k_xl.env").read_text()
    assert "Muse-Glimmer 1.5 30B UD-Q4_K_XL" in body
    assert "CONTEXT=128k" in body and "PARALLEL=1" in body and "STRATA_SET=\n" in body


def _glimmer_cat():
    return {"glimmer": {"files": {
        "UD-Q4_K_XL": ["Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"],
        "UD-Q5_K_XL": ["Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"],
        "Q8_0": ["Muse-Glimmer-1.5-30B-Q8_0.gguf"]}}}


def _models(tmp_path):
    m = tmp_path / "Strata-data" / "models"
    m.mkdir(parents=True)
    return m


def test_launcher_variants_official_name(tmp_path):
    d = _models(tmp_path) / "glimmer-mine"
    d.mkdir()
    (d / "Muse-Glimmer-1.5-30B-Q8_0.gguf").write_bytes(b"x")
    (d / "SOURCE").write_text("someone/Glimmer-Q8\nmore\n")
    assert sm.launcher_variants(_glimmer_cat(), tmp_path) == {"glimmer": [{
        "name": "mine", "builds": ["Q8_0"], "source": "someone/Glimmer-Q8",
        "dir": "/data/Strata-data/models/glimmer-mine"}]}


def test_launcher_variants_own_name_gguf(tmp_path):
    # An abliterated file keeps its own name; its build is read off the end of it, and the
    # drafter / vision companions beside it are not models.
    d = _models(tmp_path) / "glimmer-chips"
    d.mkdir()
    (d / "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf").write_bytes(b"x")
    (d / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf").write_bytes(b"x")
    (d / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf").write_bytes(b"x")
    got = sm.launcher_variants(_glimmer_cat(), tmp_path)
    assert got["glimmer"][0]["name"] == "chips" and got["glimmer"][0]["builds"] == ["UD-Q4_K_XL"]
    assert got["glimmer"][0]["source"] == ""


def test_launcher_variants_skips_unfinished_and_ambiguous(tmp_path):
    m = _models(tmp_path)
    part = m / "glimmer-part"
    part.mkdir()
    (part / "X-UD-Q4_K_XL.gguf").write_bytes(b"x")
    (part / "X-UD-Q4_K_XL.gguf.part").write_bytes(b"x")
    two = m / "glimmer-two"
    two.mkdir()
    (two / "A-UD-Q4_K_XL.gguf").write_bytes(b"x")
    (two / "B-Q8_0.gguf").write_bytes(b"x")
    odd = m / "glimmer-odd"
    odd.mkdir()
    (odd / "something-else.gguf").write_bytes(b"x")
    (m / "glimmer").mkdir()                      # the family's own folder is not a variant
    (m / "glimmer" / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf").write_bytes(b"x")
    assert sm.launcher_variants(_glimmer_cat(), tmp_path) == {}
    assert sm.launcher_downloaded(_glimmer_cat(), tmp_path) == {"glimmer": {"UD-Q4_K_XL"}}


def test_launcher_variants_without_models_folder(tmp_path):
    assert sm.launcher_variants(_glimmer_cat(), tmp_path) == {}


def test_apply_selection_points_at_variant_folder(tmp_path, monkeypatch):
    env = tmp_path / "strata.env"
    env.write_text("GPUS=0,1\nFAMILY=unsloth\nMODEL=UD-Q4_K_XL\nGGUF_DIR=\n")
    monkeypatch.setattr(strata_router, "STRATA_ENV_FILE", str(env))
    ok, msg = strata_router.apply_selection("glimmer", "UD-Q4_K_XL", "/data/Strata-data/models/glimmer-chips")
    assert ok, msg
    text = env.read_text()
    assert "FAMILY=glimmer" in text and "MODEL=UD-Q4_K_XL" in text
    assert "GGUF_DIR=/data/Strata-data/models/glimmer-chips" in text
    assert (tmp_path / "model-env" / "glimmer-ud-q4_k_xl.env").exists()
    ok, _ = strata_router.apply_selection("glimmer", "UD-Q4_K_XL", "")
    assert ok and "GGUF_DIR=\n" in env.read_text()
