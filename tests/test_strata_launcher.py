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


# ---------------------------------------------------------------- Mistral 5 Nano (NemoChonk)

def test_launcher_pair_keeps_nemochonk_build_case():
    # NemoChonk's launcher matches --model exactly: "Ultra", not "ULTRA".
    assert sm.launcher_pair("nemochonk-ultra") == ("nemochonk", "Ultra")
    assert sm.launcher_pair("nemochonk-compact") == ("nemochonk", "Compact")
    assert sm.launcher_pair("nemochonk-gsq-3.0") == ("nemochonk", "GSQ-3.0")


def test_ensure_model_env_nemochonk_defaults(tmp_path):
    path, written = sm.ensure_model_env(tmp_path, "nemochonk", "Ultra")
    assert written and path.endswith("model-env/nemochonk-ultra.env")
    body = (tmp_path / "model-env" / "nemochonk-ultra.env").read_text()
    assert "Mistral 5 Nano Ultra" in body
    assert "CONTEXT=256k" in body and "PARALLEL=1" in body and "STRATA_SET=\n" in body


def _nano_cat():
    return {"nemochonk": {"files": {"Ultra": ["NemoChonk-Nano-95B-A7B-Ultra.strata"],
                                    "Compact": ["NemoChonk-Nano-95B-A7B-Compact.strata"]}}}


def test_launcher_variants_finds_staged_builds(tmp_path):
    models = tmp_path / "Strata-data" / "models"
    stock = models / "nemochonk"
    heretic = models / "nemochonk-heretic"
    partial = models / "nemochonk-half"
    for d in (stock, heretic, partial):
        d.mkdir(parents=True)
    (stock / "NemoChonk-Nano-95B-A7B-Ultra.strata").write_bytes(b"x")
    (heretic / "NemoChonk-Nano-95B-A7B-Ultra.strata").write_bytes(b"x")
    (heretic / "SOURCE").write_text("CreeJee/Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Strata\nmore\n")
    (partial / "NemoChonk-Nano-95B-A7B-Ultra.strata").write_bytes(b"x")
    (partial / "NemoChonk-Nano-95B-A7B-Ultra.strata.part").write_bytes(b"x")
    (models / "nemochonk-empty").mkdir()
    (models / "qwen4-35b-a3b").mkdir()
    got = sm.launcher_variants(_nano_cat(), tmp_path)
    # The stock folder is the family's own; only <family>-<name> folders with a finished build count.
    assert got == {"nemochonk": [{
        "name": "heretic", "builds": ["Ultra"],
        "source": "CreeJee/Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Strata",
        "dir": "/data/Strata-data/models/nemochonk-heretic"}]}
    # The stock build still reads as downloaded from its own folder.
    assert sm.launcher_downloaded(_nano_cat(), tmp_path) == {"nemochonk": {"Ultra"}}


def test_launcher_variants_without_models_folder(tmp_path):
    assert sm.launcher_variants(_nano_cat(), tmp_path) == {}


def test_apply_selection_points_at_variant_folder(tmp_path, monkeypatch):
    env = tmp_path / "strata.env"
    env.write_text("GPUS=0,1\nFAMILY=unsloth\nMODEL=UD-Q4_K_XL\nGGUF_DIR=\n")
    monkeypatch.setattr(strata_router, "STRATA_ENV_FILE", str(env))
    ok, msg = strata_router.apply_selection("nemochonk", "Ultra", "/data/Strata-data/models/nemochonk-heretic")
    assert ok, msg
    text = env.read_text()
    assert "FAMILY=nemochonk" in text and "MODEL=Ultra" in text
    assert "GGUF_DIR=/data/Strata-data/models/nemochonk-heretic" in text
    assert (tmp_path / "model-env" / "nemochonk-ultra.env").exists()
    # Back to the stock build clears the folder.
    ok, _ = strata_router.apply_selection("nemochonk", "Ultra", "")
    assert ok and "GGUF_DIR=\n" in env.read_text()
