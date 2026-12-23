"""Finding, installing and selecting the models Strata can run.

This is the Strata half of what `hf` + `downloader` + `autoconfig` do for llama.cpp, and it is
a different shape on purpose, because the engine is a different shape.

llama.cpp runs any GGUF: search the Hub, download a file, point a server at it. Strata runs
ONE architecture - Qwen3.8-Flash-Next - out of an expert pack its own setup builds, and it
resolves a model by EXACT FILENAME against a closed table of families and quant tiers:

    setup.gguf_choice("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf") -> ("qwen", "IQ3_S")
    setup.gguf_choice("Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf") -> None

So a straight port of the llama search would return hundreds of repos of which approximately
none are installable, and the one repo that IS installable would be rejected for having an
extra word in its filename. Neither half of that is useful.

What this module does instead:

  * reads the catalog of (family, tier) pairs LIVE FROM THE ENGINE, so it tracks whatever
    version of Strata is in the image rather than a copy that rots here (`catalog()`);
  * classifies a Hub repo against that catalog, allowing the decorated names a community
    re-quant or fine-tune actually ships, and producing the exact rename each file needs
    (`classify_repo()`);
  * plans the download, reusing byte-identical shards already on disk (`plan_install()`).

WHY RENAMING IS LEGITIMATE HERE, AND WHERE IT STOPS BEING SO. The name is not a checksum. It
is how setup looks the file up, and for the three GSQ-RCO families there is no checksum at all
- only the `unsloth` family pins SHA-256 (FAMILIES["unsloth"]["sha256"]), because its files are
fetched by setup itself. A GSQ-RCO file from a mirror repo is the same quantization of the same
architecture in the same two-shard layout, so handing it to setup under the name setup expects
is telling the truth about what it is. What would NOT be legitimate is renaming a file whose
quantization Strata cannot read (a K-quant, Unsloth's UD-IQ3_XXS) into a name it can: that
produces a confident failure deep inside the pack builder instead of an honest refusal up
front, which is exactly why `classify_repo` checks the quant format marker and the shard
layout rather than trusting the tier token in the name.

WHAT "INSTALLED" MEANS, AND THE SLOT LIMIT THAT FALLS OUT OF IT. Strata names a prepared pack
and its install config after family tag + tier: `strata-iq3_s.json`, `strata-swift-iq3_s.json`,
`strata-unsloth-ud-iq4_xs.json`. Two different mirrors of the SAME tier therefore collide
unless they go into different family slots, and there are only as many slots as there are
families that accept GSQ-RCO files. That is a real ceiling on "how many re-tunes can I keep
installed at once", it is not something this app can lift, and `free_slots()` exists so the UI
can say so before a download starts rather than after 55 GB has landed.
"""

from __future__ import annotations

import json
import re
import shlex
import time
from pathlib import Path
from dataclasses import dataclass, field

# The architecture every Strata pack is. A repo that does not say this in its filenames is not
# a Qwen3.8-Flash-Next mirror, whatever its repo id claims.
ARCH_MARKER = "qwen3.8-flash-next"

# The same fact as the GGUF header states it (`general.architecture`). Read off every Flash-Next
# file on wheatley, GSQ-RCO and Unsloth alike (2026-11-12). The header's general.name is no
# substitute: it reads "Qwen3.8 Flash Next" in some quants and "Qwen3.8-Flash-Next GSQ-RCO" in
# others, so ARCH_MARKER cannot be matched against it.
GGUF_ARCH = "qwen4exp"


def runs_gguf_arch(arch: str | None) -> bool:
    """True when Strata serves GGUFs of this architecture (the header's general.architecture)."""
    return (arch or "").strip().lower() == GGUF_ARCH

# The quantization format marker the three ISTA-DASLab-style families use. Strata's pack tool
# reads GSQ-RCO tensors; a file without this marker is some other quantizer's output even when
# its tier token (IQ3_S) matches one of ours.
GSQ_MARKER = "gsq-rco"

# Families whose files are GSQ-RCO and carry no pinned hashes, i.e. the slots a mirror repo can
# legitimately be installed into. `unsloth` and `gyro` are deliberately absent: their files ARE
# hash-pinned, so a mirror renamed into those slots would fail verify_sha256 - correctly, and
# confusingly. They install from their own repo instead (catalog_match).
MIRROR_SLOTS = ("qwen", "swift", "coder")

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

_CATALOG_TTL_S = 300.0
_catalog_cache: tuple[float, dict] | None = None


@dataclass
class Tier:
    """One (family, tier) pair the engine will serve, with the numbers the UI needs to size it."""
    family: str
    model: str
    family_title: str
    family_by: str
    tag: str                      # "" | "swift-" | "coder-" | "unsloth-"
    download_gb: float
    ram_gb: int
    arena_gb: float
    experimental: bool
    vision: bool                  # whether images are allowed on this pair
    shards: int
    first_shard: str              # the exact filename setup will look for
    hash_pinned: bool
    canonical_repo: str = ""      # the Hub repo this family's own files come from
    # Setup's own recipe for fetching this pair, read from the engine like the rest of the catalog:
    # every shard name, the pinned {name: [size, sha256]} for hash-pinned families, the family's
    # Hub URL (a pinned commit, with {q} for the tier) and where its vision encoder comes from.
    shard_files: list = field(default_factory=list)
    pins: dict = field(default_factory=dict)
    hf_url: str = ""
    mmproj_url: str = ""
    mmproj_file: str = ""

    @property
    def install_tag(self) -> str:
        """The pack/config name this pair occupies - the thing two installs can collide on."""
        return f"{self.tag}{self.model.lower()}"


@dataclass
class RepoMatch:
    """What a Hub repo can be installed as."""
    tier: Tier
    files: list[dict] = field(default_factory=list)   # {src, dst, size, sha}
    mmproj: dict | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(int(f.get("size") or 0) for f in self.files) + int((self.mmproj or {}).get("size") or 0)


def _docker_exec_json(container: str, code: str, timeout: int = 20) -> dict | None:
    """Run a snippet inside the engine container and parse its stdout as JSON.

    Through the Docker SDK, NOT a `docker` subprocess: this app's container has the daemon
    socket bind-mounted but no docker CLI on PATH, so shelling out would fail and the catalog
    would come back silently empty.

    The catalog is read from the RUNNING ENGINE rather than duplicated here: Strata adds
    families and tiers between releases, and a hardcoded copy would keep offering what the
    image no longer has, or hide what it gained, with no error either way.
    """
    from .utils import docker_client, timed_shell
    cli = docker_client()
    if cli is None:
        return None
    try:
        c = cli.containers.get(container)
        if c.status != "running":
            return None
        # 0.2 (upstream's image) has its Python and setup.py under /opt/strata/terminal; 0.1.x
        # (ours) had a venv in /opt/strata. setup.py is imported by name, so cd to its folder.
        q = shlex.quote(code)
        cmd = (f"if [ -x /opt/strata/terminal/python/bin/python3 ]; then cd /opt/strata/terminal && "
               f"exec /opt/strata/terminal/python/bin/python3 -c {q}; "
               f"else exec /opt/strata/.venv/bin/python -c {q}; fi")
        rc, out = c.exec_run(timed_shell(cmd, timeout), demux=False)
    except Exception:  # noqa: BLE001 - a stopped or missing engine is "no catalog", not an error
        return None
    if rc != 0 or not out:
        return None
    try:
        return json.loads(out.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return None


_CATALOG_CODE = r"""
import json, setup
out = {"families": {}, "models": {}}
for f, d in setup.FAMILIES.items():
    out["families"][f] = {
        "title": d.get("title", f), "by": d.get("by", ""), "tag": d.get("tag", ""),
        "vision": d.get("vision"), "shards": int(d.get("shards") or 2),
        "hash_pinned": bool(d.get("sha256")),
        "hf": d.get("hf", ""),
        "mmproj_hf": d.get("mmproj_hf", ""), "mmproj": d.get("mmproj", ""),
    }
for m, d in setup.MODELS.items():
    out["models"][m] = {
        "download_gb": float(d.get("download_gb") or 0), "ram_gb": int(d.get("ram_gb") or 0),
        "arena_gb": float(d.get("arena_gb") or 0),
        "experimental": bool(d.get("experimental")),
        "vision": d.get("vision"),
        "shards": int(d.get("shards") or 0),
        "families": list(d.get("families", ("qwen", "swift"))),
    }
out["files"] = {}
for f, d in setup.FAMILIES.items():
    for m in setup.MODELS:
        if f in setup.MODELS[m].get("families", ("qwen", "swift")):
            try:
                out["files"]["%s/%s" % (f, m)] = setup.model_file(d, m, 1)
            except Exception:
                pass
out["shard_files"], out["pins"] = {}, {}
for f, d in setup.FAMILIES.items():
    pinned = d.get("sha256") or {}
    for m in setup.MODELS:
        if f not in setup.MODELS[m].get("families", ("qwen", "swift")):
            continue
        try:
            n = int(setup.MODELS[m].get("shards") or d.get("shards") or 2)
            names = [setup.model_file(d, m, i) for i in range(1, n + 1)]
        except Exception:
            continue
        out["shard_files"]["%s/%s" % (f, m)] = names
        out["pins"]["%s/%s" % (f, m)] = {x: list(pinned[x]) for x in names if x in pinned}
print(json.dumps(out))
"""


def catalog(container: str = "strata", force: bool = False) -> list[Tier]:
    """Every (family, tier) the engine in `container` will serve. Empty when it cannot be read.

    Empty is a legitimate answer the UI must render as "the engine is not running", NOT as "no
    models exist": the catalog lives inside the image, so it is unreadable exactly when Strata
    is stopped - which is most of the time on a box where the engines take turns.
    """
    global _catalog_cache
    now = time.time()
    if not force and _catalog_cache and now - _catalog_cache[0] < _CATALOG_TTL_S:
        raw = _catalog_cache[1]
    else:
        raw = _docker_exec_json(container, _CATALOG_CODE)
        if raw is None:
            return []
        _catalog_cache = (now, raw)

    fams, models, files = raw.get("families", {}), raw.get("models", {}), raw.get("files", {})
    shard_files, pins = raw.get("shard_files", {}), raw.get("pins", {})
    out: list[Tier] = []
    for fname, f in fams.items():
        for mname, m in models.items():
            if fname not in m.get("families", ["qwen", "swift"]):
                continue
            first = files.get(f"{fname}/{mname}")
            if not first:
                continue
            # Vision resolves model-first, family-second, and only an explicit False blocks it -
            # the same expression setup uses. A missing key on both means "allowed", so `is False`
            # matters: `m.get("vision") or f.get("vision")` would read None as "no" and wrongly
            # hide images on every GSQ-RCO tier.
            v = m.get("vision", f.get("vision"))
            out.append(Tier(
                family=fname, model=mname,
                family_title=f.get("title", fname), family_by=f.get("by", ""),
                tag=f.get("tag", ""),
                download_gb=m.get("download_gb", 0.0), ram_gb=m.get("ram_gb", 0),
                arena_gb=m.get("arena_gb", 0.0),
                experimental=bool(m.get("experimental")),
                vision=v is not False,
                shards=int(m.get("shards") or f.get("shards") or 2),
                first_shard=first,
                hash_pinned=bool(f.get("hash_pinned")),
                canonical_repo=_repo_from_hf(f.get("hf", "")),
                shard_files=list(shard_files.get(f"{fname}/{mname}") or []),
                pins=dict(pins.get(f"{fname}/{mname}") or {}),
                hf_url=f.get("hf", ""),
                mmproj_url=f.get("mmproj_hf", ""),
                mmproj_file=f.get("mmproj", ""),
            ))
    out.sort(key=lambda t: (t.family, t.download_gb))
    return out


# ---------------------------------------------------------------- the launcher's own families
#
# setup.FAMILIES (the catalog above) is only Qwen3.8-Flash-Next. From 0.2.2x Strata's launcher also
# runs other models - Qwen4-35B-A3B (0.2.26), Inkling 2 Mini, Ling-3.2-Air, Hy4-Flash - from a
# registry of their own, which the catalog cannot see. Their installs still land in the install
# folder as strata-<family>-<model>.json, so a tag splits on the family name, and the wrapper
# (entrypoint-0.2.sh) starts any of them from FAMILY / MODEL like the rest.
#
# What they need that Flash-Next does not: settings of their own. strata.env's PARALLEL /
# STRATA_SET / CONTEXT were tuned for Flash-Next and stop these engines (Inkling died on an
# inherited --conversation-cache-mib, 2026-11-27), so the wrapper sources
# ./strata/model-env/<family>-<model>.env after strata.env, and "Use next start" writes one from
# MODEL_ENV_DEFAULTS when the model has none. An existing file is the user's and is never rewritten.
# Mistral 5 Nano (nemochonk) was listed here from PR #181 and removed on the user's word the same
# day (2026-12-23, "it kinda sucked"); Strata still runs it, this app no longer offers it.
LAUNCHER_FAMILIES = ("qwen4-35b-a3b", "inkling-2-mini", "ling-3.2-air", "hy4-flash", "glimmer")

MODEL_ENV_DEFAULTS: dict[str, dict[str, str]] = {
    # 256K is what Qwen4 was trained on; above it Strata's setup adds experimental rope scaling.
    "qwen4-35b-a3b": {"CONTEXT": "256k", "PARALLEL": "1", "STRATA_SET": ""},
    # Measured 2026-11-27: one slot at 128K loads; four at 256K did not fit.
    "inkling-2-mini": {"CONTEXT": "128k", "PARALLEL": "1", "STRATA_SET": "", "PRESET": "inkling"},
    # Muse-Glimmer 1.5 30B: Strata's own default context (128K), one slot.
    "glimmer": {"CONTEXT": "128k", "PARALLEL": "1", "STRATA_SET": ""},
}
_MODEL_ENV_GENERIC = {"PARALLEL": "1", "STRATA_SET": ""}

LAUNCHER_TITLES = {"qwen4-35b-a3b": "Qwen4-35B-A3B", "inkling-2-mini": "Inkling 2 Mini",
                   "ling-3.2-air": "Ling-3.2-Air", "hy4-flash": "Hy4-Flash",
                   "glimmer": "Muse-Glimmer 1.5 30B"}


def launcher_pair(tag: str) -> tuple[str, str] | None:
    """(family, model) for an install tag of a launcher family, None for any other tag.

    The run config records neither, so the tag is the only source; the model comes back upper
    case, which the launcher accepts for every family (`--model` is matched in any case)."""
    t = (tag or "").strip().lower()
    for fam in LAUNCHER_FAMILIES:
        if t.startswith(fam + "-") and len(t) > len(fam) + 1:
            return fam, t[len(fam) + 1:].upper()
    return None


def model_env_path(strata_dir, family: str, model: str):
    from pathlib import Path
    key = f"{family}-{model}".lower().replace("/", "_")
    return Path(strata_dir) / "model-env" / f"{key}.env"


def ensure_model_env(strata_dir, family: str, model: str) -> tuple[str | None, bool]:
    """(path, written) of the per-model settings file for a launcher family; (None, False) for
    any other family, which runs on strata.env alone. Never overwrites an existing file."""
    if family not in LAUNCHER_FAMILIES or not (_NAME_RE.match(family) and _NAME_RE.match(model)):
        return None, False
    p = model_env_path(strata_dir, family, model)
    if p.exists():
        return str(p), False
    vals = MODEL_ENV_DEFAULTS.get(family, _MODEL_ENV_GENERIC)
    lines = [f"# {LAUNCHER_TITLES.get(family, family)} {model} on Strata. Sourced by entrypoint-0.2.sh after",
             "# strata.env when FAMILY / MODEL name this model; what it sets wins. Written by Model Loader",
             "# with its defaults; edit freely, the app never rewrites an existing file."]
    lines += [f"{k}={v}" for k, v in vals.items()]
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".env.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(p)
    except OSError:
        return None, False
    return str(p), True


_LAUNCHER_CODE = r"""
import json
out = {}
try:
    from strata_control import qwen4_family as q
    try:
        builds = list(q.offered_builds("hip"))
    except TypeError:
        builds = list(q.offered_builds())
    try:
        default = q.default_build_for("hip")
    except Exception:
        default = ""
    files = {}
    for b in builds:
        mf = getattr(q, "MODEL_FILES", {}).get(b)
        files[b] = [mf] if mf else ["Qwen4-35B-A3B-%s-00001-of-00002.gguf" % b]
    out["qwen4-35b-a3b"] = {"builds": builds, "default": default, "files": files}
except Exception as e:
    out["_error"] = str(e)[:200]
try:
    from strata_control import glimmer_family as g
    builds = list(g.BUILDS)
    out["glimmer"] = {"builds": builds, "default": getattr(g, "DEFAULT_BUILD", ""),
                      "files": {b: [g.MODEL_FILES[b]] for b in builds if g.MODEL_FILES.get(b)}}
except Exception as e:
    out["_error_glimmer"] = str(e)[:200]
print(json.dumps(out))
"""
_launcher_cache: tuple[float, dict] | None = None


def launcher_catalog(container: str = "strata", force: bool = False) -> dict[str, dict]:
    """{family: {"title", "builds": [model, ...], "default": model, "files": {model: [first file]}}}
    for the launcher families the engine in `container` offers on this card. Read from the engine
    (Strata's qwen4_family), cached like catalog(); empty when the engine is not running."""
    global _launcher_cache
    now = time.time()
    if not force and _launcher_cache and now - _launcher_cache[0] < _CATALOG_TTL_S:
        raw = _launcher_cache[1]
    else:
        raw = _docker_exec_json(container, _LAUNCHER_CODE) or {}
        if raw and any(k != "_error" for k in raw):
            _launcher_cache = (now, raw)
    out = {}
    for fam, d in raw.items():
        if fam.startswith("_") or not isinstance(d, dict):
            continue
        out[fam] = {"title": LAUNCHER_TITLES.get(fam, fam), "builds": list(d.get("builds") or []),
                    "default": d.get("default") or "", "files": dict(d.get("files") or {})}
    return out


def launcher_variants(cat: dict[str, dict], data_dir=None) -> dict[str, list[dict]]:
    """{family: [{"name", "dir", "builds", "source"}]}: the user's own builds of a launcher family,
    staged beside Strata's folder as Strata-data/models/<family>-<name>/, with the build's
    companions next to it. "dir" is that folder as the container sees it, for GGUF_DIR; "source"
    is the first line of an optional SOURCE file there, naming where the build came from.

    A folder holds a build under its official file name, or as its one GGUF under a name of its
    own that ends in the build ("...-CHiPS-Abliterated-UD-Q4_K_XL.gguf"), which Strata's Glimmer
    setup adopts as the folder's model. A file counts only when complete (no .part beside it)."""
    from pathlib import Path
    from . import strata as strata_engine
    root = (Path(data_dir) if data_dir else strata_engine.live_data_dir()) / "Strata-data" / "models"
    out: dict[str, list[dict]] = {}
    try:
        dirs = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return out
    for fam, d in cat.items():
        for folder in dirs:
            name = folder.name[len(fam) + 1:]
            if not folder.name.startswith(fam + "-") or not _NAME_RE.match(name):
                continue
            files = d.get("files") or {}
            builds = [b for b, names in files.items()
                      if names and all(_complete(folder / n) for n in names)]
            if not builds:
                b = _build_of_own_gguf(folder, list(files))
                builds = [b] if b else []
            if not builds:
                continue
            source = ""
            try:
                source = (folder / "SOURCE").read_text(encoding="utf-8").splitlines()[0].strip()[:120]
            except (OSError, IndexError, UnicodeDecodeError):
                pass
            out.setdefault(fam, []).append({"name": name, "builds": builds, "source": source,
                                            "dir": f"/data/Strata-data/models/{folder.name}"})
    return out


def _complete(path) -> bool:
    return path.is_file() and not path.with_name(path.name + ".part").exists()


def _build_of_own_gguf(folder, builds: list[str]) -> str | None:
    """The build a folder's one model GGUF is, by the end of its name; None unless the folder
    holds exactly one complete GGUF that is not a companion (dflash- drafter, mmproj- vision)."""
    try:
        ggufs = [p for p in folder.iterdir() if p.suffix.lower() == ".gguf"
                 and not p.name.lower().startswith(("dflash-", "mmproj-")) and _complete(p)]
    except OSError:
        return None
    if len(ggufs) != 1:
        return None
    name = ggufs[0].name.lower()
    hits = [b for b in builds if name.endswith("-" + b.lower() + ".gguf")]
    return max(hits, key=len) if hits else None


def launcher_downloaded(cat: dict[str, dict], data_dir=None) -> dict[str, set[str]]:
    """{family: {model, ...}} whose first model file is complete in Strata's own model folder
    (Strata-data/models/<family>/). A download still running leaves a .part beside the name."""
    from pathlib import Path
    from . import strata as strata_engine
    root = Path(data_dir) if data_dir else strata_engine.live_data_dir()
    out: dict[str, set[str]] = {}
    for fam, d in cat.items():
        folder = root / "Strata-data" / "models" / fam
        have = set()
        for model, names in (d.get("files") or {}).items():
            if names and all((folder / n).is_file() for n in names):
                have.add(model)
        out[fam] = have
    return out


def _repo_from_hf(url: str) -> str:
    """"owner/name" out of a family's Hub URL, which carries a path and placeholders after it."""
    m = re.search(r"huggingface\.co/([^/]+/[^/{}]+)", url or "")
    return m.group(1).rstrip("/") if m else ""


_HF_RESOLVE_RE = re.compile(r"huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/?(.*)$")


def hf_location(url: str, model: str = "") -> tuple[str, str, str] | None:
    """(repo, revision, path prefix) out of a family's resolve URL, with {q} filled in.

    Setup fetches from a PINNED COMMIT, not main: `.../Qwen3.8-Flash-Next-GGUF/resolve/38bb39e.../{q}/`.
    Downloading from main instead would be downloading whatever the publisher pushed since, which
    for a hash-pinned family is a file setup will reject and delete.
    """
    m = _HF_RESOLVE_RE.search(url or "")
    if not m:
        return None
    prefix = m.group(3).replace("{q}", model)
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return m.group(1), m.group(2), prefix


def catalog_match(tier: Tier) -> RepoMatch | None:
    """What setup itself would fetch for `tier`, as a RepoMatch: every shard under the exact name
    setup looks for, from the family's own repo at setup's pinned commit, plus the vision encoder.

    This is how a family whose files are hash-pinned (Unsloth, Gyro) gets installed: there is no
    renaming and no choosing, only the publisher's files, which is the one thing a pin accepts.
    It serves every other family's own repo too, so any pair in the catalog can be installed from
    the catalog. Sizes and hashes come from the pins where there are pins; the route fills the
    rest from the Hub (`fetch_etags`) before planning. None when the engine gave no recipe.
    """
    loc = hf_location(tier.hf_url, tier.model)
    if loc is None or not tier.shard_files:
        return None
    repo, rev, prefix = loc
    files = []
    for name in tier.shard_files:
        pin = tier.pins.get(name) or []
        files.append({"src": prefix + name, "dst": name,
                      "size": int(pin[0]) if len(pin) > 0 else 0,
                      "sha": str(pin[1]).lower() if len(pin) > 1 else "",
                      "pinned": len(pin) > 1, "repo": repo, "rev": rev})
    mm = None
    mloc = hf_location(tier.mmproj_url) if tier.vision and tier.mmproj_file else None
    if mloc:
        mrepo, mrev, mprefix = mloc
        mm = {"src": mprefix + tier.mmproj_file, "dst": tier.mmproj_file, "size": 0, "sha": "",
              "pinned": False, "repo": mrepo, "rev": mrev}
    return RepoMatch(tier=tier, files=files, mmproj=mm)


def parse_shard(name: str) -> tuple[int, int] | None:
    """(index, total) from a `-00001-of-00002.gguf` suffix, or None when it has none."""
    m = _SHARD_RE.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _tier_token_in(name: str, model: str) -> bool:
    """Whether `name` carries exactly this tier's token, bounded so IQ3_S never matches IQ3_XXS.

    Plain substring is wrong in both directions here: "Q2_0" is inside "UD-Q2_K_XL", and
    "IQ3_S" is not inside "IQ3_XXS" but "Q3_S" nearly is. Bounding on the separators these
    names actually use (-, _, ., start, end) is what keeps the tiers apart.
    """
    return re.search(rf"(?:^|[-_.]){re.escape(model)}(?:$|[-_.])", name, re.IGNORECASE) is not None


def classify_repo(repo_files: list[dict], tiers: list[Tier] | None = None,
                  container: str = "strata", repo_id: str = "") -> list[RepoMatch]:
    """Which catalog tiers a Hub repo can be installed as, and the rename each file needs.

    `repo_files` is [{"path": "IQ3_S/Foo-IQ3_S-00001-of-00002.gguf", "size": int, "sha": str}].
    `sha` is optional and only used to spot shards already on disk later.

    A tier matches when the repo holds a COMPLETE shard set for it that looks like the right
    thing: the architecture marker, the quant-format marker, that tier's token, and the shard
    count the family declares. Partial sets are dropped rather than offered, because a missing
    shard surfaces as a pack-builder failure tens of GB into a download.

    A hash-pinned family (Unsloth, Gyro) matches only its OWN repo, `repo_id`, holding every shard
    under the exact name setup pins: then it is offered as `catalog_match` describes it, because
    those files are the only ones the pins will accept.
    """
    tiers = tiers if tiers is not None else catalog(container)
    if not tiers:
        return []

    ggufs = [f for f in repo_files
             if str(f.get("path", "")).lower().endswith(".gguf")
             and "mmproj" not in str(f.get("path", "")).rsplit("/", 1)[-1].lower()]
    mmprojs = [f for f in repo_files
               if "mmproj" in str(f.get("path", "")).rsplit("/", 1)[-1].lower()]

    out: list[RepoMatch] = []
    names_here = {str(f.get("path", "")).rsplit("/", 1)[-1]: f for f in ggufs}
    for tier in tiers:
        if tier.family not in MIRROR_SLOTS:
            # Hash-pinned: only the publisher's own files, under their own names, can satisfy it,
            # so it matches its own repo or nothing.
            own = bool(repo_id) and repo_id.lower() == (tier.canonical_repo or "").lower()
            if own and tier.shard_files and all(n in names_here for n in tier.shard_files):
                m = catalog_match(tier)
                if m is not None:
                    for f in m.files:
                        f["size"] = f["size"] or int(names_here[f["dst"]].get("size") or 0)
                    out.append(m)
            continue
        want = parse_shard(tier.first_shard)
        want_total = want[1] if want else tier.shards

        picked: dict[int, dict] = {}
        for f in ggufs:
            base = str(f["path"]).rsplit("/", 1)[-1]
            low = base.lower()
            if ARCH_MARKER not in low or GSQ_MARKER not in low:
                continue
            if not _tier_token_in(base, tier.model):
                continue
            sh = parse_shard(base)
            if not sh or sh[1] != want_total:
                continue
            picked.setdefault(sh[0], f)

        if len(picked) != want_total:
            continue

        files = []
        for idx in sorted(picked):
            src = picked[idx]
            files.append({
                "src": src["path"],
                "dst": re.sub(r"-\d{5}-of-\d{5}\.gguf$", f"-{idx:05d}-of-{want_total:05d}.gguf",
                              tier.first_shard, flags=re.IGNORECASE),
                "size": int(src.get("size") or 0),
                "sha": src.get("sha") or "",
            })

        warnings: list[str] = []
        # Size sanity: the catalog knows roughly what this tier weighs. A repo whose "IQ3_S" is
        # half the expected size is not that tier however it is named, and finding that out
        # from a pack failure after the download is the outcome this check exists to prevent.
        got_gb = sum(f["size"] for f in files) / 1e9
        if tier.download_gb and got_gb and not (0.75 <= got_gb / tier.download_gb <= 1.25):
            warnings.append(f"this repo's {tier.model} is {got_gb:.1f} GB, but the catalog "
                            f"expects about {tier.download_gb:.1f} GB — check it is really "
                            f"{tier.model} before installing")

        mm = None
        if mmprojs and tier.vision:
            # Smallest mmproj: repos ship BF16/F16/Q8_0 of one encoder and the pack only uses one.
            pick = min(mmprojs, key=lambda f: int(f.get("size") or 0))
            mm = {"src": pick["path"], "dst": _mmproj_name(tier, container),
                  "size": int(pick.get("size") or 0), "sha": pick.get("sha") or ""}

        out.append(RepoMatch(tier=tier, files=files, mmproj=mm, warnings=warnings))
    return out


_MMPROJ_CACHE: dict[str, str] = {}


def _mmproj_name(tier: Tier, container: str) -> str:
    """The vision encoder filename this family's setup looks for."""
    key = tier.family
    if key in _MMPROJ_CACHE:
        return _MMPROJ_CACHE[key]
    raw = _docker_exec_json(
        container,
        "import json, setup; print(json.dumps({'n': setup.FAMILIES[%r].get('mmproj','')}))" % tier.family)
    name = (raw or {}).get("n") or "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
    _MMPROJ_CACHE[key] = name
    return name


def free_slots(installed_tags: set[str], tiers: list[Tier]) -> list[Tier]:
    """Catalog pairs whose pack/config name is not already taken.

    See the module docstring: the ceiling on simultaneously installed mirrors of one tier is
    the number of family slots, and the UI should say which are left BEFORE a download.
    """
    return [t for t in tiers if t.install_tag not in installed_tags]


# ---------------------------------------------------------------- installed state

# Where this app can see Strata's volume. model-loader mounts ./strata as /strata, and the
# engine's data lives under it, so the installed set is read from the FILESYSTEM rather than
# by exec'ing into the container. That difference matters: the engines take turns on the cards,
# so Strata is stopped much of the time, and "what is installed" has to answer while it is.
DATA_DIR = "/strata/data"


# How a path inside the ENGINE container maps to one this app can see. The two containers
# mount the same data under different names, so "does this file exist" is answerable here only
# after translating. /opt/strata lives inside the engine's image and is always present, so it is
# not checked rather than guessed at.
_PATH_VIEWS = (
    ("/gguf-root/", "/models/"),      # the models root, ./models in both compose services
)


def _missing_sources(cfg: dict, root=None) -> list[str]:
    """Paths an install needs that are NOT there any more.

    An install can rot without anything touching it, for example when a mount is renamed: the
    config stays valid and the pack intact, and the only symptom is a container that will not
    start. An install whose files have moved should say so where it is listed, not when it is
    selected.
    """
    out: list[str] = []
    paths = [v for v in (cfg.get("args") or []) if isinstance(v, str) and v.startswith("/")]
    vision = cfg.get("vision")
    if isinstance(vision, dict):
        paths += [v for v in vision.values() if isinstance(v, str) and v.startswith("/")]
    for raw in paths:
        if raw.startswith("/opt/strata"):
            continue                              # inside the engine image; always present
        local = None
        # the engine's /data is wherever the deployment's volume is (./strata/data on 0.1,
        # ./strata/data2 on 0.2), passed in by the caller
        views = _PATH_VIEWS + ((("/data/", str(root).rstrip("/") + "/"),) if root else ())
        for pref, here in views:
            if raw.startswith(pref):
                local = here + raw[len(pref):]
                break
        from pathlib import Path as _P
        if local is None:
            out.append(raw)                       # an old mount name, e.g. the retired /gguf
        elif not _P(local).exists():
            out.append(raw)
    return out


def installed(data_dir: str | None = None) -> dict[str, dict]:
    """{install_tag: {"config": path, "pack": path|None, "bytes": int}} for prepared models.

    An install is a prepared PACK plus an install CONFIG, both named after family tag + tier
    (`strata-swift-iq3_s.json`, `packs/swift-iq3_s`). The config alone is what the entry point
    tests for with `[ -f $cfg ]` to decide whether to run a setup pass, so the config is the
    authority on "installed" and the pack is reported beside it for size.
    """
    from pathlib import Path
    from . import strata as strata_engine
    root = Path(data_dir) if data_dir else strata_engine.live_data_dir()
    out: dict[str, dict] = {}
    cfg_dir = strata_engine.configs_dir(root)
    try:
        entries = sorted(cfg_dir.glob("strata-*.json"))
    except OSError:
        return out
    for c in entries:
        tag = c.stem[len("strata-"):]
        pack = strata_engine.packs_dir(root) / tag
        size = 0
        if pack.is_dir():
            try:
                size = sum(f.stat().st_size for f in pack.rglob("*") if f.is_file())
            except OSError:
                size = 0
        try:
            cfg = json.loads(c.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        out[tag] = {"config": str(c), "pack": str(pack) if pack.is_dir() else None, "bytes": size,
                    "missing": _missing_sources(cfg, root)}
    return out


# ---------------------------------------------------------------- download planning

def _index_local(models_root: str) -> dict[int, list[str]]:
    """{size: [path, ...]} for GGUFs already on disk - candidates to verify, never to trust."""
    from pathlib import Path
    out: dict[int, list[str]] = {}
    try:
        for p in Path(models_root).rglob("*.gguf"):
            try:
                out.setdefault(p.stat().st_size, []).append(str(p))
            except OSError:
                continue
    except OSError:
        pass
    return out


_sha_cache: dict[tuple[str, int, int], str] = {}


def local_sha256(path: str) -> str:
    """sha256 of a local file, cached on (path, size, mtime). "" when it cannot be read.

    Hashing tens of GB is slow, so this is only ever called on a file whose SIZE already
    matches something we were about to download - i.e. when the alternative is fetching those
    same tens of GB over the network. A minute of disk read beats half an hour of download.
    """
    import hashlib
    from pathlib import Path
    try:
        st = Path(path).stat()
    except OSError:
        return ""
    key = (path, st.st_size, int(st.st_mtime))
    if key in _sha_cache:
        return _sha_cache[key]
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(16 << 20)
                if not b:
                    break
                h.update(b)
    except OSError:
        return ""
    _sha_cache[key] = h.hexdigest()
    return _sha_cache[key]


def plan_install(match: RepoMatch, models_root: str, dest_subdir: str,
                 verify: bool = True) -> dict:
    """What actually has to be downloaded for `match`, after reusing what is already here.

    Returns {"fetch", "reuse", "candidates", "fetch_bytes", "saved_bytes", "dest"}.

    REUSE IS THE POINT OF THIS FUNCTION, not an optimisation. These families publish ONE
    n-gram-table shard and share it across every quant tier and across mirror repos: the
    abliterated IQ3_S shard 2 and ISTA-DASLab's IQ3_S shard 2 are the same 28.8 GB object
    (sha256 316b46f3...). Re-fetching it would double a 55 GB download for nothing.

    REUSE IS BY CONTENT HASH ONLY. Weights and encoders of one architecture collide on size
    routinely (a different model's vision encoder can weigh exactly the same), so size is a way
    to FIND a candidate and never a reason to trust one. A size candidate is hashed
    (`verify=True`) and either confirmed or discarded; with `verify=False` it is reported under
    "candidates" for the UI to offer, and is NOT counted as reuse.

    `match.files[*]["sha"]` is the Hub's LFS etag, which is the file's sha256. Fill it in with
    `fetch_etags()` before planning, or every reuse decision degrades to a candidate.
    """
    from pathlib import Path
    by_size = _index_local(models_root)
    dest = Path(models_root) / dest_subdir

    fetch, reuse, candidates = [], [], []
    for f in list(match.files) + ([match.mmproj] if match.mmproj else []):
        want_sha = (f.get("sha") or "").lower()
        target = dest / f["dst"]

        # Already in place and the right size: confirm by hash when we have one to confirm against.
        if target.exists() and target.stat().st_size == f["size"]:
            if not want_sha or local_sha256(str(target)) == want_sha:
                reuse.append({**f, "from": str(target), "how": "already in place"})
                continue

        hits = [h for h in by_size.get(f["size"], []) if h != str(target)]
        if hits and want_sha and verify:
            found = next((h for h in hits if local_sha256(h) == want_sha), None)
            if found:
                reuse.append({**f, "from": found, "how": "identical file already on disk"})
                continue
        elif hits and not want_sha:
            candidates.append({**f, "from": hits[0],
                               "how": "same size, but the Hub gave no hash to confirm it"})
        elif hits and not verify:
            candidates.append({**f, "from": hits[0], "how": "same size, not yet verified"})

        fetch.append(f)

    return {
        "dest": str(dest),
        "fetch": fetch, "reuse": reuse, "candidates": candidates,
        "fetch_bytes": sum(f["size"] for f in fetch),
        "saved_bytes": sum(f["size"] for f in reuse),
    }


async def fetch_etags(repo_id: str, paths: list[str], revision: str = "main") -> dict[str, str]:
    """{path: sha256} from the Hub, read from the `x-linked-etag` header.

    THE HEADER CHOICE IS THE WHOLE FUNCTION. A resolve URL answers with TWO 64-hex values and
    only one of them is the file's content hash:

        x-linked-etag: 316b46f3...   <- sha256 of the bytes; matches `sha256sum` on disk
        etag:          076b2d0a...   <- the CDN/Xet object hash; matches NOTHING local

    Both look like a sha256, so reading the wrong one fails silently and expensively: every
    reuse check then compares a real local hash against a CDN hash, never matches, and the
    planner re-downloads tens of GB it already has.

    `follow_redirects` is OFF for the same reason: huggingface.co answers the HEAD with
    x-linked-etag and then redirects to a CDN whose response carries only `etag`. Following the
    redirect throws the useful header away.
    """
    import httpx
    out: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
        for p in paths:
            url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{p}"
            try:
                r = await client.head(url)
            except httpx.HTTPError:
                continue
            tag = (r.headers.get("x-linked-etag") or "").strip().strip('"')
            if re.fullmatch(r"[0-9a-f]{64}", tag):
                out[p] = tag
    return out


def write_done_marks(folder, pins: dict) -> list[str]:
    """Record a pinned shard's verified hash where setup looks for it, so a start does not re-hash it.

    Setup checks a hash-pinned shard (Unsloth, Gyro) with verify_sha256, which returns at once when
    the shard's finish mark `<name>.done` already says `sha256 <pin>`, and otherwise hashes the whole
    file and writes that mark. Strata sees ./models read-only, so the mark cannot be written there
    and every start would hash the set again (111 GB for UD-Q4_K_XL). This app can write ./models,
    so it hashes each shard once and writes the same mark, only when the hash IS the pin.
    Returns the names marked.
    """
    folder = Path(folder)
    done: list[str] = []
    for name, pin in (pins or {}).items():
        if len(pin) < 2:
            continue
        size, sha = int(pin[0]), str(pin[1]).lower()
        p, m = folder / name, folder / (name + ".done")
        try:
            if not p.is_file() or p.stat().st_size != size:
                continue
            if m.is_file() and f"sha256 {sha}" in m.read_text(encoding="utf-8", errors="replace"):
                continue
        except OSError:
            continue
        if local_sha256(str(p)) == sha:
            try:
                m.write_text(f"sha256 {sha}", encoding="utf-8")
                done.append(name)
            except OSError:
                pass
    return done


_marking: set[str] = set()


def mark_in_background(folder, pins: dict) -> bool:
    """write_done_marks on a thread, one per folder at a time. False when one is already running."""
    import threading
    key = str(folder)
    if key in _marking or not pins:
        return False
    _marking.add(key)

    def run():
        try:
            write_done_marks(folder, pins)
        finally:
            _marking.discard(key)

    threading.Thread(target=run, name=f"strata-marks-{Path(key).name}", daemon=True).start()
    return True


# ---------------------------------------------------------------- carrying out an install

def materialize_reuse(plan: dict) -> list[str]:
    """Put the reused files in place as HARDLINKS, falling back to a copy across filesystems.

    A hardlink because these are 1-29 GB objects and a second copy buys nothing: the sources
    are read-only inputs to the pack builder, which never writes to them. On this box that is
    the difference between an install costing 55 GB and costing 85 GB.

    Returns the list of messages for the UI; never raises, because a failed link is a reason to
    download that file instead, not a reason to fail the whole install.
    """
    import os
    import shutil
    from pathlib import Path
    out: list[str] = []
    dest = Path(plan["dest"])
    dest.mkdir(parents=True, exist_ok=True)
    for f in plan.get("reuse", []):
        src, dst = Path(f["from"]), dest / f["dst"]
        if dst.exists() and dst.stat().st_size == f["size"]:
            continue
        try:
            os.link(src, dst)
            out.append(f"linked {dst.name} ({f['size'] / 1e9:.1f} GB, no extra disk)")
        except OSError:
            try:
                shutil.copy2(src, dst)
                out.append(f"copied {dst.name} ({f['size'] / 1e9:.1f} GB)")
            except OSError as e:
                out.append(f"could not place {dst.name}: {e}")
    return out


# ---------------------------------------------------------------- which model the engine runs

_SEL_KEYS = ("FAMILY", "MODEL", "GGUF_DIR")
# What a selection may say. These reach strata.env from a form post, and that file is sourced by
# sh at every start, so they are checked here as well as quoted by strata_env.
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_GGUF_DIR_RE = re.compile(r"^(?:/(?:gguf-root|data)/)?[A-Za-z0-9][A-Za-z0-9_./-]*$")   # 0.1 used bare names


def read_selection(env_path: str) -> dict[str, str]:
    """{FAMILY, MODEL, GGUF_DIR} as the pin file currently names them ("" when it does not)."""
    from . import strata_env
    env = strata_env.read(env_path)
    return {k: env.get(k, "") for k in _SEL_KEYS}


def set_selection(env_path: str, family: str, model: str, gguf_dir: str) -> tuple[bool, str]:
    """Rewrite FAMILY / MODEL / GGUF_DIR in the pin file, leaving every comment and the GPU
    pin untouched - the same single-writer discipline `strata.set_pin` uses on the same file.

    THIS ONLY TAKES EFFECT IF THE ENTRY POINT EXPORTS THESE NAMES. compose bakes `env_file`
    into a container at create time and its own `environment:` block outranks the file, so the
    service's entry point must re-source this file AND export these three the way it already
    does for GPU/GPUS. Without that half, this function writes a value nothing reads.
    """
    from . import strata_env
    if not (_NAME_RE.match(family) and _NAME_RE.match(model)):
        return False, f"not a Strata family / tier: {family!r} / {model!r}"
    if gguf_dir and not (_GGUF_DIR_RE.match(gguf_dir) and ".." not in gguf_dir):
        return False, f"not a model folder Strata can see: {gguf_dir!r}"
    ok, why = strata_env.update(env_path, {"FAMILY": family, "MODEL": model, "GGUF_DIR": gguf_dir})
    if not ok:
        return False, why
    return True, f"next start: {family} / {model}" + (f" from {gguf_dir}" if gguf_dir else "")


# ---------------------------------------------------------------- where an install came from

# A prepared pack records the family slot and the tier - `swift-iq3_s` - and nothing about the
# repo the files came from. That is fine for the engine and wrong for a person: once a mirror
# is installed into a borrowed slot, the slot name actively misdescribes it. SC117's abliterated
# IQ3_S sitting in the `swift` slot is not Swift 1.5, and a list that calls it `swift-iq3_s` is
# telling the user something false every time they look at it.
#
# So the app keeps its own small record beside the engine's. It is NOT written into Strata's
# config: setup owns that file and regenerates it, and anything we add there is lost on the next
# pass (the lesson the hand-edited vision block keeps teaching). This lives in the app's own kv
# store, where the app is the only writer and a re-setup cannot touch it.
_PROV_KEY = "strata.install_provenance"


def provenance() -> dict[str, dict]:
    """{install_tag: {"repo": "owner/name", "family": str, "model": str, "at": epoch}}."""
    from . import db
    try:
        return json.loads(db.get_setting(_PROV_KEY, "") or "{}")
    except (ValueError, TypeError):
        return {}


def record_provenance(install_tag: str, repo_id: str, family: str, model: str,
                      canonical_repo: str = "", subdir: str = "",
                      files: list[str] | None = None) -> None:
    """Remember which repo an install came from. Overwrites: a slot holds one thing at a time.

    `borrowed` is decided HERE, where the family's own repo is known from the catalog, and
    stored as a fact. Deriving it later by comparing the repo id against the slot name is
    string-guessing that gets `unsloth-ud-iq4_xs` wrong - "unsloth-ud" is not a family name,
    so Unsloth's own file in Unsloth's own slot reads as borrowed.
    """
    from . import db
    cur = provenance()
    cur[install_tag] = {"repo": repo_id, "family": family, "model": model,
                        "at": int(time.time()),
                        "borrowed": bool(canonical_repo) and repo_id.lower() != canonical_repo.lower()}
    if subdir:
        # Where the files went and which they are, so a download Strata has not set up yet can
        # be found, shown and selected (downloaded_installs).
        cur[install_tag].update(dir=subdir, files=list(files or []))
    db.set_setting(_PROV_KEY, json.dumps(cur))


def stranded_installs(tiers, known: set[str], data_root=None, models_root=None) -> dict[str, dict]:
    """{install_tag: {...}} for tiers whose files are on disk but whose run config is gone.

    0.2's setup deletes the saved run settings of every install made for a different card
    selection ("The saved run settings use graphics card '1', GPU/GPUS asks for '0,1': making
    them again (model files are kept)") and makes them again at that model's next start. Until
    then the install is listed nowhere, and the entry point, which finds a model's folder from
    its run config, would leave GGUF_DIR empty, so setup would download the model again. Found
    here by the catalog's own shard names, in the engine's model folder or in ./models, and
    offered with that folder.
    """
    from pathlib import Path
    from . import strata as strata_engine
    from .config import settings
    data_root = Path(data_root) if data_root else strata_engine.live_data_dir()
    places = [(data_root / "Strata-data" / "models", "/data/Strata-data/models/"),
              (Path(models_root) if models_root else settings.models_dir, _PATH_VIEWS[0][0])]
    folders: list[tuple[Path, str]] = []
    for root, engine_prefix in places:
        try:
            folders += [(p, engine_prefix + p.name) for p in sorted(root.iterdir()) if p.is_dir()]
        except OSError:
            continue
    prov = provenance()
    out: dict[str, dict] = {}
    for t in tiers:
        tag = t.install_tag
        if tag in known or not t.first_shard:
            continue
        n = max(1, int(t.shards or 1))
        names = ([t.first_shard.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
                 if n > 1 and "-00001-of-" in t.first_shard else [t.first_shard])
        hit = next(((f, engine) for f, engine in folders if all((f / x).is_file() for x in names)), None)
        if hit:
            out[tag] = {"about": describe_install(tag, prov), "family": t.family, "model": t.model,
                        "gguf_dir": hit[1], "files": len(names), "present": len(names),
                        "complete": True, "stranded": True}
    return out


def downloaded_installs(installed_tags: set[str], models_dir=None) -> dict[str, dict]:
    """{install_tag: {...}} for models downloaded from HF search that Strata has not set up yet.

    0.2 lists an install once its setup has written a run config, and setup only runs at a
    start. A fresh download has neither, so it was listed nowhere and could not be chosen; and
    a selection naming only FAMILY / MODEL left the entry point no folder (it finds one from a
    run config, or 0.1's <family>-<MODEL> folder), so setup would have DOWNLOADED the family's
    own model instead - tens of GB, over 16 connections. These are offered with the folder their
    files are in, as Strata sees it, which "Use next start" writes as GGUF_DIR.
    """
    from pathlib import Path
    from .config import settings
    root = Path(models_dir) if models_dir else settings.models_dir
    prov = provenance()
    engine_root = _PATH_VIEWS[0][0]            # /gguf-root/: ./models, as the engine mounts it
    out: dict[str, dict] = {}
    for tag, p in prov.items():
        sub = p.get("dir") or ""
        if tag in installed_tags or not sub or ".." in sub:
            continue
        folder = root / sub
        files = [f for f in (p.get("files") or []) if isinstance(f, str)]
        present = sum(1 for f in files if (folder / f).is_file())
        downloading = folder.is_dir() and any(folder.glob("*.download"))
        out[tag] = {"about": describe_install(tag, prov), "family": p.get("family") or "",
                    "model": p.get("model") or "", "gguf_dir": engine_root + sub,
                    "files": len(files), "present": present,
                    "complete": bool(files) and present == len(files) and not downloading}
    return out


def describe_install(install_tag: str, prov: dict[str, dict] | None = None) -> dict:
    """How to label an installed pack: its source repo when known, the slot name when not.

    `borrowed` is the case worth flagging in the UI - the pack sits in a family slot whose name
    is not its own, which is normal for a mirror and confusing without a label.
    """
    p = (prov if prov is not None else provenance()).get(install_tag) or {}
    repo = p.get("repo") or ""
    owner, _, name = repo.partition("/")
    return {
        "tag": install_tag,
        "repo": repo,
        "owner": owner,
        "title": name or install_tag,
        "model": p.get("model", ""),
        "family": p.get("family", ""),
        "borrowed": bool(p.get("borrowed")),
    }


def install_label(about: dict) -> str:
    """A person's name for an install: the repo's model name and the tier - Qwen3.8-Flash-Next-GSQ-RCO-
    abliterated-IQ3_S - or "" when the install has no recorded source (then the slot name IS its name)."""
    if not about.get("repo"):
        return ""
    title = about.get("title") or ""
    for suffix in ("-GGUF", "-gguf", "_GGUF"):
        if title.endswith(suffix):
            title = title[: -len(suffix)]
    tier = about.get("model") or ""
    return f"{title}-{tier}" if tier and not title.lower().endswith(tier.lower()) else title


_SERVED_TTL_S = 30.0
_served_cache: tuple[float, dict] | None = None


def served_labels(data_dir: str | None = None) -> dict[str, dict]:
    """{model id Strata serves: {"tag", "repo", "owner", "label"}} for installs with a recorded source.

    Strata names a model after the catalog slot it sits in (setup.py rebuilds model_name as
    <family>-<tier> on every start - it is one of its SETUP_KEYS), and a community model can only
    be installed by borrowing a slot. So SC117's abliterated IQ3_S, installed into the free Swift
    slot, is served as "swift-1.5-iq3_s" - a name for a different model. On 0.1 the hand-edited
    config kept "qwen3.8-flash-next-abliterated-iq3_s"; 0.2 rewrites it at every start. The
    install's own record of where it came from is what tells the two apart, so every place this
    app names a Strata model asks here first. Cached 30 s: the overview asks twice a second.
    """
    global _served_cache
    now = time.time()
    if data_dir is None and _served_cache and now - _served_cache[0] < _SERVED_TTL_S:
        return _served_cache[1]
    from pathlib import Path
    prov = provenance()
    out: dict[str, dict] = {}
    for tag, d in installed(data_dir).items():
        about = describe_install(tag, prov)
        label = install_label(about)
        if not label:
            continue
        try:
            served = json.loads(Path(d["config"]).read_text(encoding="utf-8-sig")).get("model_name") or ""
        except (OSError, ValueError):
            continue
        if served:
            out[served] = {"tag": tag, "repo": about["repo"], "owner": about["owner"], "label": label,
                           "borrowed": about["borrowed"]}
    if data_dir is None:
        _served_cache = (now, out)
    return out


# ---------------------------------------------------------------- whose format is it

def strata_only(filename: str) -> bool:
    """True for a GGUF only the Strata engine can read.

    GSQ-RCO is ISTA-DASLab's quantization for this engine's pack builder; llama.cpp has no
    kernels for it and cannot load the file at all. That matters beyond labelling, because
    autoconfig will otherwise size one of these like any other GGUF and write a complete,
    confident models.ini section for it - context, flash-attn, cache types, mmproj - describing
    how to run something that cannot run. A recipe that detailed is worse than no recipe: it
    reads as a tested configuration.

    Unsloth's UD-* packs are deliberately NOT included. Those are ordinary GGUF quantizations
    that llama.cpp reads perfectly well; Strata merely also knows how to build a pack from
    them, so a section for one is legitimate.
    """
    return GSQ_MARKER in (filename or "").lower()


# ---------------------------------------------------------------- tuning an installed model

# Strata has no models.ini. Its equivalent is the `args` list inside an install config, which
# setup writes and the engine reads at start - so this app owns a SMALL, named set of them the
# same way `ini` owns models.ini: single writer, re-applied, never hand-edited.
#
# Only knobs that cannot stop the engine starting are here. --kv, --max-context, --spec and
# --batch-groups all change what has to fit in VRAM, and this box reports 552 MiB free, so a
# wrong value there is a container that will not start - the failure mode this engine already
# has too many of. Those wait for a fit check that can refuse BEFORE the restart.
TUNABLES = {
    "batch": {
        "label": "Concurrent slots",
        "about": ("How many conversations decode together. Measured here 2026-10-16 on both "
                  "cards, IQ3_S, greedy, 256 tokens, agent-shaped prompts (shared prefix, "
                  "different task per caller): at 4 callers total throughput 66.6 -> 103.2 "
                  "tok/s (+55%) and the slowest wait 12.6s -> 2.7s; at 2 callers 65.6 -> 71.8 "
                  "and 4.6s -> 1.0s. The price is a single request alone: 85.6 -> 74.5 tok/s "
                  "(-13%), because the slots' sessions come out of the expert cache and "
                  "residency fell 100% -> 95%. Worth it for agents that fan out, backwards "
                  "for one chat at a time."),
        "choices": [("1", "off (one at a time)"), ("2", "2 slots"), ("4", "4 slots")],
        "metric": "batch_slots",   # the engine reports what it actually runs, not what we asked
    },
    "conversation-cache-mib": {
        "label": "Conversation cache",
        "about": ("Keeps each client's conversation so an agent resending its history does not "
                  "re-read it. Measured here 2026-10-16 with six conversations alternating: "
                  "follow-up turns 3.05s -> 0.52s to first token with 99% of the prompt "
                  "reused, first turns unchanged, and expert residency 95% either way - it "
                  "costs nothing in decode. Needs enough slots below, or it parks and evicts "
                  "without ever reading back."),
        "choices": [("0", "off"), ("4096", "4 GB"), ("8192", "8 GB"), ("16384", "16 GB")],
        "metric": "conversation_cache_mib",   # the engine reports this, so the UI shows truth
    },
    "conversation-cache-slots": {
        "label": "Parked conversations",
        "about": ("How many conversations the cache may hold, which is a separate limit from "
                  "its size and usually the binding one: a parked conversation of ~5.4k tokens "
                  "snapshots at ~320 MB, so 8 GB has room for roughly 25 but the slot count "
                  "stops it far earlier. With more live conversations than slots the cache "
                  "parks and evicts without ever being read back (the engine log says "
                  "reused_kv_bytes=0). Set it above the number of conversations an agent keeps "
                  "in flight."),
        "choices": [("4", "4"), ("8", "8"), ("16", "16")],
        "metric": "conversation_cache_slots",
    },
    "prefill": {
        "label": "Prompt chunk",
        "about": ("How much of a prompt is read per pass. Upstream measured auto:32768 reading "
                  "prompts 21-35% faster on machines with plenty of RAM (#433 #440 #834); this "
                  "one has 126 GB."),
        "choices": [("auto", "auto"), ("auto:16384", "auto, up to 16K"), ("auto:32768", "auto, up to 32K")],
        "metric": None,                        # not reported; read back from the config
    },
}


def _config_path(install_tag: str, data_dir: str | None = None) -> "Path":
    from pathlib import Path
    from . import strata as strata_engine
    root = Path(data_dir) if data_dir else strata_engine.live_data_dir()
    return strata_engine.configs_dir(root) / f"strata-{install_tag}.json"


# ---------------------------------------------------------------- 0.2: the settings live in the pin file
#
# 0.2's setup rewrites the run config's args on every start (it runs inside `strata launch`), so
# a flag written there lasts until the next restart. The documented surface is the launcher's:
# PARALLEL, and STRATA_SET for engine flags (`strata launch --set prefill=auto:32768`). Both are
# read from the pin file by entrypoint-0.2.sh on every start - the same file, and the same
# single-writer discipline, as the GPU pin and the model selection.

_ENV_OF = {"batch": "PARALLEL"}            # tunables with a launcher variable of their own


def _layout_02(data_dir: str | None) -> bool:
    from pathlib import Path
    from . import strata as strata_engine
    root = Path(data_dir) if data_dir else strata_engine.live_data_dir()
    return strata_engine.layout(root) == "0.2"


def env_settings(env_path: str) -> dict[str, str]:
    """{tunable: value} as the pin file sets it: PARALLEL, and the flags in STRATA_SET."""
    from . import strata_env
    env = strata_env.read(env_path)
    out: dict[str, str] = {}
    for tok in env.get("STRATA_SET", "").split():
        k, _, v = tok.partition("=")
        if k and v:
            out[k] = v
    for name, var in _ENV_OF.items():
        if env.get(var):
            out[name] = env[var]
    return out


def write_env_setting(env_path: str, flag: str, value: str) -> tuple[bool, str]:
    """Set one tunable in the pin file, keeping every other line (comments included) as it is."""
    from . import strata_env
    if flag in _ENV_OF:
        values = {_ENV_OF[flag]: value}
    else:
        cur = strata_env.read(env_path).get("STRATA_SET", "").split()
        values = {"STRATA_SET": " ".join([t for t in cur if t.partition("=")[0] != flag]
                                         + [f"{flag}={value}"])}
    ok, why = strata_env.update(env_path, values)
    if not ok:
        return False, why
    return True, f"{TUNABLES[flag]['label']} set to {value}; applies on the next restart"


def tuning_state(install_tag: str, metrics: dict | None = None,
                 data_dir: str | None = None) -> dict[str, str]:
    """{flag: current value} for an install, preferring what the ENGINE reports over what the
    config says. The two differ exactly between a change and the restart that applies it, and
    showing the config there would claim a setting is live when it is not."""
    out: dict[str, str] = {}
    try:
        cfg = json.loads(_config_path(install_tag, data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    args = cfg.get("args") or []
    from . import strata as strata_engine
    pinned = env_settings(str(strata_engine.ENV_PATH)) if _layout_02(data_dir) else {}
    for flag, spec in TUNABLES.items():
        val = ""
        key = spec.get("metric")
        if key and isinstance(metrics, dict):
            live = (metrics.get("engine") or {}).get(key)
            if live is not None:
                val = str(live)
        if not val:
            val = pinned.get(flag, "")
        if not val:
            tok = f"--{flag}"
            val = args[args.index(tok) + 1] if tok in args and args.index(tok) + 1 < len(args) else ""
        out[flag] = val or (spec["choices"][0][0])
    return out


def set_tunable(install_tag: str, flag: str, value: str, container: str = "strata",
                data_dir: str | None = None) -> tuple[bool, str]:
    """Write one tuning flag into an install's config, to take effect on the next start.

    THE STAGED COPY HAS TO GO, and that is not tidiness. docker-entrypoint.sh copies
    /opt/strata/strata-<tag>.json BACK OVER the config on the volume whenever the two differ -
    that is how changes made during a run are persisted. So a config edited here while a staged
    copy exists is silently REVERTED on the next start, by a mechanism that looks like it is
    protecting data. Removing the staged copy makes the next start re-stage from what we wrote.
    """
    if flag not in TUNABLES:
        return False, f"not a tunable: {flag}"
    if value not in {v for v, _ in TUNABLES[flag]["choices"]}:
        return False, f"not an allowed value for {flag}: {value!r}"
    if _layout_02(data_dir):
        from . import strata as strata_engine
        return write_env_setting(str(strata_engine.ENV_PATH), flag, value)

    p = _config_path(install_tag, data_dir)
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return False, f"cannot read {p.name}: {e}"

    args = list(cfg.get("args") or [])
    tok = f"--{flag}"
    if tok in args:
        i = args.index(tok)
        if i + 1 < len(args):
            args[i + 1] = value
        else:
            args.append(value)
    else:
        args += [tok, value]
    cfg["args"] = args
    try:
        p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    except OSError as e:
        return False, f"cannot write {p.name}: {e}"

    # Remember what we asked for, so a setup pass that regenerates args can be detected - the
    # same reason the vision block keeps getting lost.
    from . import db
    want = json.loads(db.get_setting("strata.tuning", "") or "{}")
    want.setdefault(install_tag, {})[flag] = value
    db.set_setting("strata.tuning", json.dumps(want))

    _drop_staged(install_tag, container)
    return True, f"{TUNABLES[flag]['label']} set to {value} — applies on the next restart"


def _drop_staged(install_tag: str, container: str) -> None:
    """Remove the engine container's staged copy of this config (see set_tunable)."""
    from .utils import docker_client, timed_shell
    cli = docker_client()
    if cli is None:
        return
    try:
        c = cli.containers.get(container)
        if c.status == "running":
            c.exec_run(timed_shell(f"rm -f /opt/strata/strata-{install_tag}.json"), demux=False)
    except Exception:  # noqa: BLE001 - a stopped engine has no staged copy to drop
        pass
