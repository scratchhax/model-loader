"""Which vision projector POST /download and /download/multi queue beside a model.

Repos ship one projector in several precisions; only one is ever used (autoconfig._find_mmproj
takes the smallest in the model's folder, first by name on a tie). Both download paths used to
queue every mmproj in the repo, up to four: Qwen4-35B-A3B's Q8 pulled BF16, F16 and F32
(3.6 GB) to use the 0.9 GB F16.
"""
from __future__ import annotations

import asyncio

from app import hf
from app.routers import downloads

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
BASE = "Qwen4-35B-A3B-Q8_0.gguf"
SHARDS = [
    hf.HfFile(path="Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", size=38232743776,
              quant="Q8_0", shard_base=BASE, shard_index=1, shard_total=2),
    hf.HfFile(path="Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", size=21760487616,
              quant="Q8_0", shard_base=BASE, shard_index=2, shard_total=2),
]
PROJ = [  # the repo's real sizes: F16 is the smallest by 3.5 MB
    hf.HfFile(path="mmproj-BF16.gguf", size=902822144, quant=None, shard_base="mmproj-BF16", shard_index=None, shard_total=None),
    hf.HfFile(path="mmproj-F16.gguf", size=899283200, quant=None, shard_base="mmproj-F16", shard_index=None, shard_total=None),
    hf.HfFile(path="mmproj-F32.gguf", size=1786304768, quant=None, shard_base="mmproj-F32", shard_index=None, shard_total=None),
]
SINGLE = hf.HfFile(path="Qwen4-35B-A3B-Q4_K_M.gguf", size=21000000000, quant="Q4_K_M",
                   shard_base="Qwen4-35B-A3B-Q4_K_M", shard_index=None, shard_total=None)


def _stub(monkeypatch, files):
    queued: list[str] = []

    async def detail(rid, revision="main"):
        return hf.HfRepoDetail(id=rid, files=files, readme_snippet=None)

    async def not_foreign(rid, path):
        return ""

    monkeypatch.setattr(hf, "repo_detail", detail)
    monkeypatch.setattr(downloads, "_foreign_repo", not_foreign)
    monkeypatch.setattr(downloads.manager, "enqueue",
                        lambda repo_id, hf_path, filename, total_bytes: queued.append(hf_path))
    return queued


def test_multi_shard_queues_only_the_projector_autoconfig_uses(monkeypatch):
    queued = _stub(monkeypatch, SHARDS + PROJ)
    asyncio.run(downloads.download_multi(repo_id=REPO, shard_base=BASE))
    assert [q for q in queued if "mmproj" in q] == ["mmproj-F16.gguf"]
    assert sum("Q8_0-0000" in q for q in queued) == 2


def test_single_file_queues_only_the_projector_autoconfig_uses(monkeypatch):
    queued = _stub(monkeypatch, [SINGLE] + PROJ)
    asyncio.run(downloads.download_single(repo_id=REPO, path=SINGLE.path, size=SINGLE.size))
    assert [q for q in queued if "mmproj" in q] == ["mmproj-F16.gguf"]


def test_tie_breaks_by_name_like_autoconfig():
    a = hf.HfFile(path="mmproj-F16.gguf", size=100, quant=None, shard_base="", shard_index=None, shard_total=None)
    b = hf.HfFile(path="mmproj-BF16.gguf", size=100, quant=None, shard_base="", shard_index=None, shard_total=None)
    assert downloads._mmproj_companion([a, b]).path == "mmproj-BF16.gguf"


def test_unknown_size_never_beats_a_known_one():
    a = hf.HfFile(path="mmproj-A.gguf", size=0, quant=None, shard_base="", shard_index=None, shard_total=None)
    b = hf.HfFile(path="mmproj-B.gguf", size=500, quant=None, shard_base="", shard_index=None, shard_total=None)
    assert downloads._mmproj_companion([a, b]).path == "mmproj-B.gguf"


def test_no_projector_queues_none(monkeypatch):
    queued = _stub(monkeypatch, SHARDS)
    asyncio.run(downloads.download_multi(repo_id=REPO, shard_base=BASE))
    assert not [q for q in queued if "mmproj" in q]
