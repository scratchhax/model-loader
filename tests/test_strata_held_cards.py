"""strata_held_cards: a parked Strata holds no card.

On 2026-12-04 Strata sat parked (container up, /health loaded:false) while llama held both R9700s.
strata_held_cards still returned Strata's pinned cards, so fit._fit_card_vram zeroed both and
autoconfig said Qwen4-35B-A3B "doesn't fit on any configured backend", which left a section with
no ctx and ngl 999 that OOMed mid-reply.
"""
from __future__ import annotations

from types import SimpleNamespace

from app.services import stratactl


class _Client:
    def __init__(self, names):
        self._names = names

    class _Containers:
        def __init__(self, names):
            self._names = names

        def list(self, filters=None):
            return [SimpleNamespace(name=n) for n in self._names]

    @property
    def containers(self):
        return self._Containers(self._names)


def _setup(monkeypatch, loaded, pin="0,1", names=("strata",)):
    monkeypatch.setattr(stratactl, "_docker_client", lambda: _Client(list(names)))
    monkeypatch.setattr(stratactl, "strata_loaded", lambda name: loaded)
    monkeypatch.setattr(stratactl.strata_engine, "read_pin", lambda: pin)


def test_parked_strata_holds_no_card(monkeypatch):
    _setup(monkeypatch, loaded=False)
    assert stratactl.strata_held_cards() == ()


def test_loaded_strata_holds_its_pin(monkeypatch):
    _setup(monkeypatch, loaded=True)
    assert stratactl.strata_held_cards() == (0, 1)


def test_no_answer_keeps_the_conservative_pin(monkeypatch):
    # mid-start or not answering: assume it holds what it is pinned to
    _setup(monkeypatch, loaded=None, pin="1")
    assert stratactl.strata_held_cards() == (1,)


def test_no_strata_container(monkeypatch):
    _setup(monkeypatch, loaded=True, names=())
    assert stratactl.strata_held_cards() == ()
