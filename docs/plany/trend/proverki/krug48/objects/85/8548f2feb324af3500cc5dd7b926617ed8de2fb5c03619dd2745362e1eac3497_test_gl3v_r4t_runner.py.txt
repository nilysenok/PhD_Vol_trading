"""Р3-TST4: общий раннер циклов 4, 5, 3B1 (`t1c4.c4_runner`) — регистрация до расчёта, кэш по ключу, отказ перезаписи ряда, запись результата.
Реестр, ряды и карточка — в tmp (боевые не читаются и не пишутся); мутанты — копии раннера в scratchpad."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr as real_reestr
from models_v2.gl3v.t1c4 import c4_runner as R
from tests.test_gl3v_r4t_util import mutant

RUNNER = "models_v2/gl3v/t1c4/c4_runner.py"


def frame(shift: float = 0.0) -> pd.DataFrame:
    d = pd.bdate_range("2018-01-02", periods=40)
    rng = np.random.default_rng(1)
    rows = [pd.DataFrame({"date": d, "ticker": t, "step": 2018, "t_plus": d + pd.Timedelta(days=1), "y": np.exp(rng.normal(size=40)) + shift,
                          "lnf": 0.0, "f": 1.0}) for t in ("A", "B")]
    return pd.concat(rows, ignore_index=True)


class World:
    def __init__(self, tmp_path):
        self.reg_path = tmp_path / "REESTR.csv"
        self.calls, self.code, self.frame = 0, "code1", frame()
        card = tmp_path / "CARD.md"
        card.write_text("карточка")
        self.dir = tmp_path
        w = self
        self.eng = types.SimpleNamespace(code_sha=lambda: w.code, params_sha=lambda sfx, scope: f"p-{sfx}-{scope}", data_sha=lambda: "d1",
                                         forecast=self.forecast)
        self.cyc = R.Cycle("9", card, self.eng, "T1-X-", lambda sfx: [None], "")

    def forecast(self, sfx, h, scope, draw):
        self.calls += 1
        return self.frame.copy()

    def patch(self, mod, monkeypatch):
        p = self.reg_path
        shim = types.SimpleNamespace(register=lambda *a, **k: real_reestr.register(*a, path=p, **k), record=lambda *a, **k: real_reestr.record(*a, path=p, **k),
                                     read=lambda: real_reestr.read(p), RegistryError=real_reestr.RegistryError)
        monkeypatch.setattr(mod, "reestr", shim)
        monkeypatch.setattr(mod, "engine", types.SimpleNamespace(OUT=self.dir, for_eval=R.engine.for_eval))


@pytest.fixture
def w(tmp_path, monkeypatch):
    x = World(tmp_path)
    x.patch(R, monkeypatch)
    return x


def test_unregistered_pair_refused_before_any_forecast(w):
    with pytest.raises(RuntimeError, match="не зарегистрирована"):
        R.run(w.cyc, "H1", 22, "dev")
    assert w.calls == 0 and not list(w.dir.glob("*.parquet"))


def test_register_then_run_writes_series_key_and_result_and_second_call_is_cached(w):
    assert R.register(w.cyc, "H1", 22, "dev", "select") is True and R.register(w.cyc, "H1", 22, "dev", "select") is False  # дубль — не ошибка, строки нет
    R.run(w.cyc, "H1", 22, "dev")
    R.run(w.cyc, "H1", 22, "dev")
    kinds = [(r["kind"], r["id"]) for r in real_reestr.read(w.reg_path)]
    assert kinds == [("reg", "T1-X-H1"), ("res", "T1-X-H1")] and w.calls == 1
    assert (w.dir / "T1-X-H1_h22.parquet").exists() and (w.dir / "T1-X-H1_h22.key").exists()


def test_registered_row_is_per_pair_h_and_cycle(w):
    R.register(w.cyc, "H1", 22, "dev", "select")
    with pytest.raises(RuntimeError):
        R.run(w.cyc, "H1", 5, "dev")  # другой h
    with pytest.raises(RuntimeError):
        R.run(w.cyc, "H2", 22, "dev")  # другой id


def test_changed_code_with_other_content_does_not_overwrite_closed_series(w):
    R.register(w.cyc, "H1", 22, "dev", "select")
    R.run(w.cyc, "H1", 22, "dev")
    p = w.dir / "T1-X-H1_h22.parquet"
    before = p.read_bytes()
    w.code, w.frame = "code2", frame(shift=0.5)
    with pytest.raises(RuntimeError, match="не перезаписываются"):
        R.run(w.cyc, "H1", 22, "dev")
    assert p.read_bytes() == before and (w.dir / "T1-X-H1_h22.key").read_text() != ""


def test_changed_code_same_content_only_updates_key(w):
    R.register(w.cyc, "H1", 22, "dev", "select")
    R.run(w.cyc, "H1", 22, "dev")
    k1 = (w.dir / "T1-X-H1_h22.key").read_text()
    w.code = "code2"
    R.run(w.cyc, "H1", 22, "dev")
    assert (w.dir / "T1-X-H1_h22.key").read_text() != k1 and w.calls == 2


@pytest.mark.parametrize("field", ["code", "params", "data", "card", "scope", "h"])
def test_cache_key_covers_every_input(w, field):
    """Д5: подмена любого входа при том же ключе обязана менять ключ."""
    base = R.key_of(w.cyc, "H1", 22, "dev", None)
    if field == "code":
        w.code = "other"
    elif field == "params":
        w.eng.params_sha = lambda sfx, scope: "other"
    elif field == "data":
        w.eng.data_sha = lambda: "other"
    elif field == "card":
        w.cyc.card.write_text("другая карточка")
    assert R.key_of(w.cyc, "H1", 5 if field == "h" else 22, "full" if field == "scope" else "dev", None) != base
    assert R.key_of(w.cyc, "H1", 22, "dev", 3) != R.key_of(w.cyc, "H1", 22, "dev", 4)  # реализация контроля


def test_missing_card_refuses_register_and_run(w):
    w.cyc.card.unlink()
    with pytest.raises(RuntimeError, match="нет карточки"):
        R.register(w.cyc, "H1", 22, "dev", "select")
    assert not w.reg_path.exists()


def test_control_runs_all_draws_and_records_mean(w):
    w.cyc = R.Cycle("9", w.cyc.card, w.eng, "T1-X-", lambda sfx: list(range(3)), "seed=1")
    R.register(w.cyc, "C1", 22, "dev", "control")
    note = [r for r in real_reestr.read(w.reg_path)][0]["note"]
    assert "seed=1" in note and "role=control" in note
    R.run(w.cyc, "C1", 22, "dev")
    assert w.calls == 3 and len(list(w.dir.glob("T1-X-C1_d0*_h22.parquet"))) == 3


def test_real_engines_params_sha_distinguishes_every_item_and_scope():
    """Д5 на реальных циклах: два id или две области с общим params_sha сводились бы в один ключ кэша."""
    from models_v2.gl3v.t1c3b import ad_engine
    from models_v2.gl3v.t1c4 import c4_engine, c4_spec
    from models_v2.gl3v.t1c5 import c5_engine, c5_spec
    for eng, items in ((c4_engine, c4_spec.ITEMS), (c5_engine, c5_spec.ITEMS), (ad_engine, ad_engine.ITEMS)):
        shas = {eng.params_sha(s, sc) for s in items for sc in ("dev", "full")}
        assert len(shas) == 2 * len(items), eng.__name__


def mut(tag, old, new, monkeypatch, w):
    m = mutant(RUNNER, tag, (old, new))
    w.patch(m, monkeypatch)
    return m


def test_mutant_unregistered_run_allowed_is_caught(w, monkeypatch):
    m = mut("no_reg_check", "if not is_registered(c, c.pfx + sfx, h):", "if False:", monkeypatch, w)
    m.run(w.cyc, "H1", 22, "dev")  # мутант считает без регистрации — честный код отказал бы (тест выше)
    assert w.calls == 1, "мутант должен считать без регистрации: это и есть различие"
    w.calls = 0
    with pytest.raises(RuntimeError):
        R.run(w.cyc, "H1", 22, "dev")
    assert w.calls == 0


def test_mutant_overwrite_allowed_is_caught(w, monkeypatch):
    R.register(w.cyc, "H1", 22, "dev", "select")
    m = mut("overwrite", "if not pd.read_parquet(buf).equals(old):", "if False:", monkeypatch, w)
    R.run(w.cyc, "H1", 22, "dev")
    p = w.dir / "T1-X-H1_h22.parquet"
    before = p.read_bytes()
    w.code, w.frame = "code2", frame(shift=0.5)
    m.run(w.cyc, "H1", 22, "dev")  # мутант молча принимает другой ряд вместо отказа
    assert pd.read_parquet(p).equals(frame()), "мутант не перезаписывает файл, но ключ подменён — ряд и ключ расходятся"
    assert p.read_bytes() == before
    assert (w.dir / "T1-X-H1_h22.key").read_text() == R.key_of(w.cyc, "H1", 22, "dev", None), "мутант записал ключ нового кода к старому ряду"
    with pytest.raises(RuntimeError):
        w.frame, w.code = frame(shift=0.7), "code3"
        (w.dir / "T1-X-H1_h22.key").write_text("stale")
        R.run(w.cyc, "H1", 22, "dev")
