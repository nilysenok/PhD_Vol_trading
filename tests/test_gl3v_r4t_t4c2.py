"""Р3-TST4: гибрид, цикл 2 (`t4c2`: blend, chan, reg) на момент 27.11 (автор параллельно дописывает ступени — тесты привязаны только к опубликованному).
Границы: MIN_POOL, DEV_END, неизменность кода регистрации; мутанты — копии модулей в scratchpad."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import spec as kspec
from models_v2.gl3v.t4c2 import blend, chan, reg
from tests.test_gl3v_r4t_util import mutant


def test_month_weights_boundary_min_pool(monkeypatch):
    """n_sessions < MIN_POOL → равные; ровно MIN_POOL → обучение. Мутант `<=` сдвигает границу на сессию."""
    sentinel = np.array([0.7, 0.2, 0.1])
    monkeypatch.setattr(blend.F, "fit_simplex", lambda y, L: sentinel)
    y, L = np.ones(5), np.zeros((5, 3))
    assert np.allclose(blend.month_weights(y, L, blend.MIN_POOL - 1, "fit"), 1 / 3)
    assert blend.month_weights(y, L, blend.MIN_POOL, "fit") is sentinel
    assert np.allclose(blend.month_weights(y, L, blend.MIN_POOL * 5, "equal"), 1 / 3), "equal — всегда равные"
    m = mutant("models_v2/gl3v/t4c2/blend.py", "le", ("n_sessions < MIN_POOL", "n_sessions <= MIN_POOL"))
    monkeypatch.setattr(m.F, "fit_simplex", lambda y, L: sentinel)
    assert np.allclose(m.month_weights(y, L, m.MIN_POOL, "fit"), 1 / 3) and not np.allclose(m.month_weights(y, L, m.MIN_POOL, "fit"), sentinel)


def test_sessions_counts_unique_dates_not_rows():
    fr = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-02"] * 3), "ticker": list("ABCABC")})
    assert blend.sessions(fr, np.arange(6)) == 2


def test_mix_is_linear_in_ln_and_rejects_nan_weights():
    L = np.log(np.array([[1.0, 4.0], [2.0, 8.0]]))
    assert np.allclose(np.exp(blend.mix(L, [0.5, 0.5])), [2.0, 4.0])  # геометрический пул
    with pytest.raises(ValueError):
        blend.mix(L, [0.5, 0.6])
    with pytest.raises(ValueError):
        blend.mix(L, [1.2, -0.2])


def test_reg_code_sha_excludes_ids_list_but_params_sha_binds_card(monkeypatch, tmp_path):
    """reg.py (перечень id) вне code_sha — подмена списка ступеней без правки карточки не меняет ни code_sha, ни params_sha: защита — тест «карточка перечисляет каждый id»."""
    assert "reg.py" not in reg.CODE_FILES and len(reg.ids()) == len(set(reg.ids())) == 25 and all(i.startswith("T4C2.") for i in reg.ids())
    card, man = tmp_path / "card.md", tmp_path / "m.json"
    card.write_text("A")
    man.write_text("{}")
    monkeypatch.setattr(reg, "CARD", card)
    a = reg.params_sha(man)
    card.write_text("B")
    assert reg.params_sha(man) != a
    man.write_text('{"x": 1}')
    assert reg.params_sha(man) not in (a,)


def test_reg_params_sha_refuses_without_card_or_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(reg, "CARD", tmp_path / "нет.md")
    with pytest.raises(chan.NotFrozen):
        reg.params_sha(tmp_path / "m.json")


def write_channel(path, tp_last: str, kal="KL1", date_last="2021-12-30"):
    d = pd.bdate_range("2021-12-20", date_last)
    df = pd.DataFrame({"date": d, "ticker": "AAA", "rv": 1.0, "tp": list(d[1:]) + [pd.Timestamp(tp_last)], "f_s42": 1.5, "f_s43": 2.0})
    df.attrs["kal"] = kal
    df.to_parquet(path)


@pytest.fixture
def one_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(kspec, "KAL_DATA", tmp_path)
    ch = chan.Chan("H", "M", "KL1", 5)
    return ch, ch.path


def test_read_channel_dev_end_boundary_is_inclusive_on_dates_and_targets(one_channel):
    ch, p = one_channel
    write_channel(p, "2021-12-31")  # t⁺ ровно 31.12.2021 — ещё dev
    d = chan.read_channel(ch)
    assert len(d) == len(pd.bdate_range("2021-12-20", "2021-12-30")) and np.allclose(d["lf"], (np.log(1.5) + np.log(2.0)) / 2) and np.allclose(d["lf0"], np.log(1.5))
    write_channel(p, "2022-01-03")
    with pytest.raises(chan.SpecMismatch, match="выход за dev"):
        chan.read_channel(ch)
    write_channel(p, "2021-12-31", date_last="2022-01-04")
    with pytest.raises(chan.SpecMismatch, match="выход за dev"):
        chan.read_channel(ch)


def test_read_channel_requires_calibration_label_and_mutant_dev_end_is_caught(one_channel):
    ch, p = one_channel
    write_channel(p, "2021-12-31", kal="KL0")
    with pytest.raises(chan.SpecMismatch, match="метка калибровки"):
        chan.read_channel(ch)
    m = mutant("models_v2/gl3v/t4c2/chan.py", "dev_end", ("DEV_END = pd.Timestamp(\"2021-12-31\")", "DEV_END = pd.Timestamp(\"2022-12-31\")"))
    write_channel(p, "2022-01-03")
    assert len(m.read_channel(chan.Chan("H", "M", "KL1", 5))) > 0, "мутант с границей 2022 пускает данные ≥ 2022"
    with pytest.raises(chan.SpecMismatch):
        chan.read_channel(ch)
