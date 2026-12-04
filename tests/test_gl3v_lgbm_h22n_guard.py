"""Лист В10-H22M5: защита окна dev — фильтр даты при чтении parquet (мутант «фильтр после загрузки» ловится), отказы на запрещённые пути, на пары с t⁺ после 31.12.2021,
на ряд члена с датой после отсечки, CLI-отказы без записи, `--check-cards` и список входов боевых таблиц (если они есть). Мутанты печатают MUTANT-CAUGHT.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import pytest

from models_v2.gl3v.lgbm_h22n import __main__ as cli, outputs, panel, store
from models_v2.gl3v.lgbm_h22n import members as M


def write_parquet(root, rel: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    d = pd.date_range("2021-12-20", "2022-01-12", freq="D")
    pd.DataFrame({"date": d, "ticker": "AFLT", "rv": np.arange(len(d)) + 1.0}).to_parquet(p, index=False)


class Spy:
    """Обёртка набора pyarrow: запоминает аргументы to_table."""
    calls: list = []

    def __init__(self, d):
        self.d = d

    def to_table(self, **kw):
        Spy.calls.append(kw)
        return self.d.to_table(**kw)


def test_read_filters_dates_at_read_not_after(tmp_path, monkeypatch):
    write_parquet(tmp_path, "moex_volatility/data/features/features_all.parquet")
    real, Spy.calls = pads.dataset, []
    monkeypatch.setattr(panel.ds, "dataset", lambda p: Spy(real(p)))
    t = panel.read_filtered(tmp_path, panel.DISS_REL, ["date", "ticker", "rv"], [])
    assert t["date"].max() == pd.Timestamp("2021-12-31") and len(t) == 12
    assert Spy.calls and Spy.calls[0].get("filter") is not None, "фильтр даты не передан в чтение"
    # мутант: читать всё и резать после загрузки — нет фильтра при чтении
    class Late(Spy):
        def to_table(self, **kw):
            Spy.calls.append({k: v for k, v in kw.items() if k != "filter"})
            return self.d.to_table(**{k: v for k, v in kw.items() if k != "filter"})
    Spy.calls = []
    monkeypatch.setattr(panel.ds, "dataset", lambda p: Late(real(p)))
    with pytest.raises(SystemExit):  # в память попали строки 2022 — защита отказывает
        panel.read_filtered(tmp_path, panel.DISS_REL, ["date", "ticker", "rv"], [])
    assert Spy.calls[0].get("filter") is None
    print("MUTANT-CAUGHT: фильтр после загрузки")


def test_forbidden_inputs_and_missing_input_are_refused(tmp_path):
    write_parquet(tmp_path, "data/fwd/x.parquet")
    for rel in ("data/fwd/x.parquet", "data/regen/gl3v/T3/T3c3.NOES.full.h22.s42.parquet", "data/regen/OTL_x.parquet", "nofile.parquet"):
        with pytest.raises(SystemExit):
            panel.read_filtered(tmp_path, rel, ["date"], [])


def test_pairs_with_target_after_cut_or_without_target_are_refused():
    ok = pd.DataFrame({"date": pd.to_datetime(["2021-11-01"]), "tp": pd.to_datetime(["2021-12-01"])})
    panel.guard(ok)
    for bad in (ok.assign(tp=pd.to_datetime(["2022-01-10"])), ok.assign(tp=pd.NaT), ok.assign(date=pd.to_datetime(["2022-01-10"]))):
        with pytest.raises(SystemExit):
            panel.guard(bad)


def test_member_series_with_date_after_cut_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(store.panel, "data_sha", lambda r: "x" * 64)
    monkeypatch.setattr(M, "YEARS", (2021,))
    for s in M.SEEDS:
        meta = {"member": "H30", "seed": s, "year": 2021, "n_models": 1, "n_trees": [1], "n_fit": 1, "n_test": 1, "max_tp_fit": "2019-12-30", "n_nonfinite": 0, "wall_s": 0.0, "lightgbm": "t", "n_jobs": 1}
        fr = pd.DataFrame({"date": [pd.Timestamp("2022-01-10")], "ticker": ["AFLT"], "rv": [1.0], "f": [1.0]})
        store.save({"test": fr, "meta": meta}, store.key_of("H30", s, 2021, "x" * 64), "x" * 64, store.code_sha(), tmp_path)
    with pytest.raises(SystemExit):
        store.load_member("H30", tmp_path, tmp_path)


def test_cli_refusals_do_not_write(tmp_path, capsys):
    before = sorted(store.OUT.glob("*")) if store.OUT.exists() else []
    for a in (["--full"], ["--data-root", str(tmp_path), "--bogus"], ["--data-root", str(tmp_path)], ["--fit", "F3k", "--data-root", str(tmp_path)], ["--nest", "--table", "--data-root", str(tmp_path)], ["--table"]):
        assert cli.main(a) == 2, a
    assert (sorted(store.OUT.glob("*")) if store.OUT.exists() else []) == before


def test_cards_registered_and_unchanged():
    assert outputs.cards_ok() == []


def test_cards_check_catches_edited_card(tmp_path):
    for n in ("H22-29", "H22-30", "H22-31", "H22-29_ADD1"):
        (tmp_path / f"{n}.md").write_text((outputs.CARDS_DIR / f"{n}.md").read_text())
    (tmp_path / "H22-30.md").write_text((tmp_path / "H22-30.md").read_text() + "\nправка после регистрации\n")
    bad = outputs.cards_ok(outputs.CARDS_DIR / "REGISTR.md", tmp_path)
    assert any("H22-30" in b for b in bad) and not any("H22-31" in b for b in bad)
    print("MUTANT-CAUGHT: карточка правлена после регистрации")


def test_recorded_inputs_have_no_banned_names():
    p = outputs.DOC / "H22N_READ.csv"
    if not p.exists():
        pytest.skip("таблицы ещё не записаны")
    files = pd.read_csv(p)["file"]
    assert len(files) > 0 and not files.str.contains("|".join(outputs.BANNED[:12])).any()
    assert not files.str.contains("full|fwd|OTL|ZHURNAL|vorota|itog|srav|t19|H22KF|div|K1", regex=True).any()
