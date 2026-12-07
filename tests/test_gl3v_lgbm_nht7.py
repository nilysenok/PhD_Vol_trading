"""В32-T19G: выбор вида h5 по 2017–2018 общего ряда. Синтетика; сеть и настоящие данные не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq
from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_nht5 import __main__ as cli5, spec as S5
from models_v2.gl3v.lgbm_nht7 import sel, spec

SEEDS = spec.SEEDS
DEC_ROW = pd.Timestamp("2018-12-28")  # цель 2019-01-04
ROW_2019 = pd.Timestamp("2019-01-03")
POISON_G = 1e-6


def frame(factor: float, poison: bool = True) -> pd.DataFrame:
    """17 бумаг × даты 2017–2018: прогноз = factor·rv. С poison — строка декабря 2018 с целью 2019 и строка 2019 года (прогноз-яд)."""
    dates = list(pd.bdate_range("2017-03-01", periods=30)) + list(pd.bdate_range("2018-03-01", periods=30))
    rows = [(d, t, 1.0 + 0.1 * i, d + pd.Timedelta(days=7)) for d in dates for i, t in enumerate(TICKERS)]
    if poison:
        rows += [(d, t, 1.0 + 0.1 * i, d + pd.Timedelta(days=7)) for d in (DEC_ROW, ROW_2019) for i, t in enumerate(TICKERS)]
    d = pd.DataFrame(rows, columns=["date", "ticker", "rv", "tp"])
    g = d["rv"] * factor
    if poison:
        g = g.where(d["date"] < DEC_ROW, POISON_G)
    for s in SEEDS:
        d[f"G_s{s}"] = g
    return d


@pytest.fixture
def files(tmp_path, monkeypatch):
    paths = {}
    for m, k in (("N", 1.0), ("P", 4.0), ("O", 4.0), ("PO", 4.0)):
        paths[m] = tmp_path / f"{m}.parquet"
        frame(k).to_parquet(paths[m])
    monkeypatch.setattr(spec, "PATHS", paths)
    return paths


def q(r: float, f: float) -> float:
    return float(evalq.qlike(np.array([r]), np.array([f]))[0])


def test_known_answer(files):
    """N: прогноз = факт (потеря 0), остальные — 4·факт; смесь двух в ln — 2·факт, всех четырёх — 4^(3/4)."""
    rows = {r["cand"]: r for r in sel.eval_candidates(sel.load_members(True))}
    assert len(rows) == 14 and {r["rows"] for r in rows.values()} == {17 * 60}
    assert rows["P"]["m17"] == pytest.approx(q(1.0, 4.0), abs=1e-12)
    assert rows["N+P"]["m17"] == pytest.approx(q(1.0, 2.0), abs=1e-12)
    assert rows["N+P+O+PO"]["m17"] == pytest.approx(q(1.0, 4.0 ** 0.75), abs=1e-12)
    assert rows["N+P"]["y2017"] == pytest.approx(q(1.0, 2.0), abs=1e-12)
    pick = sel.select({n: r["m17"] for n, r in rows.items()})
    assert pick == "N+P"  # ничья N+P / N+O / N+PO — первый по списку


def test_rows_2019_and_late_december_not_read(files):
    d = sel.read_member(files["N"])
    assert d["date"].max() < spec.DATE_LT and d["tp"].max() <= spec.TP_LE
    assert len(d) == 17 * 60  # ни декабрь 2018 с целью 2019, ни 2019 год
    sel.check_window(d)
    clean = sel.eval_candidates({m: sel.frames_of(sel.read_member(p)) for m, p in files.items()})
    assert all(np.isfinite(r["m17"]) and r["m17"] < 1.0 for r in clean)  # яд (G=1e-6) дал бы огромную потерю


def test_mutant_row_2019_in_selection_is_caught(files, monkeypatch):
    base = sel.read_member(files["N"])
    with monkeypatch.context() as mp:  # мутант: окно чтения сдвинуто за 2019 год
        mp.setattr(spec, "DATE_LT", pd.Timestamp("2020-01-01"))
        mp.setattr(spec, "TP_LE", pd.Timestamp("2020-06-30"))
        with pytest.raises(sel.WindowError):  # предохранитель предиката чтения ловит строку 2019 года
            sel.read_member(files["N"])
        leaked = pd.read_parquet(files["N"], filters=[("date", "<", spec.DATE_LT)])
    assert len(leaked) == len(base) + 34 and (leaked["date"] >= pd.Timestamp("2019-01-01")).any()
    with pytest.raises(sel.WindowError):  # настоящий предикат такой кадр отвергает
        sel.check_window(leaked)


def test_mutant_late_december_row_is_caught(files, monkeypatch):
    base = sel.read_member(files["N"])
    only_date = sel.read_member(files["N"], tp_cond=False)  # мутант: условие на цель снято
    assert len(only_date) == len(base) + 17 and (only_date["tp"] > spec.TP_LE).any()
    with pytest.raises(sel.WindowError):
        sel.check_window(only_date)
    # сам расчёт отказывает на таком кадре до счёта
    with pytest.raises(sel.WindowError):
        sel.eval_candidates({m: sel.frames_of(sel.read_member(p, tp_cond=False)) for m, p in files.items()})


def test_tie_rule_fewer_members():
    names = [c.name for c in spec.candidates()]
    sc = {n: 0.40 for n in names}
    sc["P+O+PO"] = 0.3500
    sc["O"] = 0.35034  # в пределах 0,1 % от наименьшей — меньше членов
    assert sel.select(sc) == "O"
    sc["O"] = 0.3510  # разность 0,29 % — не ничья
    assert sel.select(sc) == "P+O+PO"
    with pytest.raises(ValueError):
        sel.select({"P": 0.3})


def test_names_accepted_by_nht5_parser():
    names = [c.name for c in spec.candidates()]
    assert len(names) == len(set(names)) == 14 and "N" not in names and not any(n.endswith("_S") for n in names)
    for n in names:
        assert S5.by_name(n).name == n and spec.parse(n).name == n
        a = cli5.parser().parse_args(["--t19", "--cand", n, "--dry"])
        assert a.cand == n and S5.gate_id(n) == f"H5-T2.{n}.t19"
    for bad in ("N", "N+P_S", "X"):
        with pytest.raises(KeyError):
            spec.parse(bad)
