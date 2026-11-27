"""Р3-KAL3 (толкование (37)): калибровка простой версии выбирается правилом (24) на самом ряде, а не переносится с точной.

Известный ответ — выбор по таблице dev самого ряда; мутанты — копии `tables3.py` / `spec3.py` в `scratchpad/gl3v/R3KAL3/`:
«перенос КЛ с точной», алиас без равенства файлов, регистрация после счёта, 16 бумаг. Тест в сеть не ходит.
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import calc, evalu, spec
from models_v2.gl3v.kal.k3 import report3, spec3, tables3

MUT = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3KAL3")


def _mutant(src: Path, old: str, new: str, name: str):
    """Копия модуля с одной подмешанной ошибкой (в scratchpad); возвращает загруженный модуль пакета `k3`."""
    text = src.read_text(encoding="utf-8")
    assert old in text
    MUT.mkdir(parents=True, exist_ok=True)
    p = MUT / f"{name}.py"
    p.write_text(text.replace(old, new), encoding="utf-8")
    s = importlib.util.spec_from_file_location(f"models_v2.gl3v.kal.k3.{name}", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _frame(n: int = 80) -> pd.DataFrame:
    d = pd.date_range("2017-01-02", periods=n, freq="D")
    return pd.DataFrame({"date": d, "ticker": "A", "rv": np.exp(np.linspace(-1, 1, n)), "f": np.ones(n), "tp": d + pd.Timedelta(days=3)})


# результаты «dev» по вариантам, заданные таблицей: КЛ1 принята и проще; КЛ4 лучше всего, но не больше чем на 0,5 %
DEV = {"KL1": (0.3800, 5.00), "KL2": (0.3801, 4.98), "KL3": (0.3802, 4.96), "KL4": (0.3790, 5.25), "KL6": (0.4500, -9.0), "KL6b": (0.3990, 0.3)}


def _fake(monkeypatch, mod=tables3):
    """Подмена оценки: `pair_L` возвращает имя варианта, `check` — строку из таблицы `DEV` (правило выбора — настоящее)."""
    monkeypatch.setattr(evalu, "pair_L", lambda base, alt: alt[0].attrs["kal"])

    def check(L, h, w):
        m17, rel = DEV[L]
        return {"M17": m17, "M17_KL0": 0.40, "rel_pct": rel, "years_better": 4 if rel > 0 else 0, "dm_p1": 0.02 if rel > 0 else 0.99}
    monkeypatch.setattr(evalu, "check", check)
    return mod


def test_selection_is_by_rule_on_own_series_not_carried(monkeypatch):
    _fake(monkeypatch)
    c = spec3.CELLS3[1]  # LGBU5: перенесена КЛ4, по правилу — КЛ1
    rows, pick, _, _ = tables3.build_cell(c.model, c, [_frame()])
    assert spec3.CARRIED[c.model] == "KL4" and pick == "KL1"
    assert [r["variant"] for r in rows if r["selected"]] == ["KL1"] and {r["variant"] for r in rows if r["accepted"]} == {"KL1", "KL2", "KL3", "KL4"}


def test_mutation_carried_kl_from_exact_series_is_caught(monkeypatch):
    _fake(monkeypatch)
    m = _mutant(Path(tables3.__file__), "pick = select(rows)", "pick = spec3.CARRIED[model]", "tables3_mut_carried")
    c = spec3.CELLS3[1]
    _, pick, _, _ = m.build_cell(c.model, c, [_frame()])
    assert pick == "KL4" != "KL1"  # мутант переносит КЛ4 — тест выбора выше на нём падает


def test_xgbh_rule_picks_other_than_given_kl2(monkeypatch):
    """T2H.Kv: КЛ2 задана листом; при таблице, где КЛ1 проще и не хуже допуска, правило выбирает КЛ1 (VERIFY_R3_SIMP п. 1)."""
    _fake(monkeypatch)
    c = spec3.CELLS3[0]
    assert spec3.CARRIED[c.model] == "KL2" and tables3.build_cell(c.model, c, [_frame()])[1] == "KL1"


def test_no_kl_applied_twice_and_no_kl5_in_cells():
    for c in spec3.CELLS3:
        assert "KL5" not in c.variants and not c.included and c.pool_hs == (c.h,)
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(calc.calibrate(_frame(), "KL3", spec3.CELLS3[2]), "KL1", spec3.CELLS3[2])


def test_registration_pairs_18_unique_and_new():
    pairs = spec3.reg_pairs3()
    assert len(pairs) == len(set(pairs)) == 18 and not set(pairs) & set(spec.reg_pairs())
    assert {h for _, h in pairs} == {1, 5} and all(i.startswith("KAL.") for i, _ in pairs)


def test_alias_proof_real_files_equal_and_mutation_caught(tmp_path, monkeypatch):
    assert len(spec3.alias_proof()) == 64
    (tmp_path / "T1").mkdir()
    for n in spec3.ALIAS:
        shutil.copy(spec3.R / n, tmp_path / n)
    monkeypatch.setattr(spec3, "R", tmp_path)
    spec3.alias_proof()
    p = tmp_path / spec3.ALIAS[0]
    d = pd.read_parquet(p)
    d.loc[0, "f"] *= 1.0000001  # один бит различия — алиас невозможен
    d.to_parquet(p, index=False)
    with pytest.raises(SystemExit):
        spec3.alias_proof()


def test_mutation_alias_without_equality_is_caught(tmp_path, monkeypatch):
    m = _mutant(Path(spec3.__file__), "if a != b:", "if False:", "spec3_mut_alias")
    (tmp_path / "T1").mkdir()
    for n in spec3.ALIAS:
        shutil.copy(spec3.R / n, tmp_path / n)
    d = pd.read_parquet(tmp_path / spec3.ALIAS[0])
    d.loc[0, "f"] *= 2
    d.to_parquet(tmp_path / spec3.ALIAS[0], index=False)
    monkeypatch.setattr(m, "R", tmp_path)
    m.alias_proof()  # мутант молчит
    monkeypatch.setattr(spec3, "R", tmp_path)
    with pytest.raises(SystemExit):  # настоящая проверка падает
        spec3.alias_proof()


def test_series_real_17_tickers_and_seeds():
    for c, n in zip(spec3.CELLS3, (3, 3, 1)):
        fr = spec3.load_frames3(c.key, c.h)
        assert len(fr) == n and all(d["ticker"].nunique() == 17 and d["tp"].notna().all() for d in fr)


def test_refuses_16_tickers(monkeypatch):
    c = spec3.CELLS3[2]
    fr = spec3.load_frames3(c.key, c.h)[0]
    bad = fr[fr["ticker"] != fr["ticker"].iloc[0]].rename(columns={"tp": "tp_"})[["date", "ticker", "rv", "f"]]
    monkeypatch.setitem(spec3.SERIES, c.key, spec3.Ser(c.key, "t", "HAR", ("full",), lambda h: ([bad], []), hs=(c.h,)))
    with pytest.raises(calc.TickerRefusal):
        spec3.load_frames3(c.key, c.h)


def test_register_refuses_after_series_exist(tmp_path, monkeypatch):
    (tmp_path / "KAL.XGBH.KL1.full.h1.parquet").write_bytes(b"")
    monkeypatch.setattr(spec, "KAL_DATA", tmp_path)
    with pytest.raises(SystemExit):
        report3.register()


def test_mutation_registration_after_calc_is_caught(tmp_path, monkeypatch):
    m = _mutant(Path(report3.__file__), 'if any(p for c in spec3.CELLS3 for p in spec.KAL_DATA.glob(f"KAL.{c.model}.*.parquet")):', "if False:", "report3_mut_reg")
    (tmp_path / "KAL.XGBH.KL1.full.h1.parquet").write_bytes(b"")
    monkeypatch.setattr(spec, "KAL_DATA", tmp_path)
    monkeypatch.setattr(m.reestr, "register", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("дошла до записи в реестр")))
    with pytest.raises(RuntimeError):  # мутант дошёл бы до реестра после счёта
        m.register()
