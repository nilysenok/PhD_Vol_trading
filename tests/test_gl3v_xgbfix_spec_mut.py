"""Лист С (X-003): мутанты. Мутант — копия модуля во временном каталоге теста с одной подложенной ошибкой; набор проверок `known_checks` на честном модуле
пуст, на каждом мутанте называет ошибку (№ 103 N Холма, № 125 знак и «лучше/хуже», № 140 база Δ, № 160 М17 ≠ среднее годовых, № 221 а первое зерно, строгое full, обрезка 2025)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import spec_calc, spec_md, spec_run, spec_series

E = math.e
SRC = Path(spec_calc.__file__).parent


def fr(rows):
    d = pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])
    d["date"] = pd.to_datetime(d["date"])
    return d


def load_mutant(tmp_path, name, old, new, abs_imports=False):
    """Копия модуля `name` с заменой `old` -> `new` (ровно одно вхождение); `old` отсутствует — тест ломается, а не молча проходит."""
    src = (SRC / f"{name}.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"мутант {name}: «{old[:50]}» встречается {src.count(old)} раз"
    src = src.replace(old, new)
    if abs_imports:
        src = src.replace("from . import", "from models_v2.gl3v.xgbfix import")
    p = tmp_path / f"{name}_mut.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{name}_mut_{abs(hash(new))}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def known_frame():
    rows = []
    for k in range(17):
        n = k + 2
        for j in range(n):
            rows.append((pd.Timestamp("2019-01-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0 if j < n - 1 else 1.0 / E))
        for j in range(3):
            rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0))
    return fr(rows)


def dm_pair():
    a, b = [], []
    for k in range(17):
        for j in range(40):
            u = 1.0 + 0.3 * math.sin(j + k)
            d = pd.Timestamp("2019-02-01") + pd.Timedelta(days=j)
            a.append((d, f"T{k:02d}", 1.0, 1.0 / (1 + 0.05 * u)))
            b.append((d, f"T{k:02d}", 1.0, 1.0 / (1 + 0.20 * u)))
    return [fr(a)], [fr(b)]


def known_checks(C) -> list:
    """Проверки известного ответа на модуле расчётов `C`; пусто — модуль честный, иначе — список названных ошибок."""
    bad = []

    def ck(cond, msg):
        if not cond:
            bad.append(msg)
    ck(abs(C.rel_pct(0.9, 1.0) + 10.0) < 1e-9, "№125 знак Δ: rel_pct(0,9; 1,0) должно быть −10 %")
    ck(abs(C.rel_pct(1.0, 0.5) - 100.0) < 1e-9, "№140 база Δ: знаменатель — М17 HAR-J")
    ck(C.word(-10.0) == "лучше" and C.word(20.0) == "хуже", "№125 слова «лучше/хуже» по знаку")
    ck(abs(C.dev_pct(0.41, 0.4) - 2.5) < 1e-9, "отклонение от цели: 100·(x/цель − 1)")
    t = C.totals(C.own_L([known_frame()]))
    ck(abs(t["M17"] - (E - 2) / 17 * sum(1.0 / (k + 5) for k in range(17))) < 1e-12, "№160 М17 — среднее по бумагам, а не среднее годовых")
    h = C.holm_main([0.01, 0.02, 0.03, None, 0.04, None])
    ck(h[0] is not None and abs(h[0] - 0.06) < 1e-12 and abs(h[4] - 0.12) < 1e-12, "№103 N Холма: m = 6 всех гипотез семейства")
    mk = lambda f: fr([(pd.Timestamp("2019-03-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, f) for k in range(17) for j in range(2)])  # noqa: E731
    ck(abs(C.own_L([mk(1.0), mk(1.0 / E), mk(1.0)])["a"].iloc[0] - (E - 2) / 3) < 1e-12, "№221 а: среднее потерь всех зёрен, не первое зерно")
    L = pd.DataFrame({"date": pd.to_datetime(["2025-12-29", "2025-12-30"]), "tp": pd.to_datetime(["2025-12-31", "2026-01-12"]), "a": [1.0, 2.0]})
    ck(list(C.strict(L)["a"]) == [1.0], "строгое full: по дате ЦЕЛИ t⁺, не по дате прогноза")
    ck(abs(C.p_rev(0.03) - 0.97) < 1e-15, "p обратной гипотезы = 1 − p")
    ck(abs(C.p_two(0.97) - 0.06) < 1e-15 and abs(C.p_two(0.03) - 0.06) < 1e-15, "двусторонний p = 2·min(p, 1 − p)")
    r = C.dm_row(C.pair_L(*dm_pair()), 1, (2019,))
    ck(r["rel_pct"] < 0 and r["dm_hln"] > 0 and r["p_one"] < 0.01, "направление: a — XGBoost, b — база (a лучше → разница < 0, DM > 0)")
    ck(C.WINDOWS["2022-2025"] == (2022, 2023, 2024, 2025) and C.M_HOLM == 6, "окно 2022–2025 и m = 6")
    return bad


def test_honest_module_passes_all_known_checks():
    assert known_checks(spec_calc) == []


CALC_MUTANTS = [
    ("125_sign", "return 100.0 * (m_x / m_base - 1.0)", "return 100.0 * (1.0 - m_x / m_base)", "№125 знак"),
    ("140_base", "return 100.0 * (m_x / m_base - 1.0)", "return 100.0 * (m_base / m_x - 1.0)", "№140"),
    ("125_word", 'return "лучше" if rel < 0 else ("хуже" if rel > 0 else "равно")', 'return "хуже" if rel < 0 else ("лучше" if rel > 0 else "равно")', "№125 слова"),
    ("160_m17_as_d1", '"M17": float(m17.m17(m17.per_ticker(L, [col], years))[col])', '"M17": float(evalq.d1(L, [col], years)[col])', "№160"),
    ("103_m4", "M_HOLM = 6", "M_HOLM = 4", "№103"),
    ("103_len", "holm(np.array([p for _, p in got]), M_HOLM)", "holm(np.array([p for _, p in got]))", "№103"),
    ("221_first_seed", "return _own_L(core.clip_frames(frames))", "return _own_L(core.clip_frames(frames[:1]))", "№221"),
    ("strict_by_date", 'return L[L["tp"] <= STRICT_END]', 'return L[L["date"] <= STRICT_END]', "строгое full"),
    ("p_rev_p1", "return 1.0 - p1", "return p1", "p обратной"),
    ("p_two_double", "return min(1.0, 2.0 * min(p1, 1.0 - p1))", "return min(1.0, 2.0 * p1)", "двусторонний"),
    ("swap_roles", "return _pair_L(core.clip_frames(fa), core.clip_frames(fb))", "return _pair_L(core.clip_frames(fb), core.clip_frames(fa))", "направление"),
    ("window", "(2022, 2023, 2024, 2025)", "(2022, 2023, 2024)", "окно 2022–2025"),
    ("dev_base", "return 100.0 * (x / target - 1.0)", "return 100.0 * (target / x - 1.0)", "отклонение от цели"),
]


@pytest.mark.parametrize("name,old,new,tag", CALC_MUTANTS, ids=[m[0] for m in CALC_MUTANTS])
def test_calc_mutant_is_caught(tmp_path, name, old, new, tag):
    got = known_checks(load_mutant(tmp_path, "spec_calc", old, new))
    assert any(tag in m for m in got), f"мутант {name} не пойман: {got}"


def dm_table():
    return pd.DataFrame([{"spec": "cur", "h": 5, "base": "exact", "base_id": "T1c10.E1", "window": "full", "main": "да", "status": "ок", "n_rows": 100.0, "T": 10.0, "lag": 3.0, "m17_x": 0.9, "m17_base": 1.0,
                          "rel_pct": -10.0, "dm": 2.0, "dm_hln": 1.9, "p_one": 0.03, "p_rev": 0.97, "p_two": 0.06, "p_holm": 0.18, "note": ""}])


def md_checks(M) -> list:
    s = M.sec_dm({"S3_DM": dm_table()})
    bad = []
    if "-10,00 %" not in s:
        bad.append("знак разницы в md")
    if "| лучше |" not in s:
        bad.append("слово «лучше» при отрицательной разнице")
    if "| 0,0300 | 0,9700 | 0,0600 | 0,1800 |" not in s:
        bad.append("p трёх видов и Холм из csv")
    return bad


def test_md_honest_and_mutants(tmp_path):
    assert md_checks(spec_md) == []
    m1 = load_mutant(tmp_path, "spec_md", 'w = C.word(r.rel_pct) if np.isfinite(r.rel_pct) else "—"', 'w = ("хуже" if r.rel_pct < 0 else "лучше") if np.isfinite(r.rel_pct) else "—"', True)
    assert "слово «лучше» при отрицательной разнице" in md_checks(m1)
    m2 = load_mutant(tmp_path, "spec_md", 'return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}".replace(".", ",") + " %"', 'return "—" if x is None or not np.isfinite(x) else f"{-x:+.{nd}f}".replace(".", ",") + " %"', True)
    assert "знак разницы в md" in md_checks(m2)
    m3 = load_mutant(tmp_path, "spec_md", "pv(r.p_rev), pv(r.p_two), pv(r.p_holm) if np.isfinite(r.p_holm) else \"—\"]", "pv(r.p_one), pv(r.p_two), pv(r.p_holm) if np.isfinite(r.p_holm) else \"—\"]", True)
    assert "p трёх видов и Холм из csv" in md_checks(m3)


def test_same_detects_substituted_number_and_text(tmp_path):
    a = pd.DataFrame({"x": [1.0, 2.0], "s": ["да", "нет"]})
    assert spec_run.same(a, a.copy()) is None
    assert spec_run.same(a, a.assign(x=[1.0, 2.001])) is not None  # подменённое число
    assert spec_run.same(a, a.assign(s=["да", "да"])) is not None  # подменённый текст
    m = load_mutant(tmp_path, "spec_run", "rtol=1e-9, atol=1e-12", "rtol=1.0, atol=1.0")
    assert m.same(a, a.assign(x=[1.0, 2.001])) is None, "мутант (допуск 1.0) обязан пропускать подмену — иначе тест на подмену слепой"


def _wf(tmp_path):
    pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-02-03"]), "ticker": ["A", "A"], "year": [2025, 2026], "rv_actual": [1.0, 1.0], "rv_pred": [1.0, 1.0]}).to_parquet(tmp_path / "xgboost_h1_annual.parquet")
    return tmp_path


def test_cut_obrezka_mutant_without_cut_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(spec_series.ms, "WF", _wf(tmp_path))
    assert spec_series.printed("xgboost", 1)[0]["date"].max() <= pd.Timestamp("2025-12-31")
    m = load_mutant(tmp_path, "spec_series", 'return [S.read_frame(ms.WF / f"{model}_h{h}_annual.parquet")]', 'return [pd.read_parquet(ms.WF / f"{model}_h{h}_annual.parquet")]')
    assert pd.to_datetime(m.printed("xgboost", 1)[0]["date"]).max() > pd.Timestamp("2025-12-31"), "мутант без обрезки читает 2026 — значит тест обрезки не слепой"
    assert np.isfinite(1.0)
