"""Лист С, дополнение 04.12 (круг 2): уравнивание калибровки (`spec_cal`) на синтетике с известным ответом и мутанты (копия модуля во временном каталоге теста; фрагмент не найден — тест падает).
Мутанты: калибровка применена к одному ряду пары и не применена к другому при «одинаково»; Холм с m = число строк вместо 3; окно «без 2022» не исключает год; правило (24) заменено на КЛ1."""
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17_extra
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.xgbfix import spec_cal as K, spec_calc as C

SRC = Path(K.__file__).parent
DAYS = pd.bdate_range("2017-01-02", "2025-12-30")


def load_mutant(tmp_path, name, old, new):
    """Копия модуля `name` с заменой `old` -> `new` (ровно одно вхождение), импорты абсолютные."""
    src = (SRC / f"{name}.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"мутант {name}: «{old[:60]}» встречается {src.count(old)} раз"
    src = re.sub(r"from \.(\w*) import", lambda m: f"from models_v2.gl3v.xgbfix{'.' + m.group(1) if m.group(1) else ''} import", src.replace(old, new))
    tag = abs(hash((name, old, new)))
    (tmp_path / "mut").mkdir(exist_ok=True)
    p = tmp_path / "mut" / f"{name}_calmut_{tag}.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{name}_calmut_{tag}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def syn(seed=0, bias=2.0, sd=0.4, days=DAYS):
    """17 бумаг, rv = 1, прогноз f = exp(−e)/bias, e ~ N(0, sd): отношение rv/f = bias·exp(e)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(17):
        e = rng.normal(0.0, sd, len(days))
        rows.append(pd.DataFrame({"date": days, "ticker": f"T{k:02d}", "rv": 1.0, "f": np.exp(-e) / bias}))
    return pd.concat(rows, ignore_index=True)


def tp_of(fr, h):
    t = fr[["date", "ticker"]].copy()
    t["tp"] = t.groupby("ticker", sort=False)["date"].shift(-h)  # дата h-й следующей строки бумаги; у последних h строк — NaT
    return t


def test_calibrated_kl2_known_answer_early_rows_only_have_loss():
    """Постоянное отношение rv/f = 2: КЛ2 даёт c = 2 при ≥ 60 закрытых парах (17·j при j ≥ 4 днях), до этого c = 1 — потеря (2 − ln 2 − 1) только на первых 4 днях."""
    days = pd.bdate_range("2019-01-02", periods=100)
    fr = pd.concat([pd.DataFrame({"date": days, "ticker": f"T{k:02d}", "rv": 1.0, "f": 0.5}) for k in range(17)], ignore_index=True)
    out = K.calibrated(K.with_tp([fr], tp_of(fr, 1), 1), "KL2", 1)[0]
    loss = out["rv"] / out["f"] - np.log(out["rv"] / out["f"]) - 1
    assert loss.to_numpy().sum() == pytest.approx(17 * 4 * (2 - np.log(2) - 1), abs=1e-9)
    assert np.allclose(K.calibrated(K.with_tp([fr], tp_of(fr, 1), 1), "KL0", 1)[0]["f"], 0.5)  # КЛ0 — ряд как есть


def test_dev_window_known_answer():
    d = pd.to_datetime(["2016-12-30", "2017-01-03", "2021-12-30", "2021-12-31", "2022-01-03"])
    L = pd.DataFrame({"date": d, "ticker": "A", "rv": [1.0, 1.0, 1.0, 0.0, 1.0], "year": d.year, "a": 0.0, "b": 0.0})
    tp = pd.DataFrame({"date": d, "ticker": "A", "tp": pd.to_datetime(["2017-01-03", "2017-01-04", "2021-12-31", "2022-01-03", pd.NaT])})
    got = K.dev_window(L, tp)
    assert list(got["date"]) == [pd.Timestamp("2017-01-03"), pd.Timestamp("2021-12-30")]  # 2016 — прогрев; rv = 0 и t⁺ в 2022 и NaT — вне окна


def test_check_dev_equals_project_check_with_same_window(monkeypatch):
    fr, fr2 = syn(1), syn(2, bias=1.0, sd=0.3)
    L = evalu.pair_L([fr], [fr2])
    tp = tp_of(fr, 5)
    monkeypatch.setattr(m17_extra, "strict", lambda LL, h: K.dev_window(LL, tp))
    a, b = K.check_dev(L, 5, tp), evalu.check(L, 5, "dev")
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-12) if isinstance(a[k], float) else a[k] == b[k], k


def tables_problems(M) -> list:
    """Известный ответ на синтетике: текущая = КЛ1 того же ряда, что и исходная ⇒ при одинаковой КЛ разница 0 (точно); калибровка исходной меняет её М17; правило (24) при смещении ×2 выбирает КЛ2."""
    fr = syn(3, bias=2.0, sd=0.5)
    tp = tp_of(fr, 1)
    cur = M.calibrated(M.with_tp([fr], tp, 1), "KL1", 1)
    rows, cmp, dev = M.calibration_tables(1, [fr], cur, [fr], "SYN", "KL1", tp)
    R = {r["row_id"]: r for r in rows}
    C_ = {(c["cmp_id"], c["window"]): c for c in cmp}
    bad = []
    same = C_[("cur_vs_orig_kl1", "full")]
    if not (same["same_kl"] == "да" and abs(same["rel_pct"]) < 1e-12 and R["orig_kl1"]["M17_full"] == pytest.approx(R["cur"]["M17_full"], abs=1e-12)):
        bad.append(f"одинаковая КЛ1: разница {same['rel_pct']}, М17 исходной+КЛ1 {R['orig_kl1']['M17_full']} против текущей {R['cur']['M17_full']}")
    if not abs(R["orig_kl1"]["M17_full"] - R["orig_raw"]["M17_full"]) > 1e-3:
        bad.append("КЛ1 не изменила М17 исходной")
    if next(r for r in dev if r["selected"] == "да")["variant"] != "KL2":
        bad.append("правило (24) на ряде со смещением ×2 выбрало не КЛ2: " + str([r["variant"] for r in dev if r["selected"] == "да"]))
    return bad


def test_tables_honest_known_answer():
    assert tables_problems(K) == []


MUT_TABLES = [
    ("калибровка одного ряда пары не применена (исходная + КЛ1 = без КЛ) при заявленном «одинаково»", '"orig_kl1": calibrated(raw, "KL1", h)', '"orig_kl1": calibrated(raw, "KL0", h)'),
    ("правило (24) заменено на КЛ1", "return evalu.choose({r[\"variant\"]: r for r in rows})", 'return "KL1"'),
]


@pytest.mark.parametrize("what,old,new", MUT_TABLES, ids=[m[0][:40] for m in MUT_TABLES])
def test_tables_mutants_caught(tmp_path, what, old, new):
    assert tables_problems(load_mutant(tmp_path, "spec_cal", old, new)), what


def holm_problems(M) -> list:
    """Две группы по три горизонта: p = (0,01; 0,04; 0,30) и (0,02; 0,20; 0,90). Холм m = 3: (0,03; 0,08; 0,30) и (0,06; 0,40; 0,90)."""
    df = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 3, "p_one": [0.01, 0.04, 0.30, 0.02, 0.20, 0.90]})
    got = M.holm_groups(df, ["g"]).to_numpy()
    return [] if np.allclose(got, [0.03, 0.08, 0.30, 0.06, 0.40, 0.90], atol=1e-12) else [f"Холм {got}"]


def test_holm_groups_known_answer_m3():
    assert holm_problems(K) == []


def test_holm_mutant_m_equals_row_count_caught(tmp_path):
    M = load_mutant(tmp_path, "spec_cal", 'out.loc[ok.index] = holm(ok["p_one"].to_numpy(float), m)', 'out.loc[ok.index] = holm(ok["p_one"].to_numpy(float), len(df))')
    assert holm_problems(M)


def window_problems(M) -> list:
    """Годы 2021–2023, у каждой бумаги по n_y строк; модель a: rv/f = r_y, база b: rv/f = 1,5. «Без 2022» = только 2021 и 2023: М17 a — взвешенное по строкам среднее ℓ(r_y); число строк = n2021 + n2023."""
    days = pd.bdate_range("2021-01-04", "2023-12-29")
    r = {2021: 1.0, 2022: 4.0, 2023: 2.0}
    fa = pd.concat([pd.DataFrame({"date": days, "ticker": f"T{k:02d}", "rv": 1.0, "f": [1.0 / r[d.year] * (1 + 0.05 * np.sin(j + k)) for j, d in enumerate(days)]}) for k in range(17)], ignore_index=True)
    fb = fa.assign(f=1.0 / 1.5 * (1 + 0.1 * np.cos(np.arange(len(fa)))))
    n = {y: int((days.year == y).sum()) for y in r}
    row = M.window_row(1, "cur", "SYN", [fa], [fb], "без 2022", M.WIN_HARJ["без 2022"], "BASE")
    full = M.window_row(1, "cur", "SYN", [fa], [fb], "full", (2021, 2022, 2023), "BASE")
    bad = []
    if row["n_rows"] != 17 * (n[2021] + n[2023]) or full["n_rows"] != 17 * sum(n.values()):
        bad.append(f"число строк без 2022: {row['n_rows']}, full: {full['n_rows']}")
    if not abs(row["m17_x"] - full["m17_x"]) > 0.05:
        bad.append("М17 без 2022 не отличается от full при очень плохом 2022")
    return bad


def test_window_without_2022_known_answer():
    assert window_problems(K) == [] and 2022 not in K.WIN_HARJ["без 2022"] and 2021 in K.WIN_HARJ["без 2022"]


def test_window_mutant_does_not_exclude_year_caught(tmp_path):
    M = load_mutant(tmp_path, "spec_cal", "if y != 2022)", "if y != 2099)")
    assert 2022 in M.WIN_HARJ["без 2022"]
    assert M.WIN_HARJ["без 2022"] == M.WIN_HARJ["full"], "мутант: окно «без 2022» совпало с full"
    assert K.WIN_HARJ["без 2022"] != K.WIN_HARJ["full"]


def test_share_of_raw_known_answer_and_sign_flip():
    df = pd.DataFrame({"h": [1] * 3, "window": ["full"] * 3, "cmp_id": ["cur_vs_orig_raw", "cur_vs_orig_kl1", "cur_vs_orig_rule"], "rel_pct": [-8.0, -2.0, 1.0]})
    got = K.share_of_raw(df).to_numpy()
    assert np.isnan(got[0]) and got[1] == pytest.approx(25.0) and np.isnan(got[2])  # знак меняется — доля не определена
