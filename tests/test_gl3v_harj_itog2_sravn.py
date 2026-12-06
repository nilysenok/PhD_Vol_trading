"""HARJ-ITOG2: строки сравнения таблицы устойчивости — известный ответ на синтетике (F = k·RV → потеря строки постоянна: QLIKE = 1/k + ln k − 1; k подбирается под заданное число) и мутанты по существу:
«строка сравнения считается на рядах базовой», «у точной версии D шести чисел вместо пометки», «бутстрап строк сравнения с другим seed». Плюс сверка готовых файлов (если итог собран)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1.kit import load_mutant
from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_spec as S, i2_sravn as R, i2_tekst3 as T3, i2_ustojch as U, i2_vers_info as VI

SRAVN = "models_v2.gl3v.harj_itog2.i2_sravn"
DAYS = pd.bdate_range("2017-01-02", "2025-12-30")[::5]
DAYS_T = pd.bdate_range("2018-01-02", "2019-12-30")[::3]
# отклонения точек от целей: базовая — full +2.5 %, тест +1 % (D = 2.5); версия A — full +1 %, тест +1.5 % (D = 1.5)
DEV = {S.SEL_ID: (1.025, 1.01), "A": (1.01, 1.015)}
K_E, K_E19 = 0.5, 0.9  # точная версия: только full; в 2019 году другая константа (строки 2019 общего ряда ≠ full)


def q(k: float) -> float:
    return 1.0 / k + np.log(k) - 1.0


def kfor(target: float) -> float:
    """k ∈ (0, 1), для которого потеря равна `target` (q убывает по k на (0, 1))."""
    lo, hi = 1e-3, 1.0 - 1e-12
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if q(mid) > target else (lo, mid)
    return (lo + hi) / 2


def mk(days, k: float, nof: bool, rand: bool = False, k19=None) -> pd.DataFrame:
    rng, rows = np.random.default_rng(3), []
    for t in S.TICKERS:
        rv = rng.uniform(1e-3, 2e-3, len(days))
        kk = np.array([k19 if (k19 and d.year == 2019) else k for d in days]) * (rng.uniform(0.8, 1.2, len(days)) if rand else 1.0)
        d = pd.DataFrame({"date": days, "ticker": t, "rv": rv, "f": rv * kk, "tp": days + pd.Timedelta(days=3)})
        rows.append(d.assign(f_nof=rv * kk * 0.5) if nof else d)
    return pd.concat(rows, ignore_index=True)


def Zdev(f_dev: float, t_dev: float) -> dict:
    """Ряды с известной точкой: М17 full h = цель_h·f_dev, тест 2019 h = цель_h·t_dev."""
    return {("full", h): mk(DAYS, kfor(S.FULL_GOAL[h] * f_dev), True) for h in S.HORIZONS} | {("test", h): mk(DAYS_T, kfor(S.TEST_GOAL[h] * t_dev), True) for h in S.HORIZONS}


def Zexact() -> dict:
    return {("full", h): mk(DAYS, K_E, False, k19=K_E19) for h in S.HORIZONS}


def pooled(skip=None) -> float:
    """М17 full точной синтетики без года `skip` (одинаковые бумаги → пул строк)."""
    ys = np.array([d.year for d in DAYS])
    return float(np.mean([q(K_E19 if y == 2019 else K_E) for y in ys[ys != skip]]))


def d6(F: dict, T: dict) -> float:
    return max([abs(100.0 * (F[h] / S.FULL_GOAL[h] - 1.0)) for h in S.HORIZONS] + [abs(100.0 * (T[h] / S.TEST_GOAL[h] - 1.0)) for h in S.HORIZONS])


def d3(F: float) -> float:
    return max(abs(100.0 * (F / S.FULL_GOAL[h] - 1.0)) for h in S.HORIZONS)


@pytest.fixture(scope="module")
def small_b():
    mp = pytest.MonkeyPatch()
    mp.setattr(S, "BOOT_B", 60)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def base_Z(small_b):
    return Zdev(*DEV[S.SEL_ID])


@pytest.fixture(scope="module")
def Zs(small_b):
    return {"A": {"Z": Zdev(*DEV["A"]), "meta": ("A", "версия A", "сравнение")}, "E": {"Z": Zexact(), "meta": ("E", "точная", "сравнение")}}


@pytest.fixture(scope="module")
def tab(Zs, base_Z):
    return R.table(Zs, base_Z)


def row(tab, vid, flt):
    return tab[(tab["id"] == vid) & (tab["фильтр"] == flt)].iloc[0]


def test_rows_set_and_known_numbers_on_own_series(tab):
    assert list(zip(tab["id"], tab["фильтр"])) == [(S.SEL_ID, "с фильтром"), (S.SEL_ID, "без фильтра"), ("A", "с фильтром"), ("A", "без фильтра"), ("E", R.AS_IS)]
    for vid in (S.SEL_ID, "A"):
        fd, td = DEV[vid]
        r = row(tab, vid, "с фильтром")
        assert [r[f"F{h}"] for h in S.HORIZONS] == pytest.approx([S.FULL_GOAL[h] * fd for h in S.HORIZONS], rel=1e-9)
        assert [r[f"T{h}"] for h in S.HORIZONS] == pytest.approx([S.TEST_GOAL[h] * td for h in S.HORIZONS], rel=1e-9)
        assert r["D_%"] == pytest.approx(100 * max(fd - 1, td - 1), rel=1e-7) and r["D_основа"] == "шесть чисел"
        assert row(tab, vid, "без фильтра")["F1"] == pytest.approx(q(kfor(S.FULL_GOAL[1] * fd) * 0.5), rel=1e-9)  # без фильтра — ряд f_nof этой же версии
        assert r["год_всего"] == 9 and r["бумага_всего"] == 17
        assert r["год_F1_мин"] == pytest.approx(r["F1"]) and r["год_F1_макс"] == pytest.approx(r["F1"]) and r["бумага_F22_мин"] == pytest.approx(r["F22"])  # константная потеря: исключение точку не двигает


def test_counts_and_bootstrap_shares_known(tab):
    # D базовой 2.5 %: не выше 2 — нет; не выше 3 и 5 — все случаи; версии A (1.5 %): все три планки. Константная потеря: каждая реплика бутстрапа = точка.
    for vid, expect in ((S.SEL_ID, (0, 1, 1)), ("A", (1, 1, 1))):
        r = row(tab, vid, "с фильтром")
        for b, e in zip((2, 3, 5), expect):
            assert r[f"год_D_не_выше_{b}%"] == 9 * e and r[f"бумага_D_не_выше_{b}%"] == 17 * e and r[f"буст_доля_D_не_выше_{b}%"] == float(e)
        assert r["буст_F1_p10"] == pytest.approx(r["F1"]) and r["буст_F1_p90"] == pytest.approx(r["F1"])


def test_exact_row_d_three_numbers_with_note_and_reference(tab):
    r = row(tab, "E", R.AS_IS)
    F = pooled()
    assert [r[f"F{h}"] for h in S.HORIZONS] == pytest.approx([F] * 3) and r["D_%"] == pytest.approx(d3(F), rel=1e-9)
    assert "три числа full" in r["D_основа"] and "несравнима" in r["D_основа"] and r[["T1", "T5", "T22"]].isna().all()
    ref = d6({h: F for h in S.HORIZONS}, {h: q(K_E19) for h in S.HORIZONS})  # справочно: строки 2019 общего ряда как «тест»
    assert r["D_справочно_со_строками_2019_общего_ряда_%"] == pytest.approx(ref, rel=1e-9)
    assert abs(ref - r["D_%"]) > 1.0  # справочное число отдельное: D шести чисел дала бы другое
    ex = [pooled(y) for y in S.YEARS]
    assert r["год_F1_мин"] == pytest.approx(min(ex)) and r["год_F1_макс"] == pytest.approx(max(ex)) and r["год_всего"] == 9
    assert np.isnan(row(tab, S.SEL_ID, "с фильтром")["D_справочно_со_строками_2019_общего_ряда_%"])


def test_summary_marks_not_applicable_and_keeps_base_first(tab):
    s = T3.summary(tab)
    assert s.iloc[0]["версия"].startswith(S.SEL_ID) and list(s["фильтр"][:2]) == list(S.FILTERS)
    e = s[s["версия"] == "E"]
    assert list(e["фильтр"]) == [R.AS_IS, "без фильтра"] and e.iloc[1].tolist()[2:] == [T3.NA] * 5 and e.iloc[0]["основа D"] == "три числа full"


def test_bootstrap_same_method_and_seed_as_base(small_b):
    Fr = {h: mk(DAYS, 0.45, False, rand=True) for h in S.HORIZONS}
    a, b = R.boot_x(Fr), U.boot_values(Fr)
    assert all(np.array_equal(a[h], b[h]) for h in S.HORIZONS) and np.nanstd(a[1]) > 0
    with pytest.raises(ValueError):
        R.boot_x({**Fr, 5: Fr[5][Fr[5]["date"] != Fr[5]["date"].iloc[0]]})


def check_all(mod, Zs, base_Z):
    t = mod.table(Zs, base_Z)
    r = row(t, "A", "с фильтром")
    assert r["F1"] == pytest.approx(S.FULL_GOAL[1] * DEV["A"][0], rel=1e-9) and r["T1"] == pytest.approx(S.TEST_GOAL[1] * DEV["A"][1], rel=1e-9)  # свои ряды, не базовой
    e = row(t, "E", R.AS_IS)
    assert e["F1"] == pytest.approx(pooled())
    assert e["D_%"] == pytest.approx(d3(e["F1"]), rel=1e-9) and "три числа" in e["D_основа"] and np.isnan(e["T1"])
    Fr = {h: mk(DAYS, 0.45, False, rand=True) for h in S.HORIZONS}
    a, b = mod.boot_x(Fr), U.boot_values(Fr)
    assert all(np.array_equal(a[h], b[h]) for h in S.HORIZONS)  # тот же seed и B → те же реплики


MUT = {
    "на_рядах_базовой": ('Z = v["Z"]', "Z = base_Z"),
    "D_шесть_чисел_у_точной": ("if Tr is not None else None\n    y, t", "if Tr is not None else {h: M.m17(Fr[h], years=[S.TEST_YEAR]) for h in S.HORIZONS}\n    y, t"),
    "другой_seed": ("S.BOOT_B, S.BOOT_SEED) for h in S.HORIZONS}", "S.BOOT_B, S.BOOT_SEED + 1) for h in S.HORIZONS}"),
}


def killed(check) -> bool:
    try:
        check()
    except Exception:  # noqa: BLE001 — любой отказ проверки = мутант пойман
        return True
    return False


def test_check_passes_on_correct_code(Zs, base_Z):
    check_all(R, Zs, base_Z)


@pytest.mark.parametrize("tag", list(MUT))
def test_mutants_are_killed(Zs, base_Z, tag):
    old, new = MUT[tag]
    mut = load_mutant(SRAVN, old, new, tag)
    assert killed(lambda: check_all(mut, Zs, base_Z))


FILES = S.DOCS / "USTOJCH_SRAVNENIE.csv"


@pytest.mark.skipif(not FILES.exists(), reason="итог ещё не собран (`--out`)")
def test_built_table_base_rows_equal_base_tables_and_svod():
    t = pd.read_csv(FILES, comment="#")
    dvk = S.ROOT / "docs/plany/harj/SRAVN_K11/DVIZHOK_K11"
    sv = pd.read_csv(dvk / "SVOD.csv", comment="#").set_index("id")  # числа K11.Jl15 и формулы 2.6 — в пакете строки сравнения
    for vid, folder in ((B.BASE, S.DOCS), (B.OLD, dvk)):  # базовая K14.W62 — таблицы `ITOG2/`; строка K11.Jl15 — её таблицы `DVIZHOK_K11/` (тот же метод, те же числа)
        g, b, bt = (pd.read_csv(folder / n, comment="#") for n in ("USTOJCH_GOD.csv", "USTOJCH_BUMAGA.csv", "USTOJCH_BOOT.csv"))
        for flt in S.FILTERS:
            r = t[(t["id"] == vid) & (t["фильтр"] == flt)].iloc[0]
            for pre, d in (("год", g), ("бумага", b)):
                c = U.le_counts(d[d["фильтр"] == flt]["D_%"])
                assert [int(r[f"{pre}_D_не_выше_{x}%"]) for x in (2, 3, 5)] == [c[f"D_не_выше_{x}%"] for x in (2, 3, 5)]
            s = bt[(bt["фильтр"] == flt) & bt["величина"].str.startswith("D")].iloc[0]
            assert [r[f"буст_доля_D_не_выше_{x}%"] for x in (2, 3, 5)] == pytest.approx([s[f"доля_D_не_выше_{x}%"] for x in (2, 3, 5)], abs=1e-15)
    base_d = pd.read_csv(S.DOCS / "PERIOD_D.csv", comment="#").set_index("чтение_период").loc["чтение А, до 2025", "D_%"]
    assert t[(t["id"] == B.BASE) & (t["фильтр"] == "с фильтром")].iloc[0]["D_%"] == pytest.approx(base_d, rel=1e-12)  # базовая: D = PERIOD_D.csv
    for vid in (B.OLD, "K3.S1"):  # пересчитанная точка = числам раздела 7 пакета K11.Jl15
        r = t[t["id"] == vid].iloc[0]
        assert r["D_%"] == pytest.approx(sv.loc[vid, "D_%"], rel=1e-9)
    r2 = t[(t["id"] == B.SECOND) & (t["фильтр"] == "с фильтром")].iloc[0]  # вторая клетка: D = записи круга 15 (шесть знаков чисел)
    assert r2["D_%"] == pytest.approx(float(VI.stupeni(B.SECOND)["D_%"]), abs=3e-4)
    e = t[t["id"].str.startswith("по горизонтам")].iloc[0]
    assert e["D_справочно_со_строками_2019_общего_ряда_%"] == pytest.approx(sv[sv.index.str.startswith("по горизонтам")].iloc[0]["D_%"], rel=1e-9) and "три числа full" in e["D_основа"]
    # блок 11: базовая ×2, K11.Jl15 ×2, вторая клетка ×2, формула 2.6 ×1, точные ×1 (строки K5.k1-N-W6, K5.k1-W6, K9, K10 в таблицу блока 11 не входят)
    assert set(t["роль"]) == {"базовая", "строка сравнения"} and len(t) == 8 and list(t["id"][:2]) == [B.BASE] * 2 and t["роль"].iloc[0] == "базовая" and (t["роль"].iloc[2:] == "строка сравнения").all()
