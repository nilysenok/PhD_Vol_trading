"""М17 (Р1-A): сохранённые файлы согласованы между собой независимым пересчётом — М17 = среднее `M17_TICK`, D2 = взвешенное по строкам."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

import gl3v_m17_helpers as H


@pytest.fixture(autouse=True)
def clean_mutants():
    yield
    H.drop_mutants()


@pytest.fixture(scope="module")
def files():
    A = pd.read_csv(H.OUT / "M17_ALL.csv")
    return A[A["status"] == "ок"].reset_index(drop=True), pd.read_csv(H.OUT / "M17_TICK.csv"), pd.read_csv(H.OUT / "M17_YEAR.csv"), (H.OUT / "M17.md").read_text(encoding="utf-8")


def test_m17_is_equal_weight_mean_of_tickers_and_d2_is_row_weighted(files):
    A, TK, _, _ = files
    g = TK.groupby(["model", "h", "window"])
    assert len(g) == len(A) > 100
    bad = []
    for _, r in A.iterrows():
        t = TK[(TK.model == r.model) & (TK.h == r.h) & (TK.window == r.window)]
        q, n = t["qlike"].to_numpy(), t["n_rows"].to_numpy()
        ok = (len(t) == 17 == r.n_tickers and abs(q.mean() - r.M17) < 2e-6 and abs((q * n).sum() / n.sum() - r.D2) < 2e-6
              and n.sum() == r.n_rows and abs(np.median(q) - r["median"]) < 2e-6 and abs(q.std(ddof=1) - r["std"]) < 2e-6
              and abs(q.min() - r["min"]) < 2e-6 and abs(q.max() - r["max"]) < 2e-6
              and t.loc[t.qlike.idxmin(), "ticker"] == r.min_ticker and t.loc[t.qlike.idxmax(), "ticker"] == r.max_ticker)
        if not ok:
            bad.append((r.model, r.h, r.window))
    assert not bad, f"строк, где сводка ≠ пересчёту из M17_TICK: {len(bad)}: {bad[:5]}"


def test_loto_and_crisis_columns_known_from_tick(files):
    A, TK, _, _ = files
    for _, r in A[A.window.isin(["full", "dev"])].head(40).iterrows():
        q = TK[(TK.model == r.model) & (TK.h == r.h) & (TK.window == r.window)]["qlike"].to_numpy()
        lo = (q.sum() - q) / 16
        assert abs(lo.min() - r.loto_min) < 2e-6 and abs(lo.max() - r.loto_max) < 2e-6 and abs((lo.max() - lo.min()) - r.loto_range) < 2e-6


def _balanced(A, TK) -> pd.Series:
    """Строка сводки сбалансирована, если у всех 17 бумаг поровну строк в окне (по M17_TICK, не по литералу)."""
    nun = TK.groupby(["model", "h", "window"])["n_rows"].nunique().rename("nun").reset_index()
    return (A.merge(nun, on=["model", "h", "window"], how="left")["nun"] == 1).to_numpy()


def test_m17_differs_from_d1_and_d2_in_full_windows_and_equals_d2_in_balanced_ones(files):
    """М17 = D2 только у сбалансированных рядов (поровну строк у всех бумаг, по M17_TICK); у несбалансированных М17 ≠ D2.
    full 2017–2025: ни у одной строки сводки нет баланса — М17 ≠ D2 ≠ D1; число строк — из данных (Р2-TST2: раньше было литералом 39)."""
    A, TK, *_ = files
    bal = _balanced(A, TK)
    F = A[A.window == "full"]
    n_full = len(TK[TK.window == "full"].groupby(["model", "h"]))
    assert len(F) == n_full > 0, "число строк full в M17_ALL ≠ числу (модель, h) full в M17_TICK"
    assert not bal[(A.window == "full").to_numpy()].any(), "в full нашёлся сбалансированный ряд: утверждение «М17 ≠ D2 в full» неверно"
    assert (abs(F.M17 - F.D2) > 1e-6).all() and (abs(F.M17 - F.D1) > 1e-6).all()
    std = F[F.n_rows == F.n_rows.max()]   # основной набор ключей (39488 строк у HAR-J); сокращённая панель (GJRZ без MTLR 2017) расходится сильнее
    assert len(std) > 30 and abs(std.M17 - std.D2).max() < 5e-4  # на основном наборе различие М17 и D2 мало: до 9e-5
    B, U = A[bal], A[~bal]
    assert len(B) > 100 and (abs(B.M17 - B.D2) < 1e-6).all(), "сбалансированный ряд: М17 обязана равняться D2"
    assert len(U) >= len(F) and (abs(U.M17 - U.D2) > 1e-6).all(), "несбалансированный ряд: М17 не может равняться D2 (веса бумаг разные)"


def test_balanced_split_is_data_driven_known_answer():
    """Известный ответ для критерия баланса: поровну строк → True; одна бумага короче → False (мутант «баланс по литералу» не проходит)."""
    A = pd.DataFrame({"model": ["a", "b"], "h": 1, "window": "full"})
    TK = pd.DataFrame({"model": ["a"] * 3 + ["b"] * 3, "h": 1, "window": "full", "n_rows": [5, 5, 5, 5, 5, 4]})
    assert _balanced(A, TK).tolist() == [True, False]


def test_printed_har_d1_confirms_owner_values(files):
    A, *_ = files
    d1 = A[(A.model == "har_pr") & (A.window == "full")].sort_values("h")["D1"].round(3).tolist()
    assert d1 == [0.524, 0.796, 0.961]


def test_year_table_nan_exactly_where_not_17_tickers(files):
    _, _, Yr, _ = files
    assert ((Yr.n_tickers != 17) == Yr.M17.isna()).all()


def parse_main_rows(md: str) -> list:
    """Строки основных таблиц: (подпись, h, окно, М17, D1) из M17.md."""
    out, h = [], None
    for ln in md.split("\n"):
        m = re.match(r"\*\*h = (\d+)\*\*", ln)
        if m:
            h = int(m.group(1))
        c = [x.strip() for x in ln.strip("|").split(" | ")] if ln.startswith("| ") else []
        if len(c) == 8 and c[3].startswith("**") and c[3].endswith("**") and h is not None:
            out.append((c[0], h, c[1], c[3].strip("*"), c[4]))
    return out


def md_props(md: str, A: pd.DataFrame):
    rows = parse_main_rows(md)
    assert len(rows) > 100
    for label, h, w, m17, d1 in rows:
        r = A[(A.label == label) & (A.h == h) & (A.window == w)]
        assert len(r) == 1, (label, h, w)
        r = r.iloc[0]
        assert abs(float(m17) - r.M17) < 6e-5, f"{label} h={h} {w}: в столбце М17 стоит {m17}, М17 = {r.M17:.4f}"
        assert abs(float(d1) - r.D1) < 6e-5, f"{label} h={h} {w}: в столбце D1 {d1}, D1 = {r.D1:.4f}"


def test_md_main_tables_put_m17_and_d1_in_their_columns(files):
    A, _, _, md = files
    md_props(md, A)


def test_md_robust_counts_equal_csv_and_sum_to_17(files):
    A, _, _, md = files
    n_ok, h = 0, None
    for ln in md.split("\n"):
        mh = re.match(r"\*\*h = (\d+)\*\*", ln)
        h = int(mh.group(1)) if mh else h
        c = [x.strip() for x in ln.strip("|").split(" | ")] if ln.startswith("| ") else []
        if len(c) == 14 and re.match(r"\d+/\d+/\d+ ", c[7]):
            r = A[(A.label == c[0]) & (A.h == h) & (A.window == c[1])].iloc[0]
            assert tuple(map(int, c[7].split(" ")[0].split("/"))) == (r.K0_n_impr, r.K0_n_worse, r.K0_n_eq), (c[0], h, c[1])
            n_ok += 1
    assert n_ok > 50
    for tag in ("K0", "own"):
        S = A[A[f"{tag}_status"] == "ок"][[f"{tag}_n_impr", f"{tag}_n_worse", f"{tag}_n_eq"]]
        assert len(S) > 20 and (S.sum(axis=1) == 17).all()


def test_pair_on_own_keys_equals_series_m17_and_k0_of_itself_is_all_equal(files):
    A, *_ = files
    same = A[(A.K0_status == "ок") & (A.K0_n == A.n_rows)]
    assert len(same) > 20 and (abs(same.K0_m17_a - same.M17) < 2e-6).all()  # пара на тех же ключах = М17 на своих
    har = A[(A.model == "t1_k0")]  # сам К0 — сам себе база: сравнения нет
    assert (har.K0_status == "—").all()


def test_changed_section_equals_csv(files):
    A, _, _, md = files
    sec = md.split("## 3.")[1].split("## 4.")[0]
    n, h_seen = 0, 0
    for ln in sec.split("\n"):
        c = [x.strip() for x in ln.strip("|").split(" | ")] if ln.startswith("| ") else []
        if len(c) == 7 and re.match(r"\d+$", c[1]):
            r = A[(A.label == c[0]) & (A.h == int(c[1])) & (A.window == c[2])].iloc[0]
            assert abs(float(c[3]) - r.D1) < 6e-5 and abs(float(c[4]) - r.M17) < 6e-5
            assert abs(float(c[5]) - (r.M17 - r.D1)) < 1.5e-4 and abs(float(c[6]) - (r.M17 / r.D1 - 1) * 100) < 6e-3
            n += 1
    assert n > 50


def _static_claims_ok(A, md: str) -> None:
    """Статический текст «Ключи» согласован с данными (дефект № 158/172 исправлен Р2-B: «с 23-го дня 2017» убрано, число строк — из рядов)."""
    full = A[A.window == "full"].pivot(index="model", columns="h", values="n_rows")
    if "23-го дня 2017" in md:
        assert (full.loc[["lstm", "gru"]].lt(full.loc["har_pr"], axis=1)).all().all(), "строк у LSTM/GRU не меньше, чем у HAR-J: утверждение неверно"
    m = re.search(r"Число строк full — (.+?)\. Печатные", md, re.S)
    assert m, "в разделе «Ключи» нет предложения «Число строк full — …»"
    seen = 0
    for hm in re.finditer(r"h = (\d+): ([^;]+?)(?=; h = |$)", m.group(1)):
        for name, n in re.findall(r"(\w+) (\d+)", hm.group(2)):
            assert name in full.index, f"модель {name} из текста «Ключи» не найдена в M17_ALL"
            assert int(full.loc[name, int(hm.group(1))]) == int(n), f"число строк {name} h = {hm.group(1)} в тексте ≠ M17_ALL ({n} против {full.loc[name, int(hm.group(1))]})"
            seen += 1
    assert seen >= 9, "в тексте «Ключи» разобрано меньше 9 чисел строк (3 горизонта × har_pr, lstm, gru)"


def test_static_claim_lstm_gru_start_on_23rd_day_matches_data(files):
    A, _, _, md = files
    _static_claims_ok(A, md)


def test_static_claims_mutants_caught(files):
    """Подложенные утверждения: старая фраза о 23-м дне и подменённое число строк обязаны падать (иначе проверка на реальном тексте — пустая)."""
    A, _, _, md = files
    assert caught_assert(_static_claims_ok, A, md + " Ряды LSTM/GRU начинаются с 23-го дня 2017 года (без первых 22 дней).")
    n = int(A[(A.window == "full") & (A.model == "lstm") & (A.h == 1)].n_rows.iloc[0])
    assert f"lstm {n}" in md
    assert caught_assert(_static_claims_ok, A, md.replace(f"lstm {n}", f"lstm {n - 22}", 1))
    assert caught_assert(_static_claims_ok, A, md.replace("Число строк full", "Число строк", 1))


def caught_assert(fn, *a) -> bool:
    try:
        fn(*a)
    except AssertionError:
        return True
    return False


def test_own_printed_comparison_only_in_y2019_for_gjr_lstm_gru(files):
    A, *_ = files
    s = A[A.model.isin(["gjr", "lstm", "gru"]) & (A.window != "test2019")]
    assert (s[s.window == "y2019"].own_status == "ок").all()
    assert (s[s.window != "y2019"].own_status == "нет печатного ряда на этом окне").all()


def test_mutant_md_prints_d1_in_m17_column_is_caught(files):
    A, _, _, md = files
    tm = H.real("m17_table")
    # столбцы М17 и D1 в основной таблице поменяны местами: `--check` такой мутант не видит (пересборка своя), тест по столбцам — видит
    m = H.mutant("m17_table", ("**{_f(r['M17'])}** | {_f(r['D1'])}", "**{_f(r['D1'])}** | {_f(r['M17'])}"), tag="md_swap")
    res = tm.build()
    bad = m.render_md(res)
    assert bad != md
    md_props(md, A)
    with pytest.raises(AssertionError, match="в столбце М17"):
        md_props(bad, A)
