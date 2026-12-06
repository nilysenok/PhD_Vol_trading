"""HARJ-CENTR, T11: соседи клетки — число и состав на известном примере (у K11.Jl15 — 12): степень ± 0,0125; окно ± 3 месяца; `k_up` — соседнее значение ряда 0,8; 0,9; 1,0; 1,05; 1,1; 1,25; 1,5; добавление или удаление одного лага
из {1, 2, 3, 5, 10, 22} (J_t остаётся: набор после удаления может быть пустым). Края ряда и степень 1,0. Доли в ±2 % и ±3 % — по посчитанным соседям, граница включается. Мутанты: шаг степени 0,025; шаг окна 6; ряд k_up без 1,05;
удаление лага запрещено; граница ±2 % без включения."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_centr import ct_sosedi as N, ct_spec as S, ct_vybor as V
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant

NM = "models_v2.gl3v.harj_centr.ct_sosedi"
BASE = S.BASE_KEY
BASE_NEIGHBORS = {(0.6125, (1, 5), 66, 1.0), (0.6375, (1, 5), 66, 1.0), (0.625, (1, 5), 63, 1.0), (0.625, (1, 5), 69, 1.0), (0.625, (1, 5), 66, 0.9), (0.625, (1, 5), 66, 1.05),
                  (0.625, (5,), 66, 1.0), (0.625, (1,), 66, 1.0), (0.625, (1, 2, 5), 66, 1.0), (0.625, (1, 3, 5), 66, 1.0), (0.625, (1, 5, 10), 66, 1.0), (0.625, (1, 5, 22), 66, 1.0)}


def check_base(Nm) -> None:
    got = [Nm.rk(k) for _, k in Nm.neighbors(BASE)]
    assert len(got) == 12 and set(got) == {Nm.rk(k) for k in BASE_NEIGHBORS}, sorted(set(got) ^ {Nm.rk(k) for k in BASE_NEIGHBORS})


def test_k11_jl15_has_twelve_known_neighbors():
    check_base(N)


def test_edges_and_empty_lag_set():
    axes = lambda key: sorted(a for a, _ in N.neighbors(key))  # noqa: E731
    low = N.neighbors((0.6, (), 66, 0.8))
    assert len(low) == 2 + 2 + 1 + 6 and not any(k[1] for a, k in low if a.startswith("−л")) and (0.625, (), 66, 0.8) not in [k for _, k in low]
    up = N.neighbors((1.0, (1, 2, 3, 5, 10, 22), 66, 1.5))
    assert len(up) == 1 + 2 + 1 + 6 and (0.9875, (1, 2, 3, 5, 10, 22), 66, 1.5) in [N.rk(k) for _, k in up]
    one = [k for a, k in N.neighbors((0.625, (1,), 66, 1.0)) if a == "−л1"]
    assert one == [(0.625, (), 66, 1.0)]  # J_t остаётся: набор после удаления пуст по лагам
    assert not [a for a in axes((0.625, (1,), 66, 1.02)) if a.startswith("k")]  # значения нет в ряду — соседей по k_up нет
    assert len(N.neighbors((0.625, (1,), 2, 1.0))) == 2 + 1 + 2 + 5 + 1  # окно 2 − 3 < 1: нет


def mk_df(rows: list) -> pd.DataFrame:
    """STUPENI-подобная таблица: (id, key, [шесть отклонений])."""
    out = []
    for cid, (f, lagi, w, k), dev in rows:
        out.append({"id": cid, "krug": 12, "forma": f, "lagi": "-".join(map(str, lagi)), "okno_mes": w, "k_up": k, **dict(zip(N.DEV_COLS, dev))})
    return pd.DataFrame(out)


def check_shares(Nm) -> None:
    df = mk_df([("K12.a", (0.6125, (1, 5), 66, 1.0), [1.0, -2.0, 0.5, 0.0, 0.0, 0.0]),  # граница ±2 включается
                ("K12.b", (0.6375, (1, 5), 66, 1.0), [2.5, 0.0, 0.0, 0.0, 0.0, 0.0]),  # в ±3, не в ±2
                ("K12.c", (0.625, (5,), 66, 1.0), [3.5, 0.0, 0.0, 0.0, 0.0, 0.0]),  # вне ±3
                ("K12.base", BASE, [1.76, -2.0, -2.0, 1.18, -1.49, 1.84])])
    comp = Nm.computed(df)
    rows = Nm.rows_of(BASE, comp)
    sm = Nm.summary(rows)
    assert (sm["vsego"], sm["poschitano"], sm["v2"], sm["v3"]) == (12, 3, 1, 2), sm
    assert abs(sm["dolya2"] - 1 / 3) < 1e-12 and abs(sm["dolya3"] - 2 / 3) < 1e-12 and len(sm["ne_poschitano"]) == 9


def test_shares_in_2_and_3_percent_known_example():
    check_shares(N)


def test_summary_without_counted_neighbors_is_zero_share():
    sm = N.summary(N.rows_of(BASE, N.computed(mk_df([("K12.base", BASE, [0.0] * 6)]))))
    assert sm["poschitano"] == 0 and sm["dolya2"] == 0.0 and len(sm["ne_poschitano"]) == 12


def test_table_text_lists_not_counted():
    txt = N.table_text("K11.Jl15", N.rows_of(BASE, N.computed(mk_df([("K12.a", (0.6125, (1, 5), 66, 1.0), [1.0] * 6)]))))
    assert "соседи K11.Jl15: всего 12, посчитано 1" in txt and "в ±2 %: 1 из 1" in txt and "L6375.J1-5.W66.U100" in txt


def test_key_of_id_and_base():
    assert S.key_of_id("K12.L6250.J1-5.W66.U100") == BASE and S.key_of_id("K12.L6000.J0.W60.U080") == (0.6, (), 60, 0.8) and S.key_of_id("K11.Jl15") == BASE


def test_tie_break_prefers_higher_share_then_fewer_lags_then_closer_to_base():
    """Правило выбора п. 4: D отличается меньше чем на 0,10 п.п. → доля соседей в ±2 %, затем меньше лагов, затем ближе к K11.Jl15."""
    rows = [("K12.x", (0.6125, (1, 5), 66, 1.0), [1.0] * 6), ("K12.y", (0.625, (1, 5), 63, 1.0), [1.0] * 6), ("K12.z", (0.625, (2,), 66, 1.0), [1.0] * 6)]
    df = mk_df(rows).assign(**{"D_%": [1.00, 1.05, 1.08], "planka": ["2", "1", "1"], "D_B_%": 1.0})
    sel = V.select(df, N.computed(df))
    assert sel["kand"]["id"] in {"K12.x", "K12.y", "K12.z"} and len(sel["group"]) == 3
    far = df.assign(**{"D_%": [1.00, 1.25, 1.08], "planka": "2"})
    assert [g["id"] for g in V.select(far, N.computed(far))["group"]] and V.select(far, N.computed(far))["kand"]["id"] != "K12.y"  # K12.y дальше 0,10 — вне группы
    none = df.assign(planka="нет")
    assert V.select(none, N.computed(none))["kand"] is None


def pick(rows: list, extra: list = ()) -> str:
    """Кандидат среди `rows` = (id, ключ, D); `extra` — посчитанные клетки-соседи вне выбора (id, ключ, отклонения)."""
    df = mk_df([(i, k, [1.0] * 6) for i, k, _ in rows]).assign(**{"D_%": [d for _, _, d in rows], "planka": "1", "D_B_%": 1.0})
    comp = N.computed(pd.concat([df, mk_df(list(extra))], ignore_index=True) if extra else df)
    return V.select(df, comp)["kand"]["id"]


def test_tie_break_order_share_then_lags_then_axes_then_d():
    A, B = (0.6125, (1, 5), 66, 1.0), (0.7, (1, 5), 66, 1.0)
    base_ok = [("K11.Jl15", BASE, [1.0] * 6)]
    assert pick([("A", A, 1.05), ("B", B, 1.00)], base_ok) == "A"  # у A посчитан сосед (базовая) в ±2 % → доля выше, хотя D больше на 0,05
    assert pick([("A", A, 1.05), ("B", B, 1.00)], [("K11.Jl15", BASE, [2.5] * 6)]) == "A"  # сосед A только в ±3 %: доля в ±2 % равна нулю у обоих → по доле в ±3 %
    assert pick([("A", A, 1.05), ("B", B, 1.00)], [("K11.Jl15", BASE, [3.5] * 6)]) == "B"  # сосед A вне ±3 %: доли равны → лаги и оси равны → меньшая D
    assert pick([("C", (0.7, (1, 5), 66, 1.0), 1.00), ("E", (0.7, (1,), 66, 1.0), 1.05)]) == "E"  # доли равны (0) → меньше лагов
    assert pick([("F", (0.65, (1, 5), 66, 1.0), 1.05), ("G", (0.65, (1, 5), 63, 1.0), 1.00)]) == "F"  # лаги равны → ближе к K11.Jl15 по числу осей
    assert pick([("H", (0.7, (1, 5), 66, 1.0), 1.05), ("J", (0.65, (1, 5), 66, 1.0), 1.00)]) == "J"  # всё равно (одна ось, два лага, доли нули) → меньшая D
    assert pick([("K", (0.7, (1, 5), 66, 1.0), 1.00), ("L", (0.7, (2,), 66, 1.0), 1.20)]) == "K"  # L вне группы (разность 0,20 ≥ 0,10)


def test_mutant_lambda_step_caught():
    assert killed_assert(check_base, load_mutant(NM, "STEP_F, STEP_W = 0.0125, 3", "STEP_F, STEP_W = 0.025, 3", "sf"))


def test_mutant_window_step_caught():
    assert killed_assert(check_base, load_mutant(NM, "STEP_F, STEP_W = 0.0125, 3", "STEP_F, STEP_W = 0.0125, 6", "sw"))


def test_mutant_kup_axis_missing_caught():
    assert killed_assert(check_base, load_mutant(NM, "if abs(x - k) < 1e-9), None)", "if abs(x - k) < 1e-9 and x > 1.0), None)", "kup"))
    assert S.KUP_ROW == (0.8, 0.9, 1.0, 1.05, 1.1, 1.25, 1.5)


def test_mutant_no_lag_removal_caught():
    assert killed_assert(check_base, load_mutant(NM, "    out += [(f\"−л{x}\", (f, tuple(y for y in lagi if y != x), w, k)) for x in lagi]\n", "", "norem"))


def test_mutant_boundary_2_percent_excluded_caught():
    m = load_mutant("models_v2.gl3v.harj_centr.ct_metr", "return all(abs(v) <= limit + EPS_BAND for v in devs)", "return all(abs(v) < limit for v in devs)", "b2")
    assert not m.within([2.0], 2.0) and N.M.within([2.0], 2.0)
