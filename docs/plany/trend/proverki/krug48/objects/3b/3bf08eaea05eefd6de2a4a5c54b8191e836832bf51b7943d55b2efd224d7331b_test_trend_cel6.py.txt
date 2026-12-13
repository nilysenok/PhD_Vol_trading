"""Т-004, Л24: круг 6 и исправленная доля прибыльных дней — известные ответы на синтетике: wr_t (бумага без дней в позиции не входит в среднее; бумага с днями в позиции входит, в том числе без
прибыльных дней), «внутренняя» точка решётки, выбор контраста (а), K_t по соседям решётки круга 6, дописывание столбцов в реестр и `vorota_dop.csv`, ворота для точки круга 6.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): wr_t считает бумагу без позиции нулём; wr_t выбрасывает бумагу с убыточными днями; знак отставания
доли прибыльных дней перепутан; «внутренней» считается крайняя точка сетки; K_t берёт соседей другого семейства или основы; контраст (а) выбирается среди всех точек. Тест в сеть и к данным ≥ 2022 не ходит."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc6 as DOC6  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_grid6 as G6  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel3 import gate_kw  # noqa: E402

N = 40


def wide(cols):
    """Wide на 40 днях: cols {индекс бумаги: (позиция дня, массив доходности дня)}; остальные бумаги отсутствуют; комиссий нет (кроме входа)."""
    P, Gm, Mk, z = np.zeros((N, M.NT)), np.zeros((N, M.NT)), np.zeros((N, M.NT), bool), np.zeros((N, M.NT))
    for j, (pos, g) in cols.items():
        P[:, j], Gm[:, j], Mk[:, j] = pos, g, True
    return M.Wide(dates=np.arange(np.datetime64("2022-01-03"), np.datetime64("2022-01-03") + N), P=P, G=Gm, C=z, Ct=z, E=z, M=Mk)


WIN3 = wide({0: (1.0, np.full(N, 0.01)), 1: (0.0, np.zeros(N)), 2: (1.0, np.full(N, -0.01))})    # AFLT: все дни прибыльные; ALRS: ни разу не в позиции; SBER: в позиции, все дни убыточные
ALL = np.ones(N, bool)


# ───────────── wr_t: известный ответ и мутации ─────────────
def check_wr_known():
    old, new = W.wr_pair(WIN3, ALL)
    assert abs(old - 100 / 3) < 1e-9                                      # прежнее: бумага без позиции входит нулём
    assert abs(new - 50.0) < 1e-9                                         # исправленное: ALRS не входит, SBER (дни в позиции, все убыточные) входит нулём


def test_wr_t_excludes_ticker_without_position_and_keeps_losing_one():
    check_wr_known()
    assert W.wr_t(WIN3, ALL) == 50.0
    assert W.wr_t(wide({0: (1.0, np.full(N, 0.01))}), ALL) == W.wr_pair(wide({0: (1.0, np.full(N, 0.01))}), ALL)[0] == 100.0     # без отбора (все торгуют) wr_t = wr


def test_wr_t_empty_tape_is_zero_not_nan():
    w = wide({0: (0.0, np.zeros(N)), 1: (0.0, np.zeros(N))})              # пустая лента: ни одна бумага не в позиции
    assert W.wr_t(w, ALL) == 0.0 and W.lag_wr_t("S3", 0.0) == 1.0         # хуже всего, не NaN


def test_mutant_wr_t_counts_ticker_without_position_as_zero(monkeypatch):
    monkeypatch.setattr(W, "in_position", lambda w, rows, j: True)
    assert caught(check_wr_known)


def test_mutant_wr_t_drops_ticker_with_losing_days(monkeypatch):
    monkeypatch.setattr(W, "in_position", lambda w, rows, j: bool((w.G[rows & w.M[:, j], j] > 0).any()))
    assert caught(check_wr_known)


def check_lag_known():
    c = W.columns_of("S3", 41.28, 0.05, 0.10, 0.0)                         # цель 51,6: (51,6 − 41,28)/51,6 = 0,2
    assert abs(c["lag_wr_t"] - 0.2) < 1e-12 and abs(c["mera_t"] - 0.2) < 1e-12
    c = W.columns_of("S3", 60.0, 0.05, 0.10, 0.0)                          # выше цели — отставания нет
    assert c["lag_wr_t"] == 0.0 and abs(c["mera_t"] - 0.10) < 1e-12


def test_lag_wr_t_known_and_mutant_with_swapped_sign(monkeypatch):
    check_lag_known()
    monkeypatch.setattr(W, "lag_wr_t", lambda s, x: max(0.0, (x - M.TARGETS[s]["wr"]) / M.TARGETS[s]["wr"]))
    assert caught(check_lag_known)


# ───────────── сетка, соседи, «внутренняя» точка ─────────────
def test_grid6_counts_names_and_neighbours_stay_inside_lattice():
    pts = G6.krug6()
    fam = {f: sum(p.fam == f for p in pts) for f in ("AA", "AB", "AC")}
    allold = set(G4.all_by_name4()) | {x for x in G6.all_by_name6() if x not in {p.name for p in pts}}
    assert len(pts) == 111 and fam == {"AA": 57, "AB": 36, "AC": 18} and len({p.name for p in pts}) == 111 and not ({p.name for p in pts} & allold)
    assert G6.EXISTING4 <= set(G4.all_by_name4()) and len(G6.EXISTING4) == 12
    known = {p.name for p in pts} | G6.EXISTING4
    for p in pts:
        a = p.name.split("+")[0].split("-")
        assert p.name.endswith("wNu") and "+lm63top" in p.name and R4.is_nw(p)
        for q in G6.neighbours_names(p.name):
            b = q.split("+")[0].split("-")
            assert q in known and a[:2] == b[:2] and (a[0] == "S4" or a[3] == b[3]) and q.split("+")[1].startswith("lm63top")   # тот же ТФ (или F) и тип выхода M; отбор 63 сессии


def test_neighbours_known_for_interior_and_corner_points():
    n = "S4-H4-p40-m3-L-f0+lm63top3wNu"                                    # узел круга 4, внутри решётки: шесть соседей (p, m, число бумаг — по обе стороны)
    assert sorted(G6.neighbours_names(n)) == sorted(["S4-H4-p20-m3-L-f0+lm63top3wNu", "S4-H4-p80-m3-L-f0+lm63top3wNu", "S4-H4-p40-m2-L-f0+lm63top3wNu",
                                                      "S4-H4-p40-m4-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top2wNu", "S4-H4-p40-m3-L-f0+lm63top4wNu"])
    assert len(G6.neighbours_names("S4-H4-p20-m2-L-f0+lm63top2wNu")) == 3     # угол решётки: по одному соседу на ось


def test_inner_flag_known_answers():
    inner = {p.name for p in G6.krug6() if G6.is_inner(p.name)}
    assert inner == {"S4-H4-p40-m4-L-f0+lm63top3wNu", "S4-H1-p100-m6-L-f0+lm63top3wNu", "S3-H1-N50-MN2-L-f0+lm63top3wNu", "S3-H1-N100-MN-L-f0+lm63top3wNu",
                     "S3-H4-N40-MN-L-f0+lm63top3wNu", "S3-H4-N40-MN2-L-f0+lm63top3wNu"}
    assert not G6.is_inner("S4-H4-p20-m3-L-f0+lm63top3wNu") and not G6.is_inner("S4-H4-p40-m3-L-f0+lm63top2wNu")      # край по p; край по числу бумаг
    assert not any(G6.is_inner(p.name) for p in G6.krug6() if p.fam == "AC")                                          # у AC по m и N канала два значения


def lattice_inner(items, orders, patched=False):
    nb, inner = {}, {}
    G6._lattice(nb, inner, items, orders)
    return inner


def check_inner_3x3():
    items = [((i, j), f"n{i}{j}") for i in (1, 2, 3) for j in (1, 2, 3)]
    inner = lattice_inner(items, [[1, 2, 3], [1, 2, 3]])
    assert [n for n, v in inner.items() if v] == ["n22"]                  # внутренняя — только центр решётки 3 × 3
    assert not lattice_inner([((i, 1), f"m{i}") for i in (1, 2)], [[1, 2], None])["m1"]


def test_inner_known_and_mutant_border_counts_as_inner(monkeypatch):
    check_inner_3x3()

    def bad(nb, inner, items, orders):
        G6.G2._link(nb, items, orders)
        for co, nm in items:
            inner[nm] = all(0 <= o.index(co[ax]) <= len(o) - 1 for ax, o in enumerate(orders) if o is not None)
    monkeypatch.setattr(G6, "_lattice", bad)
    assert caught(check_inner_3x3)


# ───────────── K_t по соседям решётки круга 6 ─────────────
P0 = "S4-H4-p20-m2-L-f0+lm63top2wNu"
NB0 = ["S4-H4-p40-m2-L-f0+lm63top2wNu", "S4-H4-p20-m3-L-f0+lm63top2wNu", "S4-H4-p20-m2-L-f0+lm63top3wNu"]


def check_kt_known():
    names, old = [p.name for p in G6.krug6()], sorted(G6.EXISTING4)
    mera = {n: 9.0 for n in names + old}
    mera[P0] = 0.1
    mera.update(zip(NB0, (0.2, 0.3, 0.4)))
    df6 = pd.DataFrame({"name": names, "mera": [mera[n] for n in names], "mera_t": [mera[n] for n in names], "sharpe": 1.0, "sharpe_h1": 1.0, "sharpe_h2": 1.0, "sharpe_next": 1.0})
    prev = pd.DataFrame({"name": old, "mera": 9.0, "mera_t": 9.0})
    r = R6.add_k6(df6, prev).set_index("name").loc[P0]
    assert abs(r["K_t"] - 0.25) < 1e-12 and abs(r["K"] - 0.25) < 1e-12 and r["admitted"]      # (0,1 + 0,2 + 0,3 + 0,4) / 4: точка и три соседа решётки


def test_kt_known_and_mutant_takes_neighbours_of_another_family(monkeypatch):
    check_kt_known()
    other = G6.neighbours_names("S3-H1-N100-MN-L-f0+lm63top3wNu")         # соседи точки S3 (другое семейство и основа)
    monkeypatch.setattr(G6, "neighbours_names", lambda n: other)
    assert caught(check_kt_known)


# ───────────── контраст (а) ─────────────
def row(name, strat, krug, k, num, adm=True):
    return {"name": name, "strat": strat, "krug": krug, "K_t": k, "num": num, "admitted": adm, "fam": "AA"}


S3I, S3I2, S3E = "S3-H1-N100-MN-L-f0+lm63top3wNu", "S3-H4-N40-MN-L-f0+lm63top3wNu", "S3-H1-N25-MN-L-f0+lm63top2wNu"        # внутренние и краевая круга 6
S4I, S4I2, S4E = "S4-H1-p100-m6-L-f0+lm63top3wNu", "S4-H4-p40-m4-L-f0+lm63top3wNu", "S4-H1-p200-m4-L-f0+lm63top2wNu"
S3O, S4O = "S3-H1-N50-MN-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top3wNu"                                              # узлы круга 4 (в решётке внутренние, в контраст (а) не идут)


def contrast_df(adm_s4i=True):
    return pd.DataFrame([row(S3O, "S3", 4, 0.001, 1), row(S4O, "S4", 4, 0.001, 2), row(S3E, "S3", 6, 0.01, 3), row(S4E, "S4", 6, 0.01, 4), row(S3I, "S3", 6, 0.03, 5),
                         row(S3I2, "S3", 6, 0.055, 6), row(S4I, "S4", 6, 0.04, 7, adm_s4i), row(S4I2, "S4", 6, 0.06, 8)])


def check_contrast():
    nm = DOC6.named6(contrast_df())
    assert nm[DOC6.ROLE_MAIN] == (S3O, S4O)                               # главный — лучшие по K_t среди всех точек с соседями
    assert nm[DOC6.ROLE_A] == (S3I, S4I)                                  # (а) — лучшая по сумме K_t пара внутренних точек круга 6 (не краевая и не узел круга 4)


def test_contrast_a_picks_best_inner_pair_skips_opened_and_not_admitted(monkeypatch):
    check_contrast()
    assert DOC6.named6(contrast_df(), [(S3I, S4I)])[DOC6.ROLE_A] == (S3I, S4I2)                       # открывавшаяся пара пропускается — следующая
    assert DOC6.named6(contrast_df(adm_s4i=False))[DOC6.ROLE_A] == (S3I, S4I2)                        # недопущенная внутренняя точка не берётся
    d = contrast_df()
    only = d[d["name"].isin([S3I, S4I])]                                                              # единственная пара — внутренняя: главный совпал с (а), дважды не называется
    assert DOC6.named6(only) == {DOC6.ROLE_MAIN: (S3I, S4I)} and DOC6.absent6(only) == "пара совпала с главным либо уже открывалась"
    assert DOC6.absent6(d[~d["name"].isin([S3I, S3I2, S4I, S4I2])]) == "допущенных внутренних точек круга 6: S3 0, S4 0"       # внутренних точек нет — причина названа
    monkeypatch.setattr(G6, "is_inner", lambda n: True)                   # мутация: внутренней считается любая точка
    assert caught(check_contrast)


def test_opened_list_is_frozen_in_code():
    assert len(DOC6.OPEN5) == 3 and V.OPENED_BEFORE[6] == 10 and ("S3-H1-N50-MN-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top1wNu") in DOC6.OPEN5
    assert {x for pair in DOC6.OPEN5 for x in pair} <= set(G6.all_by_name6())


def test_f_points_do_not_share_cache_key_with_plain_h1_points():
    f = [p for p in G6.krug6() if p.name == "S4-F-p10-m3-L-f0+lm63top2wNu"][0]
    plain = G4._pt(("S4", "H1", 10, 3, "f0"), "M", 2, "x", "", 63)
    assert R4.base_key(f) != R4.base_key(plain) and R4.base_key(plain) == ("S4", "H1", 10, 3, "f0")


# ───────────── реестр: дописывание столбцов, реальные инварианты ─────────────
def test_add_columns_keeps_old_text_and_refuses_repeat(tmp_path):
    p = tmp_path / "r.csv"
    p.write_bytes(b"num,name,x\n1,a,0.5\n2,\"b,c\",0.25\n")
    before = p.read_bytes()
    W.add_columns(p, {"wr_t": {"a": 50.0, "b,c": 40.0}, "K_t": {"a": 0.1, "b,c": 0.2}})
    got = p.read_bytes()
    assert got.split(b"\n")[0] == b"num,name,x,wr_t,K_t" and got.split(b"\n")[1] == b"1,a,0.5,50,0.1" and got.split(b"\n")[2] == b"2,\"b,c\",0.25,40,0.2"
    assert all(n.startswith(o) for o, n in zip(before.split(b"\n")[1:], got.split(b"\n")[1:]))        # текст прежних столбцов не изменился
    with pytest.raises(SystemExit):
        W.add_columns(p, {"wr_t": {"a": 1.0, "b,c": 1.0}})                                            # повтор — отказ


def test_real_registry_new_columns_are_consistent():
    full = R.read_reestr()                                                                            # реестр только дописывается: проверяем круги 1–6 (номера 1–823), позднее — не наше
    assert len(full) >= 823 and sorted(full["num"][full["num"] <= 823]) == list(range(1, 824))
    df = full[full["num"] <= 823]
    assert len(df) == 823 and list(df["num"]) == list(range(1, 824)) and int((df["krug"] == 6).sum()) == 111
    assert max(abs(df["mera_t"] - df[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) < 1e-9
    assert max(abs(df["K_t"] - df["name"].map(W.k_t_all(df)))) < 1e-9
    old = df.assign(mera_t=df["mera"])                                                                # на прежней мере те же соседи воспроизводят прежний K всех строк
    assert max(abs(df["K"] - df["name"].map(W.k_t_all(old)))) < 1e-9
    allp = G6.all_by_name6()
    sel = np.array([bool(getattr(allp[n], "o", lambda k: 0)("top") or getattr(allp[n], "o", lambda k: 0)("prof")) for n in df["name"]])
    assert (df.loc[~sel, "wr_t"] - df.loc[~sel, "wr"]).abs().max() < 1e-9                              # без отбора все бумаги торгуют: wr_t = wr
    assert (df["wr_t"] >= df["wr"] - 1e-9).all()                                                      # исключённые бумаги имели 0: среднее по остальным не ниже прежнего


# ───────────── vorota_dop.csv: дописывание, строки открытий не теряются ─────────────
def save_pair(tmp, num, names):
    wc = {names[0]: wide({0: (1.0, np.full(N, 0.01)), 1: (0.0, np.zeros(N)), 2: (1.0, np.full(N, -0.01))}),
          names[1]: wide({0: (1.0, np.where(np.arange(N) % 2 == 0, 0.01, -0.01)), 1: (0.0, np.zeros(N))})}
    for nm, w in wc.items():
        R.save_series(tmp / "vorota" / str(num) / f"{nm}.parquet", w, w, V.WIN)


def vrow(num, s3_wr=100 / 3):
    r = {c: 0 for c in V.VCOLS} | {"num": num, "time": "t", "s3": "S3-X", "s4": "S4-X", "S3_wr": s3_wr, "S4_wr": 25.0, "S3_lag_sharpe": 0.3, "S3_lag_ret": 0.2, "S3_lag_dd": 0.1,
                                   "S4_lag_sharpe": 0.1, "S4_lag_ret": 0.0, "S4_lag_dd": 0.0, "S3_sharpe": 0.5, "S4_sharpe": 0.4}
    return r


def write_vorota(path, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=V.VCOLS)
        w.writeheader()
        w.writerows(rows)


def test_backfill_dop_adds_columns_keeps_dd_port_and_rows_added_by_openings(tmp_path):
    for n in (1, 2, 3):
        save_pair(tmp_path, n, ("S3-X", "S4-X"))
    write_vorota(tmp_path / "vorota.csv", [vrow(1), vrow(2)])
    (tmp_path / V.DOP_NAME).write_text("num,time,s3,s4,S3_dd_port,S4_dd_port\n2,t,S3-X,S4-X,-5.0,\n", encoding="utf-8")
    assert V.backfill_dop(tmp_path / "vorota.csv") == 2
    head, rows = V.read_dop(tmp_path / V.DOP_NAME)
    assert head == V.DOP_COLS + V.DOP_WRT and [r["num"] for r in rows] == ["1", "2"] and rows[1]["S3_dd_port"] == "-5.0"
    r = rows[0]                                                                                        # S3: wr_t 50 (ALRS не в позиции — не входит), S4: 50 (вторая бумага не в позиции)
    assert abs(float(r["S3_wr_t"]) - 50.0) < 1e-9 and abs(float(r["S4_wr_t"]) - 50.0) < 1e-9
    assert abs(float(r["S3_lag_wr_t"]) - (51.6 - 50.0) / 51.6) < 1e-9 and abs(float(r["S3_mera_t"]) - 0.3) < 1e-9 and abs(float(r["S4_mera_t"]) - 0.1) < 1e-9
    assert abs(float(r["mera_pair_t"]) - 0.3) < 1e-9 and int(r["planka_t"]) == M.planka(0.3, 0.5, 0.4) == 1
    write_vorota(tmp_path / "vorota.csv", [vrow(1), vrow(2), vrow(3)])                                 # открытие 3: своя строка в dop (только dd_port), затем дописывание
    V.write_dop(tmp_path / V.DOP_NAME, vrow(3), {"S3": {"dd_port": -7.0}, "S4": {}})
    assert V.backfill_dop(tmp_path / "vorota.csv") == 1
    head, rows = V.read_dop(tmp_path / V.DOP_NAME)
    assert [r["num"] for r in rows] == ["1", "2", "3"] and rows[2]["S3_dd_port"] == "-7.0" and rows[2]["mera_pair_t"] and rows[0]["S3_wr_t"] == r["S3_wr_t"]
    assert V.backfill_dop(tmp_path / "vorota.csv") == 0                                                # повтор ничего не меняет


def test_backfill_dop_refuses_when_series_does_not_reproduce_wr(tmp_path):
    save_pair(tmp_path, 1, ("S3-X", "S4-X"))
    write_vorota(tmp_path / "vorota.csv", [vrow(1, s3_wr=40.0)])
    with pytest.raises(SystemExit):
        V.backfill_dop(tmp_path / "vorota.csv")
    assert not (tmp_path / V.DOP_NAME).exists()                                                        # ничего не записано


# ───────────── ворота: точка круга 6 ─────────────
def test_gate_opens_circle6_pair_writes_wr_t_next_to_dd_port_and_keeps_vorota_format(tmp_path):
    p3_, p4_ = "S3-H1-N25-MN-L-f0+lm63top2wNu", "S4-H1-p50-m4-L-f0+lm63top2wNu"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n05.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    assert list(V.read_rows(tmp_path / "vorota.csv")[0]) == V.VCOLS and row["num"] == 1 and "S3_dd_port" in row            # формат vorota.csv не менялся
    dop = V.read_rows(tmp_path / V.DOP_NAME)
    assert len(dop) == 1 and dop[0]["s3"] == p3_ and float(dop[0]["S3_wr_t"]) >= float(row["S3_wr"]) - 1e-9 and float(dop[0]["S4_wr_t"]) >= float(row["S4_wr"]) - 1e-9
    assert float(dop[0]["mera_pair_t"]) == max(float(dop[0]["S3_mera_t"]), float(dop[0]["S4_mera_t"])) and dop[0]["planka_t"] != ""
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p3_}.parquet")
    assert q["date"].min() >= pd.Timestamp("2022-01-03") and q["scale"].iloc[0] == 8.5
    with pytest.raises(SystemExit):
        V.open_pair(p3_, p4_, **gate_kw(tmp_path))                                                     # повторное открытие — отказ
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N25-MN-L-f0+lm63top9wNu", p4_, **gate_kw(tmp_path))                         # нет такой точки


def test_dannye_helper_untouched_tickers_list():
    assert len(D.TICKERS) == M.NT == 17
