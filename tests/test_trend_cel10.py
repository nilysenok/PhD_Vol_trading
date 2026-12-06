"""Т-005, Л32: круг 10 — дивидендные правила `dv` и `exd` на точках-основах кругов 4–8 (отбор `lm63`, двойной моментум, `J252`, `sw200`, `cf…`, `atr…`): известный ответ на синтетике, сетка (DA, DB, DC, DE),
реестр (прежние 1154 строки равны коммиту 0fffaa785, круг 10 дописан), названные кандидаты, `--check`, `--vorota` для точки круга 10 (на синтетике, ворот не открываем).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): `dv` меняет позиции основы; `exd` получает дивиденд; `exd` возвращается в день отсечки по открытию; отбор под `exd` считается
по скорректированным ценам с заглядыванием за день отсечки; в реестре изменён K, порядок, допуск, стороны; пара, уже открытая, названа заново.
Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd10 as C10  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_doc10 as DOC10  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run10 as R10  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402

# ───────────── синтетика: шесть бумаг, одна выплата у бумаги E (самая сильная); день отсечки G ─────────────
TK = D.TICKERS[:6]
DRIFT = [0.004, 0.0035, 0.003, 0.0004, 0.0002, 0.0]                 # три сильнейшие (E, T1, T2) отделены от остальных: отбор «топ-3» устойчив
DRIFT_FLAT = [0.0, -0.002, -0.0025, -0.003, -0.0035, -0.004]       # E стоит ровно (сильнейшая по моментуму), остальные падают: у основы позиции нет
N_DAYS, G, SHARE, J = 520, 440, 0.04, 0                             # дней; индекс дня отсечки (первый день после последнего дня с дивидендом G − 1); дивиденд 4 % цены; колонка E


def synth(flat=False, seed=7, share=SHARE):
    """(рынок, свод, дивиденд на акцию): цена E в день G падает на размер дивиденда (сырой ряд), реестр — в дне G + 1 (последний день с дивидендом — G − 1, T+2)."""
    r = np.random.default_rng(seed)
    closes = {t: 100 * np.exp(np.cumsum(((DRIFT_FLAT if flat else DRIFT)[i]) + 0.004 * r.normal(size=N_DAYS))) for i, t in enumerate(TK)}
    if flat:
        closes[TK[J]] = np.full(N_DAYS, 100.0)
    e = closes[TK[J]]
    d = share * e[G - 1]
    e[G:] *= 1 - d / e[G - 1]
    idx = np.mean([c / c[0] for c in closes.values()], axis=0)
    mk, _ = mk3_from(closes, idx)
    cal = mk.cal["D"]
    svod = pd.DataFrame([(TK[J], pd.Timestamp(cal[G + 1]), d, pd.Timestamp(cal[G - 30]), 1, 1)], columns=DIV.COLS)
    return mk, svod, d


def runs(name, flat=False, share=SHARE):
    """(основа, `dv`, `dv` next, `exd`, `exd` next, мир) для точки-основы name: те же функции, что у счёта круга 10 (`cel_run10.wides10`)."""
    mk, svod, d = synth(flat, share=share)
    b = R9.Bundle(mk, "razrabotka", svod)
    src = G10.all_by_name10()[name]
    base = R8.wides8(mk, src)[0]
    dv = R10.wides10(b, G10.div_point(src, "dv", "DA"), None, {})
    ex = R10.wides10(b, G10.div_point(src, "exd", "DA"), None, {})
    return base, dv[0], dv[1], ex[0], ex[1], (mk, d)


POINTS = ["S3-H1-N50-MN-L-f0+lm63top3wNu",                            # отбор N сильнейших за 63 сессии
          "S3-H1-N50-MN-L-f0+dm63a63top3wNu",                         # двойной моментум
          "S4-Dh-p10-m4-J252",                                        # абсолютный моментум против ставки (без отбора бумаг)
          "S3-H1-N50-MN-L-f0+sw200top3wNu",                           # смена стороны по состоянию рынка (есть короткая)
          "S4-H1-p200-m4-L-f0+cf50x1+lm63top3wNu",                    # подтверждение S4 каналом S3
          "S4-H4-p40-m3-L-f0+atrMmed+lm63top3wNu"]                    # иной расчёт ATR и центра полосы


def check_rules(name, flat=False):
    """Известный ответ на синтетике. `dv`: позиции равны позициям основы на всех днях и бумагах, ряд доходности отличается только зачислением дивиденда E в день отсечки (после налога 13 %, по позиции
    на закрытии последнего дня с дивидендом). `exd`: до дня отсечки — позиции основы; в день отсечки позиции, дивиденда и падения нет в обоих исполнениях; возврат — со следующего дня (сигнал на закрытии
    дня отсечки, не раньше); остальные бумаги — как у основы (отбор тот же)."""
    base, dv, dvn, ex, exn, (mk, d) = runs(name, flat)
    assert np.array_equal(dv.P, base.P) and np.array_equal(dvn.P, base.P)                              # `dv` позиций основы не меняет
    diff = dv.G - base.G
    assert np.count_nonzero(diff[:, 1:]) == 0 and np.count_nonzero(diff[:G, J]) == 0 and np.count_nonzero(diff[G + 1:, J]) == 0   # зачисление — только у E и только в день отсечки
    if not flat:
        assert base.P[G - 1, J] > 0                                                                    # E держится на закрытии последнего дня с дивидендом: дивиденд есть
        want = base.P[G - 1, J] * np.log1p(DIV.DIV_NALOG * d / mk.bars["D"][TK[J]].c[G])
        assert diff[G, J] == pytest.approx(want, rel=1e-9) and want > 0
    assert np.array_equal(ex.P[:G], base.P[:G])                                                        # до дня отсечки — как у основы: отбор и сигнал без заглядывания вперёд
    assert ex.P[G, J] == 0 and exn.P[G, J] == 0 and ex.G[G, J] == 0 and exn.G[G, J] == 0              # в день отсечки: ни позиции, ни дивиденда, ни падения цены
    assert np.array_equal(ex.P[:, 1:], base.P[:, 1:]) and np.array_equal(exn.P[:, 1:], base.P[:, 1:])  # отбор считается как у основы: остальные бумаги те же
    if not flat:
        assert ex.P[G + 1, J] > 0                                                                      # возврат по сигналу на закрытии дня отсечки: со следующего дня


@pytest.mark.parametrize("name", POINTS)
def test_dividend_rules_on_selection_bases_known_answer(name):
    check_rules(name)


def test_dividend_rules_flat_event_ticker_no_position_before_cutoff():
    check_rules(POINTS[0], flat=True)


# ───────────── мутации ─────────────
def test_mutant_dv_changes_positions_of_the_base_is_caught(monkeypatch):
    check_rules(POINTS[0])
    real = DIV.with_dividends
    monkeypatch.setattr(DIV, "with_dividends", lambda mk, ev, adjust, tax=None: real(mk, ev, True, tax))   # мутация: `dv` считает сигнал на скорректированном ряду (как `dvs`)
    assert caught(check_rules, POINTS[0])


def test_mutant_exd_receives_the_dividend_is_caught(monkeypatch):
    monkeypatch.setattr(DIV, "event_masks", lambda mk, ev, kind: mk)                                    # мутация: правила отсечки нет — позиция идёт через отсечку и получает дивиденд
    assert caught(check_rules, POINTS[0])


def test_mutant_exd_returns_on_cutoff_day_at_open_is_caught(monkeypatch):
    real = DIV.event_masks

    def mutant(mk, ev, kind):
        m = real(mk, ev, kind)
        bars = {}
        for tf, per in m.bars.items():
            bars[tf] = {}
            for t, b in per.items():
                cm, e = b.cm.copy(), ev.get(t)
                if e is not None:
                    days = mk.bars["D"][t].days
                    g, ok = DIV.gap_index(days, e["cum"].values)
                    for gi in g[ok]:
                        cm[b.day == days[gi]] = 1.0                                                      # мутация: в день отсечки сигнал действует с первого бара (возврат по открытию)
                bars[tf][t] = replace(b, cm=cm)
        return replace(m, bars=bars)
    monkeypatch.setattr(DIV, "event_masks", mutant)
    assert caught(check_rules, POINTS[0])


def check_adjusted_selection(name):
    """Крупный дивиденд (30 % цены): на сырых ценах сильнейшая бумага E «падает» и выбывает из отбора и из позиции (основа и `dv` — те же позиции), а под `exd` сигнал и отбор считаются по прямо
    скорректированному ряду: E остаётся в отборе и в позиции через месяц после отсечки (кроме самого дня отсечки)."""
    base, dv, _, ex, _, _ = runs(name, share=0.30)
    late = slice(G + 45, G + 55)
    assert np.array_equal(dv.P, base.P) and (base.P[late, J] == 0).all()
    assert (ex.P[late, J] > 0).all() and ex.P[G, J] == 0


def test_exd_selection_and_signal_use_adjusted_series_and_mutant_with_raw_prices_is_caught(monkeypatch):
    check_adjusted_selection(POINTS[0])
    real = DIV.with_dividends
    monkeypatch.setattr(DIV, "with_dividends", lambda mk, ev, adjust, tax=None: real(mk, ev, False, tax))   # мутация: ряд для `exd` не скорректирован (сырые цены в сигнале и отборе)
    assert caught(check_adjusted_selection, POINTS[0])


def test_mutant_selection_under_exd_adjusts_series_one_day_early_is_caught(monkeypatch):
    check_rules(POINTS[0], flat=True)
    real = DIV.adjust_factor
    monkeypatch.setattr(DIV, "adjust_factor", lambda n, gaps, dps, cprev: real(n, [g - 1 for g in gaps], dps, cprev))     # мутация: поправка с последнего дня с дивидендом — ряд знает об отсечке на день раньше
    assert caught(check_rules, POINTS[0], True)


# ───────────── сетка ─────────────
def test_grid10_counts_names_families_and_sources():
    pts, allp = G10.krug10(), G10.all_by_name10()
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) and not set(names) & set(G9.all_by_name9())
    assert {f: len(G10.family_nodes(f)) for f in G10.FAMILY_RU10} == {"DA": 100, "DB": 20, "DC": 12, "DE": 24}      # перечень карточки: 156 сочетаний
    div = [p for p in pts if isinstance(p, G9.P9)]
    assert len(pts) - len(div) == len(G10.support_names()) and {p.name for p in pts[len(div):]} == set(G10.support_names())
    for p in div:                                                                                       # правило навешено на основу, а не скопировано: поля основы те же, имя — основа + правило
        s = allp[p.src]
        assert p.base == p.src and p.name == f"{p.src}+{p.r9}" and p.r9 in G10.RULES and p.strat == s.strat and p.wts == s.wts and p.o("top") == s.o("top") and p.tf == s.tf
        assert p.fam in G10.FAMILY_RU10 and p.dv == ("dv" if p.r9 == "dv" else "dvs")
    assert all(p.name in allp and not isinstance(p, G9.P9) for p in pts[len(div):])
    assert {p.name for p in div} >= {"S4-Dh-p10-m4-J252+dv", "S3-H1-N50-MN-L-f0+sw200top3wNu+exd"} and R10.sides_of(allp["S3-H1-N50-MN-L-f0+sw200top3wNu+dv"]) == "LS"
    assert G10.S3_PAIR in allp and allp[G10.S3_PAIR].strat == "S3" and all(allp[f"{s}+{r}"].strat == "S4" for s in G10.DE_S4 for r in G10.RULES)    # S3 партнёра и S4 перечня DE — точки кругов 1–10


def test_grid10_neighbours_follow_the_card():
    nb, s3 = G10.neighbours_names, "S3-H1-N50-MN-L-f0"
    assert nb(f"{s3}+lm63top4wNu+dv") == [f"{s3}+lm63top3wNu+dv", f"{s3}+lm63top6wNu+dv"]
    assert nb(f"{s3}+lm63top2wNu+exd") == [f"{s3}+lm63top3wNu+exd"] and nb(f"{s3}+dm63a126top3wNu+dv") == [f"{s3}+dm63a126top2wNu+dv", f"{s3}+dm63a126top4wNu+dv"]
    assert nb(f"{s3}+lm126top2wNu+exd") == [f"{s3}+lm126top3wNu+exd"]
    assert nb(f"{s3}+lm63top1wNu+dv") == [f"{s3}+lm63top2wNu+dv"] and f"{s3}+lm63top1wNu+dv" not in nb(f"{s3}+lm63top2wNu+dv")     # у top1 сосед top2; в обратную сторону связи нет
    s4 = "S4-H4-p40-m3-L-f0+atrMmed"
    assert nb(f"{s4}+lm63top3wNu+dv") == [f"{s4}+lm63top2wNu+dv", f"{s4}+lm63top4wNu+dv"]
    for n in ("S4-H1-p200-m4-L-f0+cf50x1+lm63top3wNu+dv", "S3-H1-N100-MN-L-f0+cfyx2+lm63top3wNu+exd", "S3-H1-N100-MN-L-f0+sq50+lm63top3wNu+exd", "S4-Dh-p10-m4-J252+dv", "S3-H1-N50-MN-L-f0+sw200top3wNu+exd"):
        assert nb(n) == []                                                                              # правила без числового параметра: K_k = мера точки
    for p in G10.krug10():
        for q in nb(p.name):
            assert q in G10.all_by_name10() and (p.name in nb(q) or p.name.endswith("lm63top1wNu+dv") or p.name.endswith("lm63top1wNu+exd"))


# ───────────── реестр ─────────────
SHA_FIRST_1155_LINES = "1e212067ba644e74c4b2bba427a968ba7fe56b6d16a7d4b146a9c4fcd70d8f87"       # sha256 заголовка и строк 1–1154 реестра в коммите 0fffaa785


def test_reestr_first_1154_rows_are_those_of_commit_0fffaa785_and_circle10_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    assert hashlib.sha256(b"\n".join(raw[:1155]) + b"\n").hexdigest() == SHA_FIRST_1155_LINES          # прежние 1154 строки (с заголовком) не менялись
    git = subprocess.run(["git", "show", "0fffaa785:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert R.REESTR.read_bytes().startswith(git.stdout)                                             # то же, побайтно, против самого коммита
    df = R.read_reestr(last_krug=10)
    d9, d10 = R10.split10(df)
    assert (d9["krug"] <= 9).all() and (d10["krug"] == 10).all()
    if len(d10):
        n9 = len(d9)
        assert list(d10["name"]) == [p.name for p in G10.krug10()] and list(d10["num"]) == list(range(n9 + 1, n9 + len(d10) + 1))
        assert d10[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and set(d10["fam"]) >= set(G10.FAMILY_RU10)


def test_check10_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr(last_krug=10)
    df9, d10 = R10.split10(df)
    assert not len(d10) or C10.check10(df) == []
    if not len(d10):
        return
    assert C10.check_reestr10(df9, d10) == []
    k = d10.copy()
    k.loc[k.index[3], "K"] += 0.01
    assert C10.check_reestr10(df9, k)                                                                   # мутант: K не по соседям
    assert C10.check_reestr10(df9, d10.iloc[::-1])                                                      # мутант: порядок строк не равен сетке
    a = d10.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C10.check_reestr10(df9, a)                                                                   # мутант: допуск не по правилу
    s = d10.copy()
    s.loc[s["name"] == "S3-H1-N50-MN-L-f0+sw200top3wNu+dv", "sides"] = "L"
    assert C10.check_reestr10(df9, s)                                                                   # мутант: у точки с короткой стороной стоит «L»


# ───────────── названные кандидаты ─────────────
def test_select10_skips_opened_pairs_and_ranked_requires_neighbours():
    df = R.read_reestr(last_krug=10)
    if not (df["krug"] == 10).any():
        pytest.skip("круг 10 не посчитан")
    op = DOC10.opened10()
    assert len(op) == 29 == V.OPENED_BEFORE[10]
    nm, notes, de = DOC10.select10(df, op)
    st = {x["s4"]: x["status"] for x in de}
    assert len(de) == 2 * len(G10.DE_S4) and st["S4-H4-p40-m3-L-f0+lm63top3wNu+exd"] == "пара уже открыта"
    assert not (set(nm.values()) & set(map(tuple, op))) and len(set(nm.values())) == len(nm)           # открытые пары и повторы не называются
    assert all(pair[0] == G10.S3_PAIR for role, pair in nm.items() if role.startswith("семейство DE"))
    assert {x["s4"] for x in de if x["status"] == "кандидат"} == {p[1] for r, p in nm.items() if r.startswith("семейство DE")}
    nm0, _, de0 = DOC10.select10(df, ())
    assert {x["s4"]: x["status"] for x in de0}["S4-H4-p40-m3-L-f0+lm63top3wNu+exd"] == "кандидат"       # без списка открытых пара названа бы — пропуск работает
    for strat in ("S3", "S4"):
        r = DOC10.ranked(df, strat)
        assert (r["admitted"]).all() and all(DOC10.has_nb(n, int(k)) for n, k in zip(r["name"], r["krug"]))
    assert "S4-Dh-p10-m4-J252+dv" not in set(DOC10.ranked(df, "S4")["name"])                            # точка без соседей в главный вариант не идёт (K_k = её мера)
    assert DOC10.DOC10.read_text(encoding="utf-8") == DOC10.build(df)


# ───────────── `--vorota` для точки круга 10 (синтетика; на данных не запускается) ─────────────
from test_trend_cel9 import synth_gate_market  # noqa: E402


def test_gate_opens_circle10_pair_dividends_inside_gate_and_base_without_dividends_is_saved(tmp_path, monkeypatch):
    s3, s4 = "S3-H1-N50-MN-L-f0+lm63top2wNu+exd", "S4-H4-p40-m3-L-f0+atrMmed+lm63top2wNu+dv"
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n06.12.2026,{s3},{s4},P-1\n", encoding="utf-8")
    svod = tmp_path / "svod.csv"
    svod.write_text("ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\nAFLT,2023-05-10,8.0,2023-04-01,1,,1\nAFLT,2026-03-02,7.0,2026-01-01,1,,1\n", encoding="utf-8")
    monkeypatch.setattr(DIV, "SVOD", svod)
    seen = []
    real = DIV.read_svod
    monkeypatch.setattr(DIV, "read_svod", lambda mode, path=None: (seen.append((mode, D._GATE["open"])), real(mode, path))[1])
    kw = {"propusk": tmp_path / "propuska.csv", "vorota": tmp_path / "vorota.csv", "outroot": tmp_path / "vorota", "loader": None, "loader3": synth_gate_market,
          "kr": pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))}
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1                                                # дивиденды режима ворот читаются внутри gate()
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4, f"{s3}.zach", f"{s4}.zach", s3[:-4], s4[:-3]):
        assert (out / f"{n}.parquet").exists(), n                                                       # ряд точки, ряд зачислений и ряд основы без дивидендов
    bd = pd.read_csv(tmp_path / "vorota_bd.csv")
    assert set(bd["S3_base"]) == {s3[:-4]} and set(bd["S4_base"]) == {s4[:-3]} and len(bd) == 3
    with pytest.raises(PermissionError):
        DIV.read_svod("vorota", svod)
    dv, base = R.load_series(out / f"{s4}.parquet")[0], R.load_series(out / f"{s4[:-3]}.parquet")[0]
    assert np.array_equal(dv.P, base.P) and abs(dv.G - base.G).sum() > 0                               # `dv`: позиции основы, ряд доходности — с зачислением


def test_open_pair_refuses_unknown_circle10_name(tmp_path):
    with pytest.raises(SystemExit):
        V.open_pair("S3-H1-N50-MN-L-f0+lm63top2wNu+exd+x", "S4-H4-p40-m3-L-f0+atrMmed+lm63top2wNu+dv", propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
