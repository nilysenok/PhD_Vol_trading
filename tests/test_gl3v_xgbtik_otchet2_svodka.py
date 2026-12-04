"""xgbtik, сводка по правилу X-012 на синтетических ячейках: известный ответ (картины А и Б, общая модель), `--check`, чтение только пар
из POPYTKI.csv, отказы, попыток не добавляет; мутант «сводка добавляет попытку»."""
from __future__ import annotations

import csv
import dataclasses

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.xgbtik import otchet_obshchaya as G0, otchet_popytki as P0, otchet_run as R0, otchet_svodka as S0

DA = "да, 05.12.2026 10:00"
HS = (1, 5, 22)
FORMS = ("exp", "T2a", "T2b")
SC = {"T1": lambda h: 1.0, "T3a": lambda h: {1: 1.0, 5: 0.9, 22: 1.6}[h]}
N_IN = {"T1": 234, "T3a": 23}
Q = lambda *_: None  # noqa: E731


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def pc(x):
    return f"{x * 100:.2f}".replace(".", ",")


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    root = tmp_path_factory.mktemp("cells")
    for s, sc in SC.items():
        O.make_stage(root, s, sc=sc)
    O.make_stage(root, "T3b")  # ячейки есть, в POPYTKI.csv не попадёт — читать нельзя
    return root


def targets():
    return {(w, h): O.m17(O.brute(1.0, "exp", "full" if w == "full" else "2019")) for h in HS for w in ("full", "test2019")}


def write_s2(root, T):
    """Общая модель: основное окно full (0,6 / 1,02 / 1,0)·цель, строгое h1 — 1,10·цель; 2019: 1,04 / 1,0833 / 0,95·цель."""
    full, strict, y19 = (0.6, 1.02, 1.0), (1.10, 1.02, 1.0), (1.04, 1.0833, 0.95)
    spec = [(h, G0.SPEC[h], T[("full", h)], T[("test2019", h)], i) for i, h in enumerate(HS)]
    (root / "S2_ITOG.csv").write_text("spec,spec_id,h,D1,M17,D1_strict,M17_strict\n" + "".join(
        f"cur,{sid},{h},{0.1 + h},{full[i] * tf},{0.2 + h},{strict[i] * tf}\n" for h, sid, tf, t9, i in spec)
        + "".join(f"orig,orig_h{h},{h},0.4,0.5,0.4,0.5\n" for h in HS), encoding="utf-8")  # строки orig нужны прежней справке круга
    (root / "S2_2019.csv").write_text("spec,spec_id,h,M17_2019\n" + "".join(f"cur,{sid},{h},{y19[i] * t9}\n" for h, sid, tf, t9, i in spec), encoding="utf-8")
    (root / "S2_GODY.csv").write_text("spec,spec_id,h,year,m17_year\n" + "".join(
        f"cur,{sid},{h},{y},{0.01 * (y - 2016) + h / 100}\n" for h, sid, *_ in spec for y in range(2017, 2026)), encoding="utf-8")
    (root / "S2_BUMAGI.csv").write_text("h,ticker,q_cur\n" + "".join(f"{h},{t},{0.5 + 0.01 * k}\n" for h in HS for k, t in enumerate(O.TICKERS)), encoding="utf-8")


def make(P, root, cells_dir):
    """Контекст во временном каталоге: свои цели, свой doc, общие ячейки; T1 открыт в круге 1, T3a — в круге 2."""
    T = targets()
    ctx = dataclasses.replace(O.make_ctx(P, root, T), cells=cells_dir)
    write_s2(root, T)
    ctx = dataclasses.replace(ctx, s2_2019=root / "S2_2019.csv", s2_gody=root / "S2_GODY.csv", s2_bumagi=root / "S2_BUMAGI.csv")
    return ctx, T


def open_two(R, ctx):
    R.otkryt(ctx, ["T1"], 1, DA, log=Q)
    R.otkryt(ctx, ["T3a"], 2, DA, log=Q)


def measured(T, s, f, h, w):
    return O.m17(O.brute(SC[s](h), f, "full" if w == "full" else "2019"))


def b_h(T, s, f, hs=HS):
    return max(max(0.0, measured(T, s, f, h, w) / T[(w, h)] - 1.0) for h in hs for w in ("full", "test2019"))


def expected_picks(T):
    """Независимый расчёт: А — наименьшая B (в пределах 0,1 п. п. — средний ранг dev, затем число входов, имя); Б — по мере горизонта (затем dev горизонта)."""
    pairs = [(s, f) for s in SC for f in FORMS]
    dev = lambda s, f, h: O.m17(O.brute(SC[s](h), f, "dev"))  # noqa: E731

    def group(m):
        lo = min(m.values())
        return [k for k in pairs if round(m[k] - lo, 12) < 0.001]

    g = group({k: b_h(T, *k) for k in pairs})
    rank = lambda k: sum(1 + sum(dev(*o, h) < dev(*k, h) for o in g) for h in HS) / 3  # noqa: E731
    a = min(g, key=lambda k: (rank(k), N_IN[k[0]], k))
    b = {h: min(group({k: b_h(T, *k, hs=(h,)) for k in pairs}), key=lambda k: (dev(*k, h), N_IN[k[0]], k)) for h in HS}
    return a, b


def test_known_answer_pictures_and_general(tmp_path, cells):
    ctx, T = make(P0, tmp_path, cells)
    open_two(R0, ctx)
    pop = ctx.popytki.read_text(encoding="utf-8")
    assert S0.run(ctx, log=Q) == 0
    assert ctx.popytki.read_text(encoding="utf-8") == pop  # попыток не добавляет
    a, b = expected_picks(T)
    vy = table(ctx.doc / "svodka/VYBOR.csv")
    assert [(r["kartina"], int(r["h"]), r["stupen"], r["forma"]) for r in vy] == [("A", h, *a) for h in HS] + [("B", h, *b[h]) for h in HS]
    assert vy[0]["B_kartiny_pct"] == pc(b_h(T, *a)) and vy[3]["B_kartiny_pct"] == pc(max(b_h(T, *b[h], hs=(h,)) for h in HS))
    r5 = [r for r in vy if r["kartina"] == "B" and r["h"] == "5"][0]  # шесть чисел одной строки сверены с брутфорсом
    assert r5["M17_full"] == f"{O.m17(O.brute(SC[r5['stupen']](5), r5['forma'], 'full')):.4f}".replace(".", ",")
    assert r5["mera_gorizonta_pct"] == pc(b_h(T, r5["stupen"], r5["forma"], hs=(5,)))
    gen = {(r["kartina"], int(r["h"])): r for r in table(ctx.doc / "svodka/OBSHCHAYA.csv")}
    assert gen[("obshchaya_osn", 1)]["vklad_full_pct"] == "0,00" and gen[("obshchaya_osn", 1)]["otkl_full_pct"] == "-40,00"  # вниз — не штраф
    assert gen[("obshchaya_osn", 5)]["vklad_2019_pct"] == "8,33" and gen[("obshchaya_osn", 5)]["chisla_huzhe_5pct"] == "h5 2019 +8,33 %"
    assert gen[("obshchaya_osn", 22)]["B_kartiny_pct"] == "8,33" and gen[("obshchaya_osn", 22)]["planka_kartiny"] == "нет"
    assert gen[("obshchaya_strog", 1)]["vklad_full_pct"] == "10,00" and gen[("obshchaya_strog", 1)]["B_kartiny_pct"] == "10,00"
    m16 = sum(0.5 + 0.01 * k for k, t in enumerate(O.TICKERS) if t != "IRAO") / 16
    assert gen[("obshchaya_osn", 5)]["M16_bez_IRAO_full"] == f"{m16:.4f}".replace(".", ",") and gen[("obshchaya_strog", 5)]["M16_bez_IRAO_full"] == ""
    md = (ctx.doc / "OTCHET_TIK.md").read_text(encoding="utf-8")
    assert f"**B = {pc(b_h(T, *a))} %**" in md and "h5 2019 +8,33 %" in md and "нет в csv" in md and "IRAO" in md
    assert "Повторных просмотров (строк `PROSMOTRY.csv`, считая запись этой сводки): 6; открытий full всего (попытки + повторные просмотры): 12" in md


def test_stupeni_graphs_and_prosmotry(tmp_path, cells):
    ctx, T = make(P0, tmp_path, cells)
    open_two(R0, ctx)
    S0.run(ctx, log=Q)
    k1, k2 = table(ctx.krug_dir(1) / "STUPENI.csv"), table(ctx.krug_dir(2) / "STUPENI.csv")
    assert len(k1) == 3 and len(k2) == 6  # круг k — пары с кругом ≤ k
    r = {(x["stupen"], x["forma"]): x for x in k2}[("T3a", "exp")]
    want = b_h(T, "T3a", "exp")
    assert r["B_pct"] == pc(want) and r["h1_vklad_full_pct"] == pc(max(0.0, measured(T, "T3a", "exp", 1, "full") / T[("full", 1)] - 1))
    assert r["planka"] in ("2 %", "3 %", "5 %", "нет") and r["v_vorotah_B_do_5pct"] == ("да" if want <= 0.05 else "нет")
    assert any(c.startswith("dvustoronnee_pravilo_do_X-012") for c in r) and r["h1_koridor_full"] in ("да", "нет") and "chisl_v_koridore_iz_6" in r  # прежние графы и пометка шапки
    pr = table(ctx.prosmotry)
    assert [(x["krug"], x["stupen"], x["forma"]) for x in pr] == [("1", "T1", f) for f in FORMS] + [("2", "T3a", f) for f in FORMS]
    assert all(x["primechanie"] == "повторный просмотр" and "X-012" in x["reshenie_vladeltsa"] for x in pr)


def test_check_matches_and_detects_tamper(tmp_path, cells):
    ctx, _ = make(P0, tmp_path, cells)
    open_two(R0, ctx)
    S0.run(ctx, log=Q)
    pr, snap = ctx.prosmotry.read_text(encoding="utf-8"), {p: p.read_bytes() for p in ctx.doc.rglob("*") if p.is_file()}
    assert S0.run(ctx, check=True, log=Q) == 0
    assert ctx.prosmotry.read_text(encoding="utf-8") == pr  # check ничего не пишет
    f = ctx.doc / "OTCHET_TIK.md"
    f.write_text(f.read_text(encoding="utf-8").replace("B = ", "B = 1", 1), encoding="utf-8")
    assert S0.run(ctx, check=True, log=Q) == 1
    assert {p: p.read_bytes() for p in ctx.doc.rglob("*") if p.is_file() and p != f} == {p: v for p, v in snap.items() if p != f}


def test_reads_only_pairs_from_popytki(tmp_path, cells, monkeypatch):
    ctx, _ = make(P0, tmp_path, cells)
    open_two(R0, ctx)
    seen, orig = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append(str(p)), orig(p, *a, **k))[1])
    S0.run(ctx, log=Q)
    assert seen and not any("/T3b/" in p for p in seen) and any("/T1/" in p for p in seen) and any("/T3a/" in p for p in seen)


def test_refusals_read_nothing_and_write_nothing(tmp_path, cells, monkeypatch):
    ctx, _ = make(P0, tmp_path, cells)
    with pytest.raises(S0.Refusal, match="нет попыток"):
        S0.run(ctx, log=Q)
    P0.append_rows(ctx.popytki, P0.POPYTKI_HEAD, [{"popytka": 1, "krug": 1, "stupen": "T99", "forma": "exp", "data_vremya": "x", "okna_otkryty": "x",
                                                    "sha_vhodov": "x", "sha_koda": "x", "reshenie_vladeltsa": "x"}])
    seen, orig = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append(str(p)), orig(p, *a, **k))[1])
    with pytest.raises(S0.Refusal, match="T99"):
        S0.run(ctx, log=Q)
    assert seen == [] and not ctx.prosmotry.exists() and not (ctx.doc / "OTCHET_TIK.md").exists()


def test_incomplete_stage_refused(tmp_path):
    ctx, _ = make(P0, tmp_path, tmp_path / "cells")
    O.make_stage(ctx.cells, "T1")
    R0.otkryt(ctx, ["T1"], 1, DA, log=Q)
    js = R0.store.paths("T1", "SBER", 5, 2024, ctx.cells)[1]
    js.write_text("{}")  # ячейка без ключа — не готова
    with pytest.raises(S0.Refusal, match="458 из 459"):
        S0.run(ctx, log=Q)
    assert not ctx.prosmotry.exists()


def scenario(P, R, S, root, cells_dir):
    """Открыть T1 и T3a, сделать сводку; вернуть (POPYTKI до, после). Сводка попыток добавлять не должна."""
    ctx, _ = make(P, root, cells_dir)
    open_two(R, ctx)
    before = ctx.popytki.read_text(encoding="utf-8")
    try:
        S.run(ctx, log=Q)
    except Exception as e:  # мутант мог упасть — это тоже расхождение с правкой
        return before, f"EXC {type(e).__name__}"
    return before, ctx.popytki.read_text(encoding="utf-8")


def test_mutant_summary_adds_attempt_caught(tmp_path, cells):
    before, after = scenario(P0, R0, S0, tmp_path / "ok", cells)
    assert before == after
    pkg = H.mutant(tmp_path / "m", "otchet_svodka.py", "P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD,", "P.append_rows(ctx.popytki, P.PROSMOTRY_HEAD,")
    b2, a2 = scenario(H.mod(pkg, "otchet_popytki"), H.mod(pkg, "otchet_run"), H.mod(pkg, "otchet_svodka"), tmp_path / "mut", cells)
    assert b2 != a2
