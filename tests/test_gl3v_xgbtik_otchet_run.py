"""xgbtik, отчёт круга: открытие (отказ без чтения, счётчик попыток, повтор), файлы круга на известном ответе, --check, --suhoj; мутанты."""
from __future__ import annotations

import csv

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.xgbtik import otchet_popytki as P0, otchet_run as R0

DA = "да, 05.12.2026 10:00"


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def c(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def targets_from(sc_by_h: dict) -> dict:
    """Цели = М17 формы exp при масштабе sc_by_h[h] (в окнах full и 2019): такая ступень в коридоре ровно."""
    return {(w, h): O.m17(O.brute(sc, "exp", "full" if w == "full" else "2019")) for h, sc in sc_by_h.items() for w in ("full", "test2019")}


def spy_read(monkeypatch):
    seen = []
    orig = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append((str(p), k.get("filters"))), orig(p, *a, **k))[1])
    return seen


def test_refusal_incomplete_stage_reads_nothing(tmp_path, monkeypatch):
    ctx = O.make_ctx(P0, tmp_path)
    O.make_stage(ctx.cells, "T1", skip=("SBER", 5, 2023))
    seen = spy_read(monkeypatch)
    with pytest.raises(R0.Refusal, match="458 из 459"):
        R0.otkryt(ctx, ["T1"], 1, DA, log=lambda *_: None)
    assert seen == [] and not ctx.popytki.exists() and not ctx.krug_dir(1).exists()


def test_refusal_without_decision_date_or_unknown_stage(tmp_path):
    ctx = O.make_ctx(P0, tmp_path)
    O.make_stage(ctx.cells, "T1")
    for da, st in (("да", ["T1"]), ("", ["T1"]), (DA, ["T9"]), (DA, [])):
        with pytest.raises(R0.Refusal):
            R0.otkryt(ctx, st, 1, da, log=lambda *_: None)
    assert not ctx.popytki.exists()


def test_t0_needs_27_cells(tmp_path):
    ctx = O.make_ctx(P0, tmp_path)
    O.make_stage(ctx.cells, "T0", years=range(2017, 2025))  # нет якоря 2025
    assert P0.ready("T0", ctx.cells) == (24, 27)


def test_attempts_counter_and_repeat(tmp_path):
    ctx = O.make_ctx(P0, tmp_path)
    for st in ("T1", "T3a"):
        O.make_stage(ctx.cells, st, sc=lambda h, s=st: 1.0 if s == "T1" else 2.0)
    q = lambda *_: None  # noqa: E731
    R0.otkryt(ctx, ["T1"], 1, DA, log=q)
    rows = table(ctx.popytki)
    assert [(r["popytka"], r["stupen"], r["forma"]) for r in rows] == [("1", "T1", "exp"), ("2", "T1", "T2a"), ("3", "T1", "T2b")]
    assert list(rows[0]) == P0.POPYTKI_HEAD and rows[0]["sha_vhodov"] == "shavh" and rows[0]["sha_koda"] == "shakod"
    before = ctx.popytki.read_text(encoding="utf-8")
    R0.otkryt(ctx, ["T1"], 1, DA, log=q)  # повтор: новых попыток нет, строки старые не тронуты
    assert ctx.popytki.read_text(encoding="utf-8") == before
    rep = table(ctx.prosmotry)
    assert len(rep) == 3 and all(r["primechanie"] == "повторный просмотр" for r in rep)
    R0.otkryt(ctx, ["T1", "T3a"], 2, DA, log=q)  # смесь: T1 повтор, T3a новая
    rows = table(ctx.popytki)
    assert ctx.popytki.read_text(encoding="utf-8").startswith(before) and [r["popytka"] for r in rows] == ["1", "2", "3", "4", "5", "6"]
    assert [r["krug"] for r in rows] == ["1", "1", "1", "2", "2", "2"] and len(table(ctx.prosmotry)) == 6
    md = (ctx.krug_dir(2) / "OTCHET_KRUG_2.md").read_text(encoding="utf-8")
    assert "Номер последней попытки: 6" in md and "попыток (пар «ступень, форма» впервые на full): 6" in md
    assert "просмотров full (запусков открытия, считая повторные): 3" in md  # 3 запуска: 1-й, повтор, смешанный


def numbers(P, R, root):
    """Открыть T1, повторить T1, открыть T3a: номера попыток в POPYTKI.csv (на правке — 1…6, повтор не добавляет)."""
    ctx = O.make_ctx(P, root)
    for st in ("T1", "T3a"):
        O.make_stage(ctx.cells, st)
    for st in ("T1", "T1", "T3a"):
        R.otkryt(ctx, [st], 1, DA, log=lambda *_: None)
    return [r["popytka"] for r in table(ctx.popytki)]


@pytest.mark.parametrize("old,new", [("if (st, f) in seen:", "if False:"),  # повтор считается новой попыткой
                                     ("len(old) + len(new) + 1", "len(new) + 1")])  # нумерация не сквозная
def test_attempts_mutants_caught(tmp_path, old, new):
    assert numbers(P0, R0, tmp_path / "ok") == ["1", "2", "3", "4", "5", "6"]
    pkg = H.mutant(tmp_path / "m", "otchet_popytki.py", old, new)
    assert numbers(H.mod(pkg, "otchet_popytki"), H.mod(pkg, "otchet_run"), tmp_path / "mut") != ["1", "2", "3", "4", "5", "6"]


def test_open_writes_known_answer_files(tmp_path):
    ctx = O.make_ctx(P0, tmp_path, targets_from({1: 1.0, 5: 1.0, 22: 1.0}))
    O.make_stage(ctx.cells, "T1")
    R0.otkryt(ctx, ["T1"], 1, DA, log=lambda *_: None)
    d = ctx.krug_dir(1)
    assert sorted(p.name for p in d.iterdir()) == ["OTCHET_KRUG_1.md", "PO_GODAM.csv", "SPRAVKA.csv", "STUPENI.csv", "TIKERY.csv", "VYBOR.csv"]
    st = {(r["stupen"], r["forma"]): r for r in table(d / "STUPENI.csv")}
    r = st[("T1", "exp")]
    full, y19, dev = (O.brute(1.0, "exp", w) for w in ("full", "2019", "dev"))
    assert r["h5_M17_full"] == c(O.m17(full)) and r["h5_M17_2019"] == c(O.m17(y19)) and r["h5_M17_dev"] == c(O.m17(dev))
    assert r["h1_otkl_full_pct"] == "+0,00" and r["h22_koridor_2019"] == "да" and r["chisl_v_koridore_iz_6"] == "6"
    assert r["h1_M16_bez_IRAO_full"] == c(sum(v for t, v in full.items() if t != "IRAO") / 16)
    assert st[("T1", "T2a")]["chisl_v_koridore_iz_6"] != "6" and "," in st[("T1", "T2a")]["h1_M17_full"] and "." not in r["h1_M17_full"]
    v = table(d / "VYBOR.csv")
    assert [(x["kartina"], x["stupen"], x["forma"], x["status"]) for x in v] == [("obshchaya", "T1", "exp", "vybrana")] * 3
    t = table(d / "TIKERY.csv")
    assert len(t) == 51 and {x["kartina"] for x in t} == {"obshchaya"}
    sber = [x for x in t if x["tiker"] == "SBER" and x["h"] == "5"][0]
    assert sber["qlike_full"] == c(full["SBER"]) and sber["qlike_2019"] == c(y19["SBER"])
    g = [x for x in table(d / "PO_GODAM.csv") if x["h"] == "22" and x["god"] == "2019"][0]
    assert g["qlike_pul_goda"] == c(sum(O.ql(O.ratio(k, 2019, j, 1.0)) for k in range(17) for j in range(3)) / 51)
    assert len(table(d / "PO_GODAM.csv")) == 27 and len(table(d / "SPRAVKA.csv")) == 2
    md = (d / "OTCHET_KRUG_1.md").read_text(encoding="utf-8")
    assert "IRAO" in md and "6 из 6" in md and c(O.m17(full)) in md


def test_per_horizon_picture_without_general(tmp_path):
    """T1 попадает по h1, h5, T3a — по h22 (цели из их собственных М17): общей нет, картина по горизонтам берёт T3a для h22."""
    ctx = O.make_ctx(P0, tmp_path, targets_from({1: 1.0, 5: 1.0, 22: 2.0}))
    O.make_stage(ctx.cells, "T1")
    O.make_stage(ctx.cells, "T3a", sc=lambda h: 2.0)
    R0.otkryt(ctx, ["T1", "T3a"], 1, DA, log=lambda *_: None)
    v = {(x["kartina"], x["h"]): x for x in table(ctx.krug_dir(1) / "VYBOR.csv")}
    assert v[("obshchaya", "1")]["status"] == "blizhajshaya"
    assert [(v[("po_gorizontam", h)]["stupen"], v[("po_gorizontam", h)]["status"]) for h in ("1", "5", "22")] == \
        [("T1", "vybrana"), ("T1", "vybrana"), ("T3a", "vybrana")]
    t = [x for x in table(ctx.krug_dir(1) / "TIKERY.csv") if x["kartina"] == "po_gorizontam" and x["tiker"] == "SBER"]
    want = {1: O.brute(1.0, "exp", "full")["SBER"], 5: O.brute(1.0, "exp", "full")["SBER"], 22: O.brute(2.0, "exp", "full")["SBER"]}
    assert {int(x["h"]): x["qlike_full"] for x in t} == {h: c(w) for h, w in want.items()}


def test_check_matches_and_detects_tamper(tmp_path):
    ctx = O.make_ctx(P0, tmp_path, targets_from({1: 1.0, 5: 1.0, 22: 1.0}))
    O.make_stage(ctx.cells, "T1")
    q = lambda *_: None  # noqa: E731
    R0.otkryt(ctx, ["T1"], 1, DA, log=q)
    pop, snap = ctx.popytki.read_text(encoding="utf-8"), {p.name: p.read_bytes() for p in ctx.krug_dir(1).iterdir()}
    assert R0.check(ctx, 1, log=q) == 0
    assert ctx.popytki.read_text(encoding="utf-8") == pop and not ctx.prosmotry.exists()  # check ничего не пишет
    f = ctx.krug_dir(1) / "STUPENI.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("0,", "1,", 1), encoding="utf-8")
    assert R0.check(ctx, 1, log=q) == 1
    assert {p.name: p.read_bytes() for p in ctx.krug_dir(1).iterdir() if p.name != "STUPENI.csv"} == {k: v for k, v in snap.items() if k != "STUPENI.csv"}


def test_suhoj_reads_only_dev_and_writes_nothing(tmp_path, monkeypatch):
    ctx = O.make_ctx(P0, tmp_path)
    O.make_stage(ctx.cells, "T1")
    seen = spy_read(monkeypatch)
    assert R0.suhoj(ctx, ["T1"], log=lambda *_: None) == 0
    assert seen and all(f == [("tdate", "<=", R0.M.TMAX_DEV)] for _, f in seen)
    assert not any(f"_{y}.parquet" in p for p, _ in seen for y in range(2022, 2026))
    assert not ctx.popytki.exists() and not ctx.krug_dir(1).exists() and not ctx.prosmotry.exists()


def test_suhoj_detects_wrong_schema(tmp_path):
    ctx = O.make_ctx(P0, tmp_path)
    O.make_stage(ctx.cells, "T1")
    pq, js = R0.store.paths("T1", "SBER", 5, 2024, ctx.cells)
    pd.read_parquet(pq).drop(columns=["s2_val"]).to_parquet(pq, index=False)
    assert R0.suhoj(ctx, ["T1"], log=lambda *_: None) == 1
