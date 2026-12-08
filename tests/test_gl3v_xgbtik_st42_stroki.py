"""ЗК-Л1: строки сравнения (`st42_stroki`) — известный ответ на синтетике, мутант «строка выбрана по full», боевые файлы (5 из 8, 7 из 8, прежняя версия на честной опоре), новых пар нет.

Синтетика: опора `o1`; h1 — допущенных пар нет (лучшая по dev b50 при худшем full; лучшая по full v25), h5 — v50 (лучшая по dev среди допущенных; лучшая по full — v75), h22 — v25 (лучшая по dev; лучшая по full — v50).
Известный ответ: h1 b50 (0 из 2), h5 v50 (3 из 3), h22 v25 (3 из 3) — 6 из 8, не взяты h1 full и h1 2019; опора без деревьев — форма T2v (лучшая по dev), а не T2a (лучшая по full)."""
from __future__ import annotations

import csv
import hashlib

import pytest
from test_gl3v_xgbtik_st30_pravilo import GOALS, row

from models_v2.gl3v.xgbtik import st30_pravilo as R, st37_data as DT, st42_stroki as S

HS = (1, 5, 22)


def world() -> list:
    r = lambda h, k, dev, fa, t19, o="lpc62k": row(h, f"T28{o}{k}", "T2a", o, k, dev, full_a=fa, t19=t19)  # noqa: E731
    return [
        r(1, "v25", 0.285, 0.385, 0.28), r(1, "b50", 0.280, 0.45, 0.28),
        r(5, "v25", 0.380, 0.62, 0.30), r(5, "v50", 0.370, 0.60, 0.30), r(5, "v75", 0.390, 0.55, 0.30),
        r(22, "v25", 0.520, 0.80, 0.44), r(22, "v50", 0.530, 0.78, 0.44),
        *[row(h, "T28lpc62k_0", f, "lpc62k", "0", dev, full_a=fa, t19=0.28, rol="spravka") for h in HS for f, dev, fa in (("T2a", 0.30, 0.40), ("T2v", 0.29, 0.43))],
    ]


def test_synthetic_known_answer():
    got = S.group_rows(world(), "lpc62k", GOALS)
    sel = [x for x in got if x["stroka"] == "выбор"]
    assert [(x["h"], x["stupen"], x["n"], x["total"]) for x in sel] == [(1, "T28lpc62kb50", 0, 2), (5, "T28lpc62kv50", 3, 3), (22, "T28lpc62kv25", 3, 3)]
    assert S.totals(got, "выбор") == {"n": 6, "total": 8, "failed": ["h1 full", "h1 2019"]}
    assert {(x["h"], x["forma"]) for x in got if x["stroka"] == "опора без дер."} == {(1, "T2v"), (5, "T2v"), (22, "T2v")}


def test_mutant_choice_by_full_is_caught(monkeypatch):
    """Мутант «строка сравнения выбрана по full»: мера отбора — full А вместо dev; ответ иной (h1 v25, h5 v75, h22 v50, опора — форма T2a)."""
    monkeypatch.setattr(R, "dev_of", lambda r: r["full_a"])
    got = S.group_rows(world(), "lpc62k", GOALS)
    assert [x["stupen"] for x in got if x["stroka"] == "выбор"] == ["T28lpc62kv25", "T28lpc62kv75", "T28lpc62kv50"]
    assert {x["forma"] for x in got if x["stroka"] == "опора без дер."} == {"T2a"}
    assert S.totals(got, "выбор") != {"n": 6, "total": 8, "failed": ["h1 full", "h1 2019"]}


def test_goals_status_counts_by_reading_a():
    r = row(5, "x", "T2a", "o", "v25", 0.3, full_a=0.69, t19=0.386, full_b=0.1)  # full Б не участвует; 2019 выше цели 0,385
    assert S.goals_status(r, GOALS) == {"n": 2, "total": 3, "failed": ["2019"]}
    assert S.goals_status({**r, "full_a": 0.701, "t19": 0.3}, GOALS)["failed"] == ["full+"]


@pytest.fixture(scope="module")
def res():
    return S.compute()


def block(res, key):
    return next(recs for k, _, recs in res["blocks"] if k == key)


def pairs(recs, label):
    return [(x["h"], x["stupen"], x["forma"]) for x in recs if x["stroka"] == label]


def test_real_l0c62g_five_of_eight(res):
    b = block(res, "a")
    assert pairs(b, "выбор") == [(1, "T28l0c62gb50", "T2v"), (5, "T28l0c62gv25", "T2a"), (22, "T28l0c62gv25", "T2a")]
    assert S.totals(b, "выбор") == {"n": 5, "total": 8, "failed": ["h1 full", "h1 2019", "h5 2019"]}
    assert S.totals(b, "опора без дер.")["n"] == 5


def test_real_lpc62g_seven_of_eight(res):
    b = block(res, "b")
    assert pairs(b, "выбор") == [(1, "T28lpc62gb25", "T2v"), (5, "T28lpc62gv25", "T2c45"), (22, "T28lpc62gv25", "T2v")]
    assert S.totals(b, "выбор") == {"n": 7, "total": 8, "failed": ["h1 2019"]}


def test_real_selection_is_by_dev_independent_check(res):
    """Независимый перебор по файлу: на h5 и h22 — допущенная пара общих деревьев с наименьшим dev; на h1 допущенных нет — наименьший dev среди v и b (не по full и 2019)."""
    rows = [x for x in S.read_rows(S.STUPENI_K11) if x["rol"] == "vybor"]
    for o, key in (("l0c62g", "a"), ("lpc62g", "b")):
        ok = lambda x: R.dopusk(x, GOALS)[0]  # noqa: E731
        for h in (5, 22):
            pool = [x for x in rows if x["gruppa"] == o and x["h"] == h and x["konstr"][0] == "v"]
            want = min([x for x in pool if ok(x)] or pool, key=lambda x: x["dev"])  # допущенные; допущенных нет — все по dev
            got = next(x for x in block(res, key) if x["stroka"] == "выбор" and x["h"] == h)
            assert (got["stupen"], got["forma"]) == (want["stupen"], want["forma"])
        pool1 = [x for x in rows if x["gruppa"] == o and x["h"] == 1 and x["konstr"][0] in "vb"]
        assert not [x for x in pool1 if ok(x)]
        want = min(pool1, key=lambda x: x["dev"])
        got = next(x for x in block(res, key) if x["stroka"] == "выбор" and x["h"] == 1)
        assert (got["stupen"], got["forma"]) == (want["stupen"], want["forma"])


def test_real_mutant_full_choice_gives_other_answer(res, monkeypatch):
    monkeypatch.setattr(R, "dev_of", lambda r: r["full_a"])
    mut = S.group_rows(S.read_rows(S.STUPENI_K11), "l0c62g", S.K.read_goals(S.CELI))
    assert pairs(mut, "выбор") != pairs(block(res, "a"), "выбор")


def test_real_staraya_version_on_honest_opora(res):
    b = block(res, "v")
    assert pairs(b, "честно, круг 10") == [(1, "T12_27st12", "T2c30"), (5, "T12_27stv100", "T2c30"), (22, "T12_27stv100", "T2a")]
    assert pairs(b, "честно + запрет вых.") == [(1, "T28stb100", "T2c30"), (5, "T28stv100", "T2c30"), (22, "T28stv100", "T2a")]
    assert [S.totals(b, k)["n"] for k in ("честно, круг 10", "честно + запрет вых.", "как была", "st без дер.")] == [4, 4, 8, 6]
    assert S.totals(b, "честно, круг 10")["failed"] == ["h1 full", "h1 2019", "h5 full+", "h22 full+"]
    assert S.totals(block(res, "0"), "версия") == {"n": 8, "total": 8, "failed": []}


def test_real_as_was_equals_staraya_file(res):
    with open(S.STARAYA, newline="", encoding="utf-8") as f:
        want = {(r["h"], r["okno"]): float(r["A"]) for r in csv.DictReader(f) if r["kod"] in ("П1", "П2", "П3")}
    for x in (y for y in block(res, "v") if y["stroka"] == "как была"):
        assert round(x["full_a"], 9) == round(want[(str(x["h"]), "full")], 9) and round(x["t19"], 9) == round(want[(str(x["h"]), "2019")], 9)


def test_all_pairs_were_open_and_popytki_unchanged(res):
    for _, _, recs in res["blocks"]:
        for x in recs:
            DT.check_opened(x["stupen"], x["forma"])
    with pytest.raises(Exception):
        DT.check_opened("T28lxc62gv100", "T2zz")  # не открытая пара — отказ
    raw = DT.POPYTKI.read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith("7356b920ef31b5f2")
    with open(DT.POPYTKI, newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f, delimiter=";"))) == 1876
