"""xgbtik, реестр и ключ кэша ступеней круга 7, лист Л1 (Т19у, Т19о).

Известный ответ: пять имён, w в имени = w в реестре; register() вносит имена в словарь ступеней (признак «P14») и не ломает прежние; ключ ячейки зависит от w, источника (ключ его
ячейки), у Т19о — от ряда общей модели, у Т19у — нет; нет ячейки источника — ключа нет (None); соседняя ячейка (другая бумага, h, якорь) — другой ключ.
"""
from __future__ import annotations

import json

from test_gl3v_xgbtik_st15_helpers import reg  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import consts, st15_stages as S, store


def fake_source(root, key="k1", t="AAA", h=5, y=2019):
    pq, js = store.paths(S.SOURCE, t, h, y, root)
    pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_bytes(b"x")
    js.write_text(json.dumps({"key": key}))


CTX = {"matrix": "m", "grid": "g", "code": "c", "gen": {5: "d5", 22: "d22"}}


def test_imena_i_vesa():
    assert list(S.ST15) == ["T19u25", "T19u50", "T19u75", "T19o25", "T19o50"]
    assert {n: sp["w"] for n, sp in S.ST15.items()} == {"T19u25": 0.25, "T19u50": 0.5, "T19u75": 0.75, "T19o25": 0.25, "T19o50": 0.5}
    assert {sp["kind"] for n, sp in S.ST15.items() if n.startswith("T19u")} == {"u"} and {sp["kind"] for n, sp in S.ST15.items() if n.startswith("T19o")} == {"o"}


def test_register_vnosit_imena(reg):
    assert all(consts.STAGES[s] == ("P14", False, None) for s in S.ST15)
    assert "T12_18gp12" in consts.STAGES and "T18gp_0" in consts.STAGES  # прежние на месте


def test_klyuch_zavisit_ot_vsego_chto_menyaet_chislo(tmp_path):
    fake_source(tmp_path)
    k = lambda ctx=CTX, st="T19o25", t="AAA", h=5, y=2019: S.key(ctx, st, t, h, y, tmp_path)  # noqa: E731
    base = k()
    assert base is not None and base == k()
    assert k(st="T19o50") != base and k(st="T19u25") != base  # w и вид ступени
    assert k({**CTX, "gen": {5: "dX", 22: "d22"}}) != base  # подмена ряда общей модели при том же w
    assert k({**CTX, "gen": {5: "d5", 22: "dX"}}) == base  # другой горизонт не касается
    assert k({**CTX, "code": "c2"}) != base and k({**CTX, "matrix": "m2"}) != base and k({**CTX, "grid": "g2"}) != base
    fake_source(tmp_path, key="k2")
    assert k() != base  # другой ключ ячейки источника
    for other in ({"t": "BBB"}, {"h": 22}, {"y": 2020}):
        assert k(**other) is None  # ячейки источника для них нет


def test_u_ne_zavisit_ot_ryada_obshchej(tmp_path):
    fake_source(tmp_path)
    a = S.key(CTX, "T19u50", "AAA", 5, 2019, tmp_path)
    assert a == S.key({**CTX, "gen": {5: "zzz"}}, "T19u50", "AAA", 5, 2019, tmp_path)


def test_kod_vhodit_v_klyuch():
    sha = S.code_sha()
    assert len(sha) == 64 and S.make_ctx(["a"], {5: "x"})["gen"] == {5: "x"}
