"""Тестировщик dre_fwd_eval: evaluate на синтетике (первая строка d, «нет выпуска», незакрытая цель, расхождения RV) и do_write (версии, noop)."""
import json

import pandas as pd
import pytest
import s18_dre_fwd_eval_helpers as H

E, V = H.E, H.V
D1, D2, T1, T2 = "2026-12-01", "2026-12-02", "2026-12-02", "2026-12-03"


def rck_file(rows=()):
    H.MUTDIR.mkdir(parents=True, exist_ok=True)
    p = H.MUTDIR / "rck_syn.parquet"
    pd.DataFrame({"d": pd.to_datetime([r[0] for r in rows], format="%Y-%m-%d"), "t_plus": pd.to_datetime([r[1] for r in rows], format="%Y-%m-%d"),
                  "rv": [float(r[2]) for r in rows]}).to_parquet(p)
    return p


def run(M, mp, rows, chain, closed=None, rv2=1.0, rck=()):
    mp.setattr(M, "rv_chain", lambda s, c: {H.ts(d): (H.ts(t), rv) for d, (t, rv) in chain.items()})
    mp.setattr(M, "rv_indep", lambda s, d, t: rv2 if not callable(rv2) else rv2(t))
    mp.setattr(M, "closed", closed or (lambda s, t: (True, "")))
    src = type("S", (), {"last_session": lambda self: H.ts(D2)})()
    return M.evaluate("\n".join(json.dumps(r) for r in rows).encode() + b"\n", src, rck_file(rck))


def prop_first_row(M, mp):
    rows = [H.frow(D1, T1, DRe=1.0), H.frow(D1, T1, issued="2026-12-05T00:00:00+03:00", DRe=2.0), H.frow(D2, T2, status="prospective")]
    res = run(M, mp, rows, {D1: (T1, 1.0), D2: (T2, 1.0)})
    assert [p["d"] for p in res["pairs"]] == [D1, D2] and res["bad"] == []
    assert res["pairs"][0]["l_DRe"] == 0.0 and res["pairs"][0]["issued_at"] == rows[0]["issued_at"]
    assert res["pairs"][1]["status"] == "prospective"


def prop_refused(M, mp):
    rows = [H.nrow(D1), H.frow(D2, T2), H.nrow(D2, "дубль"), H.nrow("2026-12-04", "позже")]
    res = run(M, mp, rows, {D1: (T1, 1.0), D2: (T2, 1.0), "2026-12-04": ("2026-12-05", 1.0)})
    assert [p["d"] for p in res["pairs"]] == [D2] and res["open_"] == []
    assert [r["d"] for r in res["refused"]] == [D1, "2026-12-04"], res["refused"]


def prop_open(M, mp):
    def boom(t):
        raise AssertionError("RV считается для незакрытой цели")
    res = run(M, mp, [H.frow(D1, T1), H.frow(D2, T2)], {D1: (T1, 1.0), D2: (T2, 1.0)}, closed=lambda s, t: (str(t.date()) == T1, "нет 18:40"), rv2=lambda t: 1.0 if str(t.date()) == T1 else boom(t))
    assert [p["d"] for p in res["pairs"]] == [D1]
    assert [(o["d"], o["why"]) for o in res["open_"]] == [(D2, "нет 18:40")]
    res = run(M, mp, [H.frow(D1, T1)], {})
    assert res["pairs"] == [] and "цели нет" in res["open_"][0]["why"]


def prop_bad_indep(M, mp):
    res = run(M, mp, [H.frow(D1, T1)], {D1: (T1, 1.0)}, rv2=1.0 * (1 + 2e-16))
    assert len(res["bad"]) == 1 and "независимой" in res["bad"][0]


def prop_bad_rck(M, mp):
    res = run(M, mp, [H.frow(D1, T1)], {D1: (T1, 1.0)}, rck=[(D1, T1, 1.0 * (1 + 2e-16))])
    assert len(res["bad"]) == 1 and "rck" in res["bad"][0]
    assert run(M, mp, [H.frow(D1, T1)], {D1: (T1, 1.0)}, rck=[(D1, T1, 1.0)])["pairs"][0]["rv_check"] == "rck+цепочка+независимо"
    assert run(M, mp, [H.frow(D1, T1)], {D1: (T1, 1.0)}, rck=[("2026-11-30", T1, 1.0)])["bad"] != []


def prop_changed(M, mp):
    res = run(M, mp, [H.frow(D1, "2026-12-02")], {D1: ("2026-12-04", 1.0)})
    assert res["pairs"][0]["t_plus"] == "2026-12-04" and res["pairs"][0]["t_plus_changed"] is True


MUT = [
    ("last_row", [("for r in rows:\n        if r[\"status\"] != V.ST_N and r[\"d\"] not in seen:", "for r in reversed(rows):\n        if r[\"status\"] != V.ST_N and r[\"d\"] not in seen:")], prop_first_row),
    ("refused_evaluated", [('if r["status"] != V.ST_N and r["d"] not in seen:', 'if r["d"] not in seen:')], prop_refused),
    ("refused_kept_for_issued_d", [('return issued, [r for r in rows if r["status"] == V.ST_N and r["d"] not in seen]', 'return issued, [r for r in rows if r["status"] == V.ST_N]')], prop_refused),
    ("open_computed", [('ok, why = closed(src, t) if rv is not None else (False, "цели нет в дневном ряду")', 'ok, why = (True, "") if rv is not None else (False, "цели нет в дневном ряду")')], prop_open),
    ("no_indep_check", [("if rv != rv2:", "if False:")], prop_bad_indep),
    ("no_rck_check", [("if ref is not None and (ref[1] != rv or ref[0] != d):", "if False:")], prop_bad_rck),
    ("t_changed_off", [('"t_plus_changed": t != pd.Timestamp(r["t_plus_exp"])', '"t_plus_changed": False')], prop_changed),
]
PROPS = sorted({m[2] for m in MUT}, key=lambda f: f.__name__)


@pytest.mark.parametrize("prop", PROPS, ids=lambda f: f.__name__)
def test_honest_module_passes(prop, monkeypatch):
    prop(E, monkeypatch)


@pytest.mark.parametrize("name,repls,prop", MUT, ids=[m[0] for m in MUT])
def test_mutant_is_caught(name, repls, prop, monkeypatch):
    assert H.caught(prop, H.mutant(name, *repls), monkeypatch), name


def test_do_write_versions_noop_and_never_overwrites(tmp_path, monkeypatch):
    pa = [{**E.pair_row(H.frow(D1, T1, W9=2.0), H.ts(T1), 1.0, "x")}]
    pb = [{**E.pair_row(H.frow(D1, T1, W9=3.0), H.ts(T1), 1.0, "x")}]
    hdr = {"v": "x", "written_at": "2026-11-21T10:00:00+03:00"}
    res = lambda p: {"pairs": p, "refused": [], "open_": []}  # noqa: E731
    assert E.do_write(tmp_path, res(pa), hdr)[0].startswith("written")
    old = {n: (tmp_path / n).read_bytes() for n in ("FWD_EVAL.csv", "FWD_EVAL.md")}
    m0 = {n: (tmp_path / n).stat().st_mtime_ns for n in old}
    assert E.do_write(tmp_path, res(pa), hdr)[0].startswith("noop")
    assert m0 == {n: (tmp_path / n).stat().st_mtime_ns for n in old}
    assert all(w.startswith("written") for w in E.do_write(tmp_path, res(pb), hdr))
    assert {n: (tmp_path / n).read_bytes() for n in old} == old
    assert sorted(p.name for p in tmp_path.iterdir()) == ["FWD_EVAL.csv", "FWD_EVAL.md", "FWD_EVAL_2026-11-21.csv", "FWD_EVAL_2026-11-21.md"]
    assert E.do_write(tmp_path, res(pb), hdr)[0].startswith("noop") and len(list(tmp_path.iterdir())) == 4
    assert "# v: x" in (tmp_path / "FWD_EVAL_2026-11-21.csv").read_text()


def prop_write(M, mp, tmp):
    pa = [M.pair_row(H.frow(D1, T1, W9=2.0), H.ts(T1), 1.0, "x")]
    hdr = {"v": "x", "written_at": "2026-11-21T10:00:00+03:00"}
    res = {"pairs": pa, "refused": [], "open_": []}
    M.do_write(tmp, res, hdr)
    assert M.do_write(tmp, res, hdr)[0].startswith("noop"), "тот же результат — новая версия"
    assert sorted(p.name for p in tmp.iterdir()) == ["FWD_EVAL.csv", "FWD_EVAL.md"]


def test_write_mutant_is_caught(tmp_path, monkeypatch):
    (tmp_path / "ok").mkdir()
    (tmp_path / "bad").mkdir()
    prop_write(E, monkeypatch, tmp_path / "ok")
    M = H.mutant("noop_off", ("    if vs:\n        last_md", "    if False:\n        last_md"))
    with pytest.raises((AssertionError, SystemExit)):
        prop_write(M, monkeypatch, tmp_path / "bad")
