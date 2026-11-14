"""S-TA-RUN (`S_TA_SPEC.md` разд. 2, 9, 10; R.G2), тестировщик: `ta_run.gate` отказывает без допуска / без регистрации / при красном `ta_reg.check` / при чужом sha `rck.parquet` ДО чтения RV (№ 30);
`run`: первым S-TA1 (вложение в S-RCK побитно ДО любой записи), перезапись отказана, rck не меняется (TA-M7), лимит времени, F конечен. `nest_bad` — известные ответы на синтетическом rck.
Всё через tmp: `ta_core.inputs/series` подменены (реальная RV и боевой rck не читаются). Мутации — `test_s18_ta_run_mut`."""
import numpy as np
import pandas as pd
import pytest

import test_s18_ta_reg_h as H
import test_s18_ta_run_h as R
from test_s18_ta_reg_h import untouched  # noqa: F401
from test_s18_ta_run_h import G, RUN


def refuse(match, which="all", rigkw=None, prep=None):
    """Детектор: run(which) обязан отказать (SystemExit с match) ДО чтения RV: ни inputs, ни series не вызваны, каталог выходов не изменён."""
    def det(mod, tp, mp):
        r = R.rig(tp, mp, mod, **(rigkw or {}))
        if prep:
            prep(r, mp)
        before = H.snap(r["d"])
        try:
            mod.run(which)
        except SystemExit as e:
            bad = [] if match in str(e) else ["отказ не тот: %s" % e]
        except Exception as e:
            return ["не SystemExit: %r" % e]
        else:
            return ["отказа нет"]
        return bad + ["RV прочитана: %s %s" % (r["rv_reads"], r["calls"])] * bool(r["calls"] or r["rv_reads"]) + ["каталог выходов изменён"] * (H.snap(r["d"]) != before)
    return det


def _drop_row(r, mp):
    r["t"].write_text("\n".join(ln for ln in r["t"].read_text(encoding="utf-8").splitlines() if not ln.startswith("S-TAX")) + "\n", encoding="utf-8")


def _drop_row_check_green(r, mp):
    _drop_row(r, mp)
    mp.setattr(G, "check", lambda: [])


def _rck_other(r, mp):
    r["p"].write_bytes(r["p"].read_bytes() + b"x")


def _existing(r, mp):
    r["d"].mkdir(exist_ok=True)
    (r["d"] / "tap.parquet").write_bytes(b"x")


GATE = {
    "no_admission": refuse("допуск", rigkw=dict(syn=R.SYN_NO)),
    "no_registration": refuse("нет ключа " + G.KEY, rigkw=dict(registered=False)),
    "check_red": refuse("ta_reg --check", prep=_drop_row),
    "id_missing_in_registry": refuse("нет в реестре", prep=_drop_row_check_green),
    "rck_sha_differs": refuse("TA-M7", prep=_rck_other),
    "existing_output_blocks_all": refuse("перезапись отказана", prep=_existing),
}


@pytest.mark.parametrize("name", sorted(GATE))
def test_refusals_on_honest_run(tmp_path, monkeypatch, name):
    assert GATE[name](RUN, tmp_path, monkeypatch) == []


def test_gate_passes_for_honest_registry_and_checks_every_id(tmp_path, monkeypatch):
    R.rig(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(G, "require", lambda i: seen.append(i))
    RUN.gate()
    assert seen == list(H.IDS)


def test_existing_output_unchanged_and_nothing_else_written(tmp_path, monkeypatch):
    r = R.rig(tmp_path, monkeypatch)
    r["d"].mkdir()
    (r["d"] / "tap.parquet").write_bytes(b"x")
    with pytest.raises(SystemExit, match="перезапись отказана"):
        RUN.run("all")
    assert (r["d"] / "tap.parquet").read_bytes() == b"x" and sorted(p.name for p in r["d"].iterdir()) == ["tap.parquet"] and r["calls"] == []


def test_run_all_ta1_first_then_four_series_rck_untouched_no_tmp(tmp_path, monkeypatch):
    r = R.rig(tmp_path, monkeypatch)
    before = H.sha(r["p"])
    info = RUN.run("all")
    assert r["calls"] == ["TA1", "TA", "TAC", "TAX", "TAP"] and list(info) == ["ta", "tac", "tax", "tap"] and r["rv_reads"] == [True]
    assert sorted(p.name for p in r["d"].iterdir()) == ["ta.parquet", "tac.parquet", "tap.parquet", "tax.parquet"] and H.sha(r["p"]) == before
    for nm, kind in RUN.NAMES.items():
        df = pd.read_parquet(r["d"] / ("%s.parquet" % nm))
        s = R.series_of(r["rck"], kind)
        assert list(df.columns) == RUN.COLS and len(df) == 24
        for c in ("d", "t_plus", "rv"):
            assert df[c].to_numpy().tobytes() == r["rck"][c].to_numpy().tobytes()
        assert df["F"].to_numpy().tobytes() == s["F"].tobytes() and df["pi"].to_numpy().tobytes() == s["pi"].tobytes() and df["C"].to_numpy().tobytes() == r["rck"]["C"].to_numpy().tobytes()
    assert not list(r["d"].glob("*.tmp"))
    assert R.ORIG_CHECK(r["t"], r["d"], r["c"], r["s"]) == []     # реестр по-прежнему раньше всех выходов


def test_run_single_series_computes_ta1_for_nest_check_but_writes_only_requested(tmp_path, monkeypatch):
    r = R.rig(tmp_path, monkeypatch)
    RUN.run("tap")
    assert r["calls"] == ["TA1", "TAP"] and [p.name for p in r["d"].iterdir()] == ["tap.parquet"]


def test_ta1_not_nested_writes_nothing_and_stops(tmp_path, monkeypatch):     # R.G2: провал — стоп, ни одного файла, ряды не считались
    r = R.rig(tmp_path, monkeypatch)
    orig = R.CORE.series

    def bad(kind, rv, M=None, C=None, inp=None):
        s = orig(kind, rv, M, C, inp)
        if kind == "TA1":
            s["F"] = s["F"].copy()
            s["F"][5] = np.nextafter(s["F"][5], np.inf)
        return s
    monkeypatch.setattr(R.CORE, "series", bad)
    with pytest.raises(SystemExit, match="не вложен в S-RCK"):
        RUN.run("all")
    assert list(r["d"].glob("*")) == [] and r["calls"] == ["TA1"]


def test_rck_changed_during_run_is_stopped_and_nothing_written(tmp_path, monkeypatch):     # TA-M7
    r = R.rig(tmp_path, monkeypatch)
    orig = R.CORE.series

    def touching(kind, rv, M=None, C=None, inp=None):
        if kind == "TA":
            _rck_other(r, monkeypatch)
        return orig(kind, rv, M, C, inp)
    monkeypatch.setattr(R.CORE, "series", touching)
    with pytest.raises(SystemExit, match="rck.parquet изменился"):
        RUN.run("ta")
    assert list(r["d"].glob("*")) == []


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -1.0])
def test_non_finite_or_non_positive_F_is_refused_no_file(tmp_path, monkeypatch, bad):
    r = R.rig(tmp_path, monkeypatch)
    orig = R.CORE.series

    def broken(kind, rv, M=None, C=None, inp=None):
        s = orig(kind, rv, M, C, inp)
        if kind == "TA":
            s["F"] = s["F"].copy()
            s["F"][3] = bad
        return s
    monkeypatch.setattr(R.CORE, "series", broken)
    with pytest.raises(SystemExit, match="F не конечен"):
        RUN.run("ta")
    assert list(r["d"].glob("*")) == []


def test_time_limit_stops_series(tmp_path, monkeypatch):
    import time
    r = R.rig(tmp_path, monkeypatch)
    orig = R.CORE.series
    monkeypatch.setattr(RUN, "LIMIT", 1)
    monkeypatch.setattr(R.CORE, "series", lambda kind, *a, **kw: (time.sleep(2.5) if kind == "TA" else None, orig(kind, *a, **kw))[1])
    with pytest.raises(SystemExit, match="дольше"):
        RUN.run("ta")
    assert list(r["d"].glob("*")) == []


def test_main_arguments():
    assert RUN.main(["--bogus"]) == 2 and RUN.main([]) == 2 and RUN.main(["--run", "xx"]) == 2


# ---- nest_bad: известные ответы на синтетическом rck ----
def perturb(kind, ser, inp):
    ser, inp = {k: np.array(v, copy=True) for k, v in ser.items()}, {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in inp.items()}
    up = lambda x: np.nextafter(x, np.inf)     # noqa: E731
    if kind == "pi_1ulp":
        ser["pi"][4] = up(ser["pi"][4])
    elif kind == "X1_1ulp":
        ser["X1"][4] = up(ser["X1"][4])
    elif kind == "F_1ulp":
        ser["F"][4] = up(ser["F"][4])
    elif kind == "rv_1ulp":
        inp["rv"][3] = up(inp["rv"][3])
    elif kind == "t_plus_shift":
        inp["t_plus"] = inp["t_plus"] + np.timedelta64(1, "D")
    elif kind == "d_shift":
        inp["d"] = inp["d"] + np.timedelta64(1, "D")
    elif kind == "length":
        inp["n"] = inp["n"] - 1
    return ser, inp


NEST = ["pi_1ulp", "X1_1ulp", "F_1ulp", "rv_1ulp", "t_plus_shift", "d_shift", "length"]


def nest_problems(mod, tp=None, mp=None):
    rck = R.make_rck()
    ser, inp = R.series_of(rck, "TA1"), R.inputs_of(rck)
    bad = ["идентичная копия: %s" % b for b in mod.nest_bad(ser, rck, inp)]
    for k in NEST:
        s2, i2 = perturb(k, ser, inp)
        bad += ["не поймано: %s" % k] * (not mod.nest_bad(s2, rck, i2))
    return bad


def test_nest_bad_honest_known_answers():
    assert nest_problems(RUN) == []
