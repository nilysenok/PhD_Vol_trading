"""S-AM-RUN (`S_AM_SPEC.md` разд. 2, 9, 10; R.G2), тестировщик: `am_run.gate` отказывает без допуска / без регистрации / при красном `am_reg.check` / при чужом sha `rck.parquet` ДО чтения RV (№ 30);
`run`: первым S-AMT, вложение в S-RCK ДО записи, остальные ряды — только при записанном и вложенном `amt.parquet`, перезапись отказана, rck не меняется (AM-M5), лимит времени.
`nest_bad` — известные ответы на синтетическом rck. Всё через tmp: `run_one` подменён (реальная RV t⁺ не читается), боевые файлы не пишутся. Мутации — `test_s18_am_reg_run_mut`."""
import numpy as np
import pandas as pd
import pytest

import test_s18_am_reg_h as H
from test_s18_am_reg_h import G, RUN, untouched  # noqa: F401


def refuse(match, which="amt", rigkw=None, prep=None):
    """Детектор: run(which) обязан отказать (SystemExit с match) ДО чтения RV и без новых файлов в каталоге выходов."""
    def det(mod, tp, mp):
        r = H.rig(tp, mp, mod, **(rigkw or {}))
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
        return bad + ["run_one вызван: %s" % r["calls"]] * bool(r["calls"]) + ["каталог выходов изменён"] * (H.snap(r["d"]) != before)
    return det


def _drop_row(r, mp):
    r["t"].write_text("\n".join(ln for ln in r["t"].read_text(encoding="utf-8").splitlines() if not ln.startswith("S-AMX")) + "\n", encoding="utf-8")


def _drop_row_check_green(r, mp):
    _drop_row(r, mp)
    mp.setattr(G, "check", lambda: [])


def _rck_other(r, mp):
    r["p"].write_bytes(r["p"].read_bytes() + b"x")


def _amt_perturbed(r, mp):
    df = r["frames"]["AMT"].copy()
    df.loc[df["active"], "F"] *= 1 + 1e-6
    r["d"].mkdir(exist_ok=True)
    df.to_parquet(r["d"] / "amt.parquet", index=False)


GATE = {
    "no_admission": refuse("допуск", rigkw=dict(syn=H.SYN_NO)),
    "no_registration": refuse("нет ключа " + G.KEY, rigkw=dict(registered=False)),
    "check_red": refuse("am_reg --check", prep=_drop_row),
    "id_missing_in_registry": refuse("нет в реестре", prep=_drop_row_check_green),
    "rck_sha_differs": refuse("AM-M5", prep=_rck_other),
    "am_without_amt": refuse("S-AMT не записан", which="am"),
    "am_with_perturbed_amt": refuse("не вложен", which="am", prep=_amt_perturbed),
    "amp_without_amt": refuse("S-AMT не записан", which="amp"),
}


@pytest.mark.parametrize("name", sorted(GATE))
def test_refusals_on_honest_run(tmp_path, monkeypatch, name):
    assert GATE[name](RUN, tmp_path, monkeypatch) == []


def test_gate_passes_for_honest_registry_and_checks_every_id(tmp_path, monkeypatch):
    H.rig(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(G, "require", lambda i: seen.append(i))
    RUN.gate()
    assert seen == list(H.IDS)


def test_overwrite_of_existing_output_is_refused_and_file_unchanged(tmp_path, monkeypatch):
    r = H.rig(tmp_path, monkeypatch)
    r["d"].mkdir()
    (r["d"] / "amt.parquet").write_bytes(b"x")
    with pytest.raises(SystemExit, match="перезапись отказана"):
        RUN.run("amt")
    assert (r["d"] / "amt.parquet").read_bytes() == b"x" and sorted(p.name for p in r["d"].iterdir()) == ["amt.parquet"] and r["calls"] == []


def test_run_all_amt_first_then_three_series_rck_untouched_no_tmp(tmp_path, monkeypatch, capsys):
    r = H.rig(tmp_path, monkeypatch)
    before = H.sha(r["p"])
    info = RUN.run("all")
    assert r["calls"] == ["AMT", "AM", "AMX", "AMP"] and list(info) == ["amt", "am", "amx", "amp"] and list(RUN.NAMES) == ["amt", "am", "amx", "amp"]
    assert sorted(p.name for p in r["d"].iterdir()) == ["am.parquet", "amp.parquet", "amt.parquet", "amx.parquet"] and H.sha(r["p"]) == before
    assert pd.read_parquet(r["d"] / "amt.parquet").equals(r["rck"].assign(th_c0=0.0))
    assert info["amt"]["n"] == 24 and info["amt"]["months"] == 2 and info["amt"]["share_theta"] == 0.0 and info["am"]["share_theta"] == 1.0
    assert H.ORIG_CHECK(r["t"], r["d"], r["c"], r["s"]) == []


def test_run_single_non_amt_after_valid_amt_is_allowed(tmp_path, monkeypatch):
    r = H.rig(tmp_path, monkeypatch)
    RUN.run("amt")
    RUN.run("amp")
    assert r["calls"] == ["AMT", "AMP"] and (r["d"] / "amp.parquet").exists()


def test_amt_not_nested_writes_nothing_and_stops(tmp_path, monkeypatch):     # R.G2: провал — стоп, файл не записан
    r = H.rig(tmp_path, monkeypatch)
    bad = r["frames"]["AMT"].copy()
    bad.loc[bad["lam"] > 0, "lam"] *= 1 + 1e-12
    monkeypatch.setattr(RUN, "run_one", lambda kind: bad)
    with pytest.raises(SystemExit, match="не вложен в S-RCK"):
        RUN.run("amt")
    assert sorted(p.name for p in r["d"].glob("*")) == []


def test_rck_changed_during_run_is_stopped(tmp_path, monkeypatch):     # AM-M5
    r = H.rig(tmp_path, monkeypatch)
    monkeypatch.setattr(RUN, "run_one", lambda kind: _rck_other(r, monkeypatch) or r["frames"]["AMT"].copy())
    with pytest.raises(SystemExit, match="rck.parquet изменился"):
        RUN.run("amt")


def test_time_limit_stops_series(tmp_path, monkeypatch):
    import time
    r = H.rig(tmp_path, monkeypatch)
    monkeypatch.setattr(RUN, "LIMIT", 1)
    monkeypatch.setattr(RUN, "run_one", lambda kind: time.sleep(2.5) or r["frames"]["AMT"].copy())
    with pytest.raises(SystemExit, match="дольше"):
        RUN.run("amt")
    assert list(r["d"].glob("*")) == []


def test_main_arguments(tmp_path, monkeypatch, capsys):
    assert RUN.main(["--bogus"]) == 2 and RUN.main([]) == 2 and RUN.main(["--run", "xx"]) == 2


# ---- nest_bad: известные ответы на синтетическом rck ----
def perturb(kind, df):
    df = df.copy()
    act = df["active"].to_numpy()
    if kind == "lam_1e12":
        df.loc[df["lam"] > 0, "lam"] *= 1 + 1e-12
    elif kind == "w_1e15":
        df["w_a"] += 1e-15
    elif kind == "F_active_1e7":
        df.loc[act, "F"] *= 1 + 1e-7
    elif kind == "C_1e7":
        df["C"] *= 1 + 1e-7
    elif kind == "pi_1e7":
        df["pi"] *= 1 + 1e-7
    elif kind == "F_inactive_1e12":
        df.loc[~act, "F"] *= 1 + 1e-12
    elif kind == "rv_1e15":
        df.loc[3, "rv"] += 1e-15
    elif kind == "t_plus_shift":
        df["t_plus"] = df["t_plus"] + pd.Timedelta(days=1)
    elif kind == "d_shift":
        df["d"] = df["d"] + pd.Timedelta(days=1)
    elif kind == "refit_months":
        df.loc[act, "refit_R"] = pd.Timestamp("2020-05-01")
    elif kind == "active_flag":
        df.loc[0, "active"] = True
    elif kind == "length":
        df = df.iloc[:-1]
    return df


NEST = ["lam_1e12", "w_1e15", "F_active_1e7", "C_1e7", "pi_1e7", "F_inactive_1e12", "rv_1e15", "t_plus_shift", "d_shift", "refit_months", "active_flag", "length"]


def nest_problems(mod, tp=None, mp=None):
    rck = H.make_rck()
    bad = ["идентичная копия: %s" % b for b in mod.nest_bad(rck.copy(), rck)]
    for f in (1 + 1e-10, 1 - 1e-9):     # в пределах 1e-8 допустимо
        ok = rck.copy()
        ok.loc[ok["active"], "F"] *= f
        bad += ["допустимое расхождение %s отвергнуто" % f] * bool(mod.nest_bad(ok, rck))
    for k in NEST:
        bad += ["не поймано: %s" % k] * (not mod.nest_bad(perturb(k, rck), rck))
    return bad


def test_nest_bad_honest_known_answers():
    assert nest_problems(RUN) == []
    assert RUN.REL == 1e-8
