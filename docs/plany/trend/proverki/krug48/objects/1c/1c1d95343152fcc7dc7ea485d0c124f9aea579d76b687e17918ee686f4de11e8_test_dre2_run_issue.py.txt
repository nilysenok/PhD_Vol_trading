"""E5T / лист E4b, `dre2_run.issue` / `check` / `checks` / `_same_rows` (№ 174, 182 в, 171, 204 г, 178): запись только после шага 15, повтор d, retro, `--check` читает тем же путём; сверка R-ARX."""
import copy

import numpy as np
import pandas as pd
import pytest

from dre2_fakes import CUT, LATE, NOW, RUN, T_EXP, VY, base, ext, fresh, make_deps, patch_top
from dre2_helpers import IO, guard, refuses  # noqa: F401


def rows(p):
    return VY.read_rows(p.vypusk)


def snap(p):
    return IO.snapshot([p.code_root])


def make_o():
    b = base()
    return dict(x=ext(b["x"], 1.0), rck=ext(b["rck"], 1.0), wa1=ext(b["wa1"]), w8=ext(b["w8"]), w9=ext(b["w9"]), dre=ext(b["dre"]), drr=ext(b["drr"]), t_exp=T_EXP)


def test_issue_success_writes_after_checks_repeat_is_noop_check_reads(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    deps, _ = make_deps()
    rec = RUN.issue("2026-11-10", paths=p, deps=deps, now=NOW)
    assert rec["status"] == "prospective" and rec["before_any_session"] and rec["arx"] == "ok" and set(rec) == set(VY.KEYS)
    assert len(rows(p)) == 1 and (p.nodes / "k23.parquet").exists() and (p.nodes / "cfg8.parquet").exists()
    assert "data/fwd2/SBER/SBER_2026-11-10_main.parquet" in rec["sha_inputs"] and "data/fwd2/SBER/SBER_2026-11-11_main.parquet" not in rec["sha_inputs"], "№ 178"
    assert set(rec["F"]) == set(VY.F_KEYS) and all(v > 0 for v in rec["F"].values()) and rec["t_plus_exp"] == "2026-11-11" and rec["t_plus_changed"] is False
    log = [r for r in VY.read_rows(p.runlog) if r["mode"] == "issue"]
    assert len(log) == 1 and set(log[0]["seconds"]) == set(RUN.STEPS) and len(RUN.STEPS) == 16
    assert {k for k, v in log[0]["seconds"].items() if v is None} == {"11_k_store", "12_w9", "13_wdr_store", "14_dr"}, "шаги 11–14 меряет боевой top_stage (здесь подменён)"
    assert set(pd.read_parquet(p.nodes / "k23.parquet").columns) == {"date", "t_plus", "sigma2_k2"}, "rv в nodes не пишется"
    RUN.issue("2026-11-10", paths=p, deps=deps, now=NOW + pd.Timedelta(minutes=5).to_pytimedelta())      # иной момент, то же содержимое
    assert len(rows(p)) == 1, "повтор того же d дописал строку"
    before = snap(p)
    assert RUN.check("2026-11-10", p, deps, watch=[p.code_root]) == []
    assert snap(p) == before, "--check изменил файлы (снимок, № 204 г)"


def test_issue_with_real_top_stage_all_16_steps_timed_and_arx_ok(tmp_path):
    """Шаги 11–14 — боевые (склад K, W8/W9, склад wdr, DRe/DRr) на строке выпуска; E2/E3/E4a — подставные."""
    from dre2_fakes import RealSrc
    p = fresh(tmp_path)
    deps, _ = make_deps(src=RealSrc, real_k1=True)
    rec = RUN.issue("2026-11-10", paths=p, deps=deps, now=NOW)
    log = [r for r in VY.read_rows(p.runlog) if r["mode"] == "issue"][0]
    assert all(v is not None for v in log["seconds"].values()) and log["arx_now"] in ("ok", "ok (1e-12 в 2026-11)") and rec["status"] == "prospective"
    assert all(v > 0 for v in rec["F"].values())


def test_repeat_with_other_content_refused_and_other_time_is_noop(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    RUN.issue("2026-11-10", paths=p, deps=make_deps()[0], now=NOW)
    r2 = copy.deepcopy(rows(p)[0])
    r2["F"]["DRe"] *= 1.000001
    before = p.vypusk.read_bytes()
    refuses(IO.Refusal, VY.write_record, r2, p.vypusk)
    assert p.vypusk.read_bytes() == before


@pytest.mark.parametrize("fail", ["nodes", "w5", "rck", "wa1"])
def test_failed_link_writes_only_refusal_row_no_nodes_no_runlog(tmp_path, monkeypatch, fail):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    refuses(RuntimeError, RUN.issue, "2026-11-10", paths=p, deps=make_deps(fail)[0], now=NOW)       # отказ поднимается повторно
    rr = rows(p)
    assert len(rr) == 1 and rr[0]["status"] == "нет выпуска" and "подложенный" in rr[0]["reason"] and rr[0]["F"] is None
    assert not p.nodes.exists() and not [r for r in VY.read_rows(p.runlog) if r["mode"] == "issue"]


def test_step15_failure_distorted_archive_row_refusal_row_nodes_untouched_then_issue_allowed(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    d_bad, _ = make_deps()
    orig = d_bad.rck_at

    def distorted(*a, **k):
        r, c = orig(*a, **k)
        r = r.copy()
        r.loc[5, "F"] = r.loc[5, "F"] * 1.000000001                  # архивная строка искажена на 1e-9: цепочка считается, шаг 15 (R-ARX) обязан отказать
        return r, c
    d_bad.rck_at = distorted
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=p, deps=d_bad, now=NOW)
    assert [r["status"] for r in rows(p)] == ["нет выпуска"] and not p.nodes.exists()
    RUN.issue("2026-11-10", paths=p, deps=make_deps()[0], now=NOW)
    assert [r["status"] for r in rows(p)] == ["нет выпуска", "prospective"]
    refuses(IO.Refusal, VY.write_record, VY.refusal_record("2026-11-10", "поздний отказ", NOW), p.vypusk)


def test_late_write_and_force_retro_give_retro(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path / "a")
    assert RUN.issue("2026-11-10", paths=p, deps=make_deps()[0], now=LATE)["status"] == "retro"
    q = fresh(tmp_path / "b")
    r = RUN.issue("2026-11-10", paths=q, deps=make_deps()[0], now=NOW, force_retro=True)
    assert r["status"] == "retro" and r["before_any_session"] is True and [x["mode"] for x in VY.read_rows(q.runlog) if x["mode"] != "check-arx"] == ["retro"]


def test_check_goes_through_issue_write_false_and_detects_mismatch(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    deps, _ = make_deps()
    assert RUN.check("2026-11-10", p, deps, watch=[p.code_root]) != [], "d не записан — сверка с записью обязана сообщить"
    seen, real = [], RUN.issue
    monkeypatch.setattr(RUN, "issue", lambda *a, **k: (seen.append(k), real(*a, **k))[1])
    RUN.issue("2026-11-10", paths=p, deps=deps, now=NOW)
    seen.clear()
    assert RUN.check("2026-11-10", p, deps, watch=[p.code_root]) == [] and seen and seen[0]["write"] is False, "check идёт тем же issue(write=False) (№ 182 в)"
    line = p.vypusk.read_text(encoding="utf-8")
    r = rows(p)[0]
    r["F"]["DRe"] *= 1.5
    p.vypusk.write_text(VY.json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")       # подмена записанной строки
    assert any("не совпала" in b for b in RUN.check("2026-11-10", p, deps, watch=[p.code_root]))
    p.vypusk.write_text(line, encoding="utf-8")


def test_same_rows_exact_tol_and_refusals():
    old = pd.DataFrame({"a": np.arange(2198, dtype=float) + 1.0, "n": np.arange(2198)})
    assert RUN._same_rows(old.copy(), old, "t") == "exact"
    assert RUN._same_rows(pd.concat([old, old.iloc[[-1]]], ignore_index=True), old, "t") == "exact"      # продлённый кадр: строки сверх архива не сверяются
    tol = old.copy()
    tol.loc[2195, "a"] *= 1 + 1e-13
    assert RUN._same_rows(tol, old, "t") == "tol", "последний месяц допускает 1e-12"
    for name, (i, col, val) in {"ранняя строка 1e-13": (100, "a", old.loc[100, "a"] * (1 + 1e-13)), "последний месяц 1e-9": (2195, "a", old.loc[2195, "a"] * (1 + 1e-9)),
                                "NaN вместо числа": (2195, "a", np.nan), "целочисленный столбец в последнем месяце": (2195, "n", 7)}.items():
        bad = old.copy()
        bad.loc[i, col] = val
        refuses(IO.Refusal, RUN._same_rows, bad, old, name)
    shifted = old.copy()
    shifted["a"] = np.r_[old["a"].to_numpy()[1:], 9.0]                                  # строка сверки сдвинута на +1
    refuses(IO.Refusal, RUN._same_rows, shifted, old, "shift")
    refuses(IO.Refusal, RUN._same_rows, old.iloc[:-1], old, "узел выброшен")
    refuses(IO.Refusal, RUN._same_rows, old[["n", "a"]], old, "порядок столбцов")
    refuses(IO.Refusal, RUN._same_rows, old.astype({"n": float}), old, "dtype")


def test_checks_pair_finite_and_archive_rows():
    o = make_o()
    assert RUN.checks(CUT, o) == "ok"
    bad = dict(o, dre=o["dre"].iloc[:-1])                                                 # длина
    refuses(IO.Refusal, RUN.checks, CUT, bad)
    b2 = dict(o, w9=o["w9"].copy())
    b2["w9"].loc[b2["w9"].index[-1], "t_plus"] = pd.Timestamp("2026-11-12")               # пара последней строки ≠ (d, t⁺_ожид)
    refuses(IO.Refusal, RUN.checks, CUT, b2)
    refuses(IO.Refusal, RUN.checks, pd.Timestamp("2026-11-09"), o)                          # день календаря сдвинут
    b3 = dict(o, drr=o["drr"].copy())
    b3["drr"].loc[b3["drr"].index[-1], "F"] = np.nan
    refuses(IO.Refusal, RUN.checks, CUT, b3)
    b3["drr"].loc[b3["drr"].index[-1], "F"] = -1.0
    refuses(IO.Refusal, RUN.checks, CUT, b3)
    b4 = dict(o, rck=o["rck"].copy())
    b4["rck"].loc[b4["rck"].index[7], "F"] *= 1.0000001                                    # архивная строка искажена
    refuses(IO.Refusal, RUN.checks, CUT, b4)


def test_arx_of_requires_ok_row_for_same_code(tmp_path):
    p = fresh(tmp_path)
    code = RUN.load_freeze(p)[0]
    assert RUN.arx_of(p, code) == "ok"
    refuses(IO.Refusal, RUN.arx_of, p, "0" * 64)
