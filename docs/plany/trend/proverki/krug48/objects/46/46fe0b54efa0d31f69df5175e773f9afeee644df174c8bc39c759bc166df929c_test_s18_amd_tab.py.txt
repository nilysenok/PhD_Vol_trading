"""AMD-T2, тестировщик: сводка лестницы `amd_tab` (AMD_PLAN разд. 3–5, 7.1, 8; GATES_AMD G4.1, G4.2). Известные ответы — независимый оракул прямо в тесте
(формулы разд. 4–5, константы 1,895 и 0,10 выписаны здесь, а не импортированы). Проверки `chk_*` вызываются на боевом коде (тесты `test_*`) и на мутантах (`test_s18_amd_tab_mut.py`).
Реальная RV не читается; пишется только во временные деревья (`make_tree`, tmp_path); CHECKPOINT, ALL_TRIALS, data/, docs/ не трогаются (№ 145)."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import test_s18_amd_t2h as T

SLOW = os.environ.get("AMD_SLOW") == "1"
T95, DELTA = 1.895, 0.10
L4_SHARE = 0.137061131983525          # S.mem.AM.share_s (S_AM_SYN.csv; GATES_AMD G4.1)


@pytest.fixture(scope="module", autouse=True)
def _guard():
    yield
    T.cleanup()


def verdict(d) -> str:
    """Оракул правила разд. 5: парные разности, SE = sd(ddof=1)/√8, 90 % интервал ±1,895·SE, δ = 0,10."""
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(len(d))
    lo, hi = m - T95 * se, m + T95 * se
    if m >= DELTA and lo > 0:
        return "подавляет"
    if m <= -DELTA and hi < 0:
        return "компенсирует"
    return "не подавляет" if (lo > -DELTA and hi < DELTA) else "не различимо"


def make_d(mean: float, se: float) -> np.ndarray:
    return mean + np.array([1, -1] * 4) * se * math.sqrt(7)       # sd(ddof=1) = se·√8, ровно 8 повторов


def chk_stat(m) -> None:
    """М7: непарный SE / 1,645 / δ ≠ 0,10 / односторонний интервал — известные ответы на построенных D_r."""
    cases = [((0.30, 0.1585), "не различимо"), ((0.095, 0.001), "не подавляет"), ((-0.15, 0.085), "не различимо"), ((0.12, 0.0001), "подавляет"),
             ((-0.12, 0.0001), "компенсирует"), ((0.12, 0.07), "не различимо"), ((0.0, 0.01), "не подавляет"), ((-0.30, 0.05), "компенсирует")]
    for (mu, se), want in cases:
        d = make_d(mu, se)
        got = m.stat(d)
        assert verdict(d) == want, "оракул теста расходится с ожиданием %s" % ((mu, se),)
        assert got[4] == want, "вердикт %s: %s ≠ %s" % ((mu, se), got[4], want)
        assert np.allclose(got[:4], [mu, se, mu - T95 * se, mu + T95 * se], atol=1e-9), "mean/se/lo/hi %s: %s" % ((mu, se), got[:4])


def _lam_df(l3_mem_am, decoys=True):
    rows = [dict(step="L3", scen="mem", kind="AM", lam_star=json.dumps(l3_mem_am))]
    if decoys:      # чужие ряды с другой модой: ступень L2, сценарий «нулевой», ряд AMT
        rows += [dict(step=s, scen=sc, kind=k, lam_star=json.dumps([0.001] * 50)) for s, sc, k in (("L2", "mem", "AM"), ("L3", "null", "AM"), ("L3", "mem", "AMT"))]
    return pd.DataFrame(rows)


def chk_lam(m) -> None:
    """М8: λ_fix = мода λ* ступени L3, «память», ряд AM; ничья — больший λ."""
    assert m.lam_mode(_lam_df([0.1] * 5 + [0.01] * 5 + [0.0] * 2)) == 0.1, "ничья 0,1 / 0,01 — больший"
    assert m.lam_mode(_lam_df([0.1] * 5 + [0.01] * 7 + [0.0] * 3)) == 0.01, "мода 0,01 (не 0,0 и не 0,1)"
    assert m.lam_mode(_lam_df([0.001] * 3 + [0.01] * 3 + [0.1] * 2)) == 0.01, "ничья 0,001 / 0,01 — больший"
    assert m.lam_mode(_lam_df([0.1] * 4 + [0.01] * 3, decoys=False)) == 0.1


def chk_known(m, tree) -> None:
    """М4, М7, М11: синтетические reps с известным ответом: знак доли, парные D, вердикты, телескоп, перестановка."""
    from pathlib import Path
    S = {n: np.array([T.share_of(s, lv, "mem", r) for r in range(8)]) for n, (s, lv) in dict(L0=("L0", "fr"), L1=("L1", "fr"), L2=("L2", "fr"), L3=("L3", "fr"), L4=("L3", "F")).items()}
    P1 = np.array([T.share_of("P1", "fr", "mem", r) for r in range(8)])
    kv = T.kv(m.build())
    assert abs(kv["sh.L2.fr.mem"] - 0.20) < 1e-12, "знак доли: AM лучше AMT ⇒ share > 0 (L2 fr = 0,20)"
    assert abs(kv["lad.L4.share"] - 0.14) < 1e-12 and abs(kv["lad.L3.share"] - 0.60) < 1e-12, "L4 — уровень F (0,14), не F_fr (0,60)"
    D = [0.963 - S["L0"], S["L0"] - S["L1"], S["L1"] - S["L2"], S["L2"] - S["L3"], S["L3"] - S["L4"]]
    for c, d, want in zip(("priznaki", "funkciya", "lambda", "pravilo", "sloi"), D, (None, "не подавляет", "подавляет", "компенсирует", "подавляет")):
        p = "cause." + c
        assert abs(kv[p + ".mean"] - d.mean()) < 1e-12, p + ".mean"
        assert abs(kv[p + ".se"] - d.std(ddof=1) / math.sqrt(8)) < 1e-9, p + ".se (парный: общий шум повтора сокращается)"
        assert kv[p + ".verdict"] == verdict(d) and (want is None or want == verdict(d)), p
    for c in ("funkciya", "lambda", "pravilo", "sloi"):
        assert kv["cause.%s.se" % c] < 1e-9, "парная разность постоянна ⇒ se = 0"
    assert kv["main"] == "lambda", kv["main"]
    assert kv["dext.needed"] == "нет"
    assert abs(kv["tele.sum"] - (S["L0"] - S["L4"]).mean()) < 1e-12 and kv["tele.diff"] < 1e-12, "телескоп Σ Δ = share(L0) − share(L4) (выброшенная ступень рвёт)"
    assert abs(kv["perm.joint"] - (S["L0"] - S["L2"]).mean()) < 1e-12
    assert abs(kv["perm.funkciya_P1.mean"] - (P1 - S["L2"]).mean()) < 1e-12 and abs(kv["perm.lambda_P1.mean"] - (S["L0"] - P1).mean()) < 1e-12
    assert kv["perm.verdict"] == "устойчиво"
    DT = np.array([T.share_of("D-tie", "fr", "mem", r) for r in range(8)]) - S["L3"]     # знак «плюс — подавляет»: share(D-tie) − share(L3)
    JT = S["L1"] - S["L3"]
    for pre, d in (("dtie", DT), ("joint_L1_L3", JT)):
        assert abs(kv[pre + ".mean"] - d.mean()) < 1e-12 and kv[pre + ".verdict"] == verdict(d), pre
    assert kv["joint_L1_L3.note"].startswith("диагностика") and "в отнесение не входит" in kv["joint_L1_L3.note"], "пометка диагностики у joint_L1_L3"
    assert kv["lam_fix"] == 0.1 and kv["in.delta"] == 0.10 and kv["in.t95"] == 1.895 and kv["in.n_rep"] == 8, "константы правила разд. 5"


def chk_real(m, tree) -> None:
    """М3, М4: L4 = прежний допуск побитно (G4.1): share_s = 0,137061131983525; L4 мерится на F, не на F_fr."""
    kv = T.kv(m.build())
    syn = pd.read_csv(T.SYN, dtype=str).set_index("key")["value"]
    assert float(syn["S.mem.AM.share_s"]) == L4_SHARE
    assert kv["lad.L4.share"] == L4_SHARE and kv["sh.L3.F.mem"] == L4_SHARE, "share L4 (уровень F) ≠ 0,137061131983525: %r" % kv["lad.L4.share"]
    assert kv["lad.L3.share"] != kv["lad.L4.share"] and kv["repro.exact"] == "да" and kv["repro.max_abs_diff"] == 0.0, "сверка L4 с S_AM_SYN.csv"
    bad = [(k, a, b) for k, a, b in m.repro(pd.read_parquet(m.REPS_P), float(syn["A.g_s.0"])) if a != b]
    assert not bad, bad


def chk_readonly(m, tree) -> None:
    """М5: `--check` ничего не пишет — sha256 и mtime таблицы, отчёта, reps.parquet, CHECKPOINT, ALL_TRIALS до и после (№ 123)."""
    assert m.main(["--write"]) == 0
    files = [p for p in tree.rglob("*.*") if p.suffix != ".py"]
    for p in files:
        T.old(p)
    before = T.sig(files)
    assert m.main(["--check"]) == 0, "честный --check на пересчитанной таблице должен быть ok"
    assert T.sig(files) == before, "--check изменил выходы"


def chk_write_scope(m, tree) -> None:
    """М10: `--write` пишет только AMD_LADDER.csv; ключи CHECKPOINT и реестр ALL_TRIALS не затронуты."""
    watch = [tree / "docs/otchety/harj_x1/CHECKPOINT.json", tree / "docs/otchety/harj_x1/ALL_TRIALS.csv", tree / "data/regen/harj_struct/AMD/reps.parquet", T.SYN]
    watch = [tree / "docs/otchety/harj_struct/S_AM_SYN.csv"] + watch[:3]
    before = T.sig(watch)
    assert m.main(["--write"]) == 0
    assert T.sig(watch) == before, "--write затронул CHECKPOINT / ALL_TRIALS / reps / S_AM_SYN"
    new = {p.name for p in tree.rglob("*.*") if p.suffix != ".py"}
    assert new == {p.name for p in watch} | {"AMD_LADDER.csv"}, new


def test_stat_known_answers():
    from models_v2.s18 import amd_tab as M
    chk_stat(M)


def test_lam_mode_known_answers():
    from models_v2.s18 import amd_tab as M
    chk_lam(M)


@pytest.mark.parametrize("chk", [chk_known])
def test_synthetic_known_answers(chk, tmp_path):
    tree = T.make_tree(tmp_path, T.synth())
    chk(T.load("tab", tree), tree)


def test_real_L4_equals_old_tolerance_bitwise(tmp_path):
    tree = T.make_tree(tmp_path)
    chk_real(T.load("tab", tree), tree)


def test_check_reads_only(tmp_path):
    tree = T.make_tree(tmp_path)
    chk_readonly(T.load("tab", tree), tree)


def test_write_touches_only_ladder(tmp_path):
    tree = T.make_tree(tmp_path)
    chk_write_scope(T.load("tab", tree), tree)


def test_check_fails_without_ladder_and_on_changed_ladder(tmp_path):
    tree = T.make_tree(tmp_path)
    m = T.load("tab", tree)
    assert m.check() and any("AMD_LADDER" in b for b in m.check()), "нет таблицы ⇒ отказ"
    m.main(["--write"])
    assert m.check() == []
    txt = (tree / "docs/otchety/harj_struct/AMD_LADDER.csv").read_text(encoding="utf-8")
    (tree / "docs/otchety/harj_struct/AMD_LADDER.csv").write_text(txt.replace("lam_fix,0.1", "lam_fix,0.01", 1), encoding="utf-8")
    assert any("AMD_LADDER" in b for b in m.check()), "подмена числа в таблице должна ловиться пересчётом"


def test_state_and_lam_fix_refusals(tmp_path):
    d = T.synth()
    m = T.load("tab", T.make_tree(tmp_path / "a", d[d["step"] != "D-tie"]))
    with pytest.raises(SystemExit):
        m.build()          # выброшена ступень — состав не 9 × 2 × 2 × 8
    m2 = T.load("tab", T.make_tree(tmp_path / "b", d.assign(lam_fix=0.01)))
    with pytest.raises(SystemExit):
        m2.build()         # λ_fix файла ≠ моде L3


def test_cli_check_changes_nothing_in_real_tree():
    real = [T.REPS, T.H / "AMD_LADDER.csv", T.H / "AMD_REPORT.md", T.CP, T.TR]
    before = T.sig(real)
    for mod in ("amd_tab",) + (("amd_run",) if SLOW else ()):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18." + mod, "--check"], cwd=T.ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode in (0, 1), r.stdout + r.stderr
    assert T.sig(real) == before, "боевые выходы изменены проверкой"
