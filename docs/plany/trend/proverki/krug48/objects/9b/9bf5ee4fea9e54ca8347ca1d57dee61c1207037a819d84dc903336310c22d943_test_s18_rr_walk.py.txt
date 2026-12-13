"""RR-CORE-T, CT.G2: проход S-RR (`models_v2/s18/rr_walk.py`; S_RR_SPEC разд. 3, 4, 8). Ожидания выписаны независимо от `rr_walk_chk`.
Модуль под тестом — боевой, при `RR_MUT_DIR` — `rr_walk.py` оттуда (мутанты М3, М6, PIT — `test_s18_rr_walk_mut.py`).
Реальные данные — только побитные сверки вложений (Н1–Н3 с архивами R/rck, RD/rcd) и PIT; печатей λ*, G, потерь S-RR нет (вывод прохода глушится)."""
import contextlib
import copy
import importlib.util
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import rd_walk as RDW
from models_v2.s18 import rr_data as RR

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("lam", "w", "G", "c", "m", "theta", "C")


def _module():
    d = os.environ.get("RR_MUT_DIR")
    if not d or not (Path(d) / "rr_walk.py").exists():
        from models_v2.s18 import rr_walk
        return rr_walk
    spec = importlib.util.spec_from_file_location("rr_walk_under_test", Path(d) / "rr_walk.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RW = _module()
D_P = pd.Timestamp("2021-06-01")


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


@pytest.fixture(scope="module")
def ref():
    x, gap, D = CW.inputs("CK")                 # независимый вызов, не кэш модуля под тестом
    return x, D, RR.load()


def _target(kind, ref_):
    x, D, days = ref_
    if kind == "rrkp":
        return RR.perm_target(x, days, D_P)
    t = RR.targets(x, days)
    return {"rrk": t["rv_star"], "rrd": t["rv_star"], "rrkl": t["rv_l"]}[kind]


@pytest.mark.parametrize("kind", ["rrk", "rrkl", "rrd", "rrkp"])
def test_ctx_trains_on_target_and_validates_on_real_rv(kind, ref):
    x, D, days = ref
    tgt = _target(kind, ref)
    ctx = RW.ctx_of(kind, D_P if kind == "rrkp" else None)
    assert np.array_equal(ctx.rv, x["rv"].to_numpy(float)), "валидация (ctx.rv) должна быть по реальной RV"
    assert np.array_equal(ctx.D.rv, tgt), "Data.rv — цель обучения"
    assert not np.array_equal(ctx.rv, ctx.D.rv), "цель обучения ≠ RV: иначе ряд тождествен S-RCK"
    ratio = ctx.x0 / (tgt * np.exp(-ctx.lnf0))
    assert float(np.max(np.abs(ratio - 1.0))) <= 1e-12, "x0 = цель/F(0) (c, m по цели)"


@pytest.mark.parametrize("kind", ["rrk", "rrd", "rrkp"])
def test_features_equal_s_rck_bitwise(kind, ref):
    _, D, _ = ref
    ctx = RW.ctx_of(kind, D_P if kind == "rrkp" else None)
    bad = [k for k in CM.FIELDS if k != "rv" and not np.array_equal(getattr(ctx.D, k), getattr(D, k))]
    assert not bad, "признаки Data отличаются от S-RCK: %s" % bad
    assert ctx.D is not D, "Data копируется, а не мутируется на месте"


def _bit(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False


def _rv(ref_):
    return ref_[0]["rv"].to_numpy(float)


def test_n1_target_equals_rv_gives_s_rck_bitwise(ref):
    df = RW.assemble("rrk", quiet(RW.walk, "rrk", None, None, _rv(ref)))
    assert _bit(df, pd.read_parquet(W.R_DIR / "rck.parquet")), "Н1: S-RRK при y* ≡ y ≠ S-RCK побитно"


def test_n2_target_equals_rv_gives_s_rcd_bitwise(ref):
    df = RW.assemble("rrd", quiet(RW.walk, "rrd", None, None, _rv(ref)))
    assert _bit(df, pd.read_parquet(RDW.RD_DIR / "rcd.parquet")), "Н2: S-RRD при y* ≡ y ≠ S-RCD побитно"


def test_n1_is_sensitive_to_1e_minus_7_in_target(ref):
    """Контроль силы Н1: цель RV·(1 + 1e-7) побитно ≠ S-RCK (иначе «побитно» ничего не доказывает)."""
    df = RW.assemble("rrk", quiet(RW.walk, "rrk", None, None, _rv(ref) * (1.0 + 1e-7)))
    assert not _bit(df, pd.read_parquet(W.R_DIR / "rck.parquet"))


@pytest.mark.parametrize("k", [0.5, 2.0])
def test_n3_homogeneity_lambda_equal_theta_1e9(k, ref):
    rck = pd.read_parquet(W.R_DIR / "rck.parquet")
    df = RW.assemble("rrk", quiet(RW.walk, "rrk", None, None, k * _rv(ref)))
    assert np.array_equal(df["lam"].to_numpy(), rck["lam"].to_numpy(), equal_nan=True)
    names = W.names("CK")
    assert float(np.max(np.abs(df[names].to_numpy() - rck[names].to_numpy()))) <= 1e-9


def _month(RWm, a_pos=None):
    ctx = RWm.ctx_of("rrk")
    xd = pd.DatetimeIndex(ctx.x["d"])
    act = [(a, b) for a, b in W.month_bounds(ctx) if xd[a] >= pd.Timestamp("2020-08-03") and b < len(xd)]
    return act[0] if a_pos is None else act[a_pos], xd


@pytest.mark.parametrize("pos", [0, 20])
def test_rrkp_unclosed_pairs_keep_real_rv_and_closed_pairs_are_permuted(pos, ref):
    """Контракт: на дате D пары с t⁺ > D не входят в обучение (`perm_target` отдаёт реальную RV); пул прохода — только t⁺ ≤ D."""
    x, D, _ = ref
    (a, b), xd = _month(RW, pos)
    Dd = xd[a]
    tp = pd.DatetimeIndex(x["t_plus"])
    ctx = RW.ctx_of("rrkp", D=Dd)
    rv = x["rv"].to_numpy(float)
    assert np.array_equal(ctx.D.rv[tp > Dd], rv[tp > Dd]), "пары t⁺ > D обязаны нести реальную RV"
    assert not np.array_equal(ctx.D.rv[tp <= Dd], rv[tp <= Dd]), "закрытые пары — переставленные δ"
    pool = RL.pool_of("CK", ctx.D, ctx.x, a)
    assert len(pool) > 0 and (tp[pool] <= Dd).all(), "в обучение попадают только закрытые пары"


@pytest.mark.parametrize("pos", [0, 20])
def test_rrkp_month_ignores_corrupted_future_sessions_boevoy_path(pos, ref, monkeypatch):
    """PIT: порча rv_star сессий > D в складе не меняет месяц D (путь — `RW.month_p` без подмены цели)."""
    (a, b), xd = _month(RW, pos)
    r0 = quiet(RW.month_p, a, b)
    days2 = RW.base()["days"].copy()
    days2.loc[days2["date"] > xd[a], "rv_star"] *= 7.0
    monkeypatch.setitem(RW.base(), "days", days2)
    r2 = quiet(RW.month_p, a, b)
    for q in KEYS:
        assert np.array_equal(np.asarray(r0[q]), np.asarray(r2[q]), equal_nan=True), q


@pytest.mark.parametrize("pos", [0, 20])
def test_month_p_hands_fit_month_the_perm_ctx_of_its_own_date(pos, ref, monkeypatch):
    """Боевой путь S-RRKp: `fit_month` получает ctx на дату D = x.d[a] (Data.rv = perm_target(D), ctx.rv = RV) и пул t⁺ ≤ D."""
    x, _, days = ref
    (a, b), xd = _month(RW, pos)
    seen = {}

    def spy(ctx, P, dp, c0, mode, rule="blocks"):
        seen.update(ctx=ctx, P=np.asarray(P), mode=mode, rule=rule)
        return {"stub": True}

    monkeypatch.setattr(W, "fit_month", spy)
    RW.month_p(a, b)
    ctx = seen["ctx"]
    assert np.array_equal(ctx.D.rv, RR.perm_target(x, days, xd[a])), "ctx месяца — цель, переставленная на дату D этого месяца"
    assert np.array_equal(ctx.rv, x["rv"].to_numpy(float))
    assert (seen["mode"], seen["rule"]) == ("R", "blocks")
    assert (pd.DatetimeIndex(x["t_plus"])[seen["P"]] <= xd[a]).all()


def test_rrk_month_ignores_future_targets_of_unclosed_pairs():
    (a, b), xd = _month(RW, 0)
    base = RW.ctx_of("rrk")
    tp = pd.DatetimeIndex(base.x["t_plus"])
    t0 = RW.target_of("rrk")
    t2 = np.where(tp > xd[a], t0 * 7.0, t0)
    res = [W.fit_month(c, RL.pool_of("CK", c.D, c.x, a), c.dp[a:b], c.x["C"].to_numpy(float)[a:b], "R", "blocks")
           for c in (RW.ctx_of("rrk"), RW.ctx_of("rrk", target=t2))]
    for q in KEYS:
        assert np.array_equal(np.asarray(res[0][q]), np.asarray(res[1][q]), equal_nan=True), q


def test_rrkp_requires_date_and_wrappers_do_not_mutate_base():
    with pytest.raises(ValueError):
        RW.ctx_of("rrkp")
    b = RW.base()
    before = copy.copy(b["D"].rv)
    RW.ctx_of("rrk")
    assert np.array_equal(b["D"].rv, before)


def run_entry(args, module="models_v2.s18.rr_walk_chk"):
    """Точка входа CLI: запуск как процесс. Возвращает (rc, stdout)."""
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", module, *args], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout


def did_check(rc, out, flag):
    """Вход выполнил проверку: печатает итог «<flag>: ok» и rc 0 (молчание при rc 0 — не проверка, № 187)."""
    return rc == 0 and ("%s: ok" % flag) in out


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="CLI боевого дерева")
class TestCli:
    def test_judge_rejects_silent_entry(self, tmp_path):
        silent = tmp_path / "silent_mod.py"
        silent.write_text("def main(argv):\n    return 0\n")      # как `rr_walk_chk` без `if __name__`: импорт и тишина
        r = subprocess.run([sys.executable, str(silent), "--check-pit"], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout == ""
        assert not did_check(r.returncode, r.stdout, "--check-pit")   # молчаливый rc 0 судья не принимает
        assert did_check(0, "--check-pit: ok\n", "--check-pit")
        assert not did_check(1, "--check-pit: ok\n", "--check-pit")

    def test_chk_module_entry_really_checks(self):
        rc, out = run_entry(["--check-pit"])
        assert did_check(rc, out, "--check-pit"), "`-m rr_walk_chk` молча даёт rc %d, вывод %r" % (rc, out[-200:])

    def test_rr_walk_entry_really_checks_nest(self):
        rc, out = run_entry(["--check-nest"], module="models_v2.s18.rr_walk")
        assert did_check(rc, out, "--check-nest"), (rc, out[-300:])

    def test_chk_module_without_args_is_not_silent_rc0(self):
        rc, out = run_entry([])
        assert rc != 0 and out.strip(), "без аргументов: справка и rc ≠ 0, не молчание"
