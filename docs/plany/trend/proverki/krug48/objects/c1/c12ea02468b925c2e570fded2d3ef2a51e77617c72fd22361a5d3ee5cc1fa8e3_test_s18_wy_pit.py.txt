"""W10-Y, PIT, отказы `run`, `--check`: `a_*(yw, ...)` берут модуль `yw` (честный `wy_walk` или мутантная копия). Seed PIT — 71704 (`test_s18_wy_ver.SEED_PIT`).
Узлы, границы, sd, ортогонализация, λ_N — только по T месяца; порча будущего не меняет прогноз ≤ d*; порча RV и F_A пула не меняет λ_N, узлы и масштабы. Реальная RV не читается."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import ws_syn as SS
import test_s18_wy_ver as V
from test_s18_wy_ver import CAUGHT, VARS, D0, _expect_refuse, run_df, world  # noqa: F401

V_MIN = 630


def pit_world():
    if "pit" not in V._C:
        V._C["pit"] = KS.with_rv(D0(), SS.redist(D0(), V.SEED_PIT))
    return V._C["pit"]


def act_months(Ds):
    from models_v2.s16 import x1_ya_walk as YA
    pos = YA.month_starts(D0()["x"]["d"])
    return pos, [a for a in pos if len(RL.pool_of("CK", None, D0()["x"], a)) >= V_MIN]


def a_pit_future(yw):
    """Порча будущих RV (t⁺ > d*), F_A, S-RCK и z (d > d*) не меняет прогнозы ≤ d* ни у одного из трёх рядов; d* — D + 3 и D + 9 внутри месяца (узлы, sd, λ_N — не из будущего и не из R)."""
    Ds, rng = pit_world(), np.random.default_rng(V.SEED_PIT)
    _, act = act_months(Ds)
    base = {v: run_df(yw, Ds, v)["F"].to_numpy() for v in VARS}
    for i in (act[40] + 3, act[70] + 9):
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > Ds["d"][i], Ds["d"] > Ds["d"][i]
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in VARS:
            assert run_df(yw, C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после d* меняет прогноз ≤ d*" % v


def a_pit_pair(yw):
    """Последняя пара пула: порча её RV и F_A меняет Y1; порча её S-RCK — нет."""
    Ds = pit_world()
    pos, act = act_months(Ds)
    i = act[40] + 3
    a = max(p for p in pos if p <= i)
    P = RL.pool_of("CK", None, D0()["x"], a)
    j = int(P[np.argmax(D0()["tp"][P])])
    base = run_df(yw, Ds, "wy1")["F"].to_numpy()[a: i + 1].tobytes()
    ch = {}
    for key in ("rv", "F0", "FR"):
        C = dict(Ds, **{key: Ds[key].copy()})
        C[key][j] *= 50.0
        ch[key] = run_df(yw, C, "wy1")["F"].to_numpy()[a: i + 1].tobytes() != base
    assert ch["rv"] and ch["F0"], "порча RV / F_A пары пула не меняет Y1 — проверка слепа"
    assert not ch["FR"], "Y1 зависит от S-RCK пары пула"


def a_lamn_state_only(yw):
    """λ_N, edf, edf_U, узлы и масштабы s_j — функции X_T (состояние z, даты): порча RV и F_A всего пула и всех строк не меняет их побитно (при этом прогноз меняется)."""
    Ds = pit_world()
    rng = np.random.default_rng(V.SEED_PIT + 1)
    cols = ["lam_N", "edf", "edf_U", "ndeg", "sN_1", "sN_2", "sN_3"] + ["xi_%d_%d" % (j, k) for j in (1, 2, 3) for k in (1, 2, 3)]
    b0 = run_df(yw, Ds, "wy1")
    C = dict(Ds, rv=Ds["rv"] * np.exp(rng.normal(0, 1.0, len(Ds["rv"]))), F0=Ds["F0"] * np.exp(rng.normal(0, 0.5, len(Ds["F0"]))))
    b1 = run_df(yw, C, "wy1")
    for c in cols:
        assert b0[c].to_numpy().tobytes() == b1[c].to_numpy().tobytes(), "%s зависит от RV / F_A (должна быть только функцией X_T)" % c
    assert b0["F"].to_numpy().tobytes() != b1["F"].to_numpy().tobytes(), "стенд слеп: прогноз не изменился"


def a_hook_honest(yw):
    """Хук ksrc = T (узлы по тем же строкам, что по умолчанию) воспроизводит проход побитно: хук не меняет честный путь."""
    Ds = pit_world()
    a = run_df(yw, Ds, "wy1")["F"].to_numpy().tobytes()
    assert run_df(yw, Ds, "wy1", ksrc=lambda a_, T, R: T)["F"].to_numpy().tobytes() == a


def mut_pool(Ds):
    base = lambda a: RL.pool_of("CK", None, D0()["x"], a)  # noqa: E731
    return lambda a: np.append(base(a), a) if len(base(a)) >= V_MIN else base(a)


def a_guard(yw):
    """«Закрыто + 1» (пара дня D в пуле активного месяца) — отказ сторожем t⁺ > D у трёх рядов."""
    Ds = world("null")
    for v in VARS:
        _expect_refuse(lambda: yw.walk(Ds, v, pool=mut_pool(Ds)), "%s: пул с парой дня D" % v)


def a_default_pool(yw):
    """Пул по умолчанию = `r_loss.pool_of("CK")` (t⁺ ≤ D) и активность = n ≥ 630."""
    Ds = world("null")
    for v in VARS:
        for a, b, r in yw.walk(Ds, v):
            P = RL.pool_of("CK", None, Ds["x"], a)
            assert r["n"] == len(P) and r["active"] == (len(P) >= V_MIN) and (not len(P) or Ds["tp"][P].max() <= Ds["d"][a])


def a_register(yw, mp, tmp_path):
    """Без регистрации счёт отказан до чтения данных."""
    mp.setattr(yw, "OUT", tmp_path)
    mp.setattr(yw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("достигнут load до отказа реестра")))
    mp.setattr(yw.REG, "require", lambda *a, **k: (_ for _ in ()).throw(SystemExit("нет в реестре (подмена)")))
    _expect_refuse(lambda: yw.run("wy1"), "запуск без регистрации")


def a_repeat(yw, mp, tmp_path):
    """Повторная запись при существующем файле отказана до расчёта; содержимое не изменено."""
    (tmp_path / "W10-Y1.parquet").write_bytes(b"x")
    mp.setattr(yw, "OUT", tmp_path)
    mp.setattr(yw.REG, "require", lambda *a, **k: None)
    mp.setattr(yw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("достигнут load при существующем файле")))
    _expect_refuse(lambda: yw.run("wy1"), "повторная запись")
    assert (tmp_path / "W10-Y1.parquet").read_bytes() == b"x"


def a_run_unknown(yw, mp):
    """Проверочные варианты (y1q, y1f, y1big) и неизвестные не записываются."""
    mp.setattr(yw.REG, "require", lambda *a, **k: None)
    mp.setattr(yw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("load")))
    for v in ("y1q", "y1f", "y1big", "wy9"):
        _expect_refuse(lambda: yw.run(v), "запись варианта %s" % v)


def _stub_run(yw, mp, tmp_path, Ds, ref_mut=None, load=None):
    """`run` на синтетике: загрузка подменена кадром Ds (rv — синтетика), `rck` подменён файлом из d, t_plus, rv того же прохода (ref_mut — порча), OUT — tmp_path."""
    df0 = run_df(yw, Ds, "wy1")
    ref = df0[["d", "t_plus", "rv"]].copy()
    if ref_mut:
        ref = ref_mut(ref)
    ref.to_parquet(tmp_path / "rck.parquet")
    mp.setattr(yw, "OUT", tmp_path / "o")
    (tmp_path / "o").mkdir(exist_ok=True)
    mp.setattr(yw.REG, "require", lambda *a, **k: None)
    mp.setattr(yw.UW, "load", lambda: Ds if load is None else load)
    mp.setattr(yw.WFD, "RCK", tmp_path / "rck.parquet")
    return df0


def a_run_honest(yw, mp, tmp_path):
    """Честный `run` пишет ряд, равный `assemble(walk)` побитно; временный файл — в подкаталоге; повторный запуск отказан."""
    Ds = world("p2")
    df0 = _stub_run(yw, mp, tmp_path, Ds)
    yw.run("wy1")
    got = pd.read_parquet(tmp_path / "o" / "W10-Y1.parquet")
    assert list(got.columns) == list(df0.columns) and all(got[c].to_numpy().tobytes() == df0[c].to_numpy().tobytes() for c in df0.columns)
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["W10-Y1.parquet", "_part"]
    _expect_refuse(lambda: yw.run("wy1"), "повторная запись")


def a_run_ref_check(yw, mp, tmp_path):
    """d, t_plus, rv ≠ rck (порча rv на 1 ulp одной даты; сдвиг t_plus) — отказ, файл не записан."""
    Ds = world("p2")
    _stub_run(yw, mp, tmp_path, Ds, ref_mut=lambda r: r.assign(rv=np.nextafter(r["rv"].to_numpy(), np.inf)))
    _expect_refuse(lambda: yw.run("wy1"), "rv ≠ rck на 1 ulp")
    assert not (tmp_path / "o" / "W10-Y1.parquet").exists()
    ref = pd.read_parquet(tmp_path / "rck.parquet")
    ref["t_plus"] = ref["t_plus"] + pd.Timedelta(days=1)
    ref.to_parquet(tmp_path / "rck.parquet")
    _expect_refuse(lambda: yw.run("wy1"), "t_plus ≠ rck")
    assert not (tmp_path / "o" / "W10-Y1.parquet").exists()


def a_run_finite(yw, mp, tmp_path):
    """F не конечен (F_A последней строки NaN) или ≤ 0 — отказ, файл не записан."""
    Ds = world("p2")
    for bad in (np.nan, -1.0):
        F0 = Ds["F0"].copy()
        F0[-1] = bad
        _stub_run(yw, mp, tmp_path, Ds, load=dict(Ds, F0=F0))       # rck = честный d, t_plus, rv: отказ может быть только по конечности F
        try:
            yw.run("wy1")
        except SystemExit as e:
            assert "не конечен" in str(e), "отказ не по конечности F: %s" % e
        else:
            raise AssertionError("F = %r: не отказано" % bad)
        assert not (tmp_path / "o" / "W10-Y1.parquet").exists()


def a_check_readonly(yw, mp, tmp_path):
    """`--check` до записи рядов ничего не пишет (каталог выходов подменён пустым) и возвращает 0."""
    mp.setattr(yw, "OUT", tmp_path)
    assert yw.main(["--check"]) == 0
    assert sorted(p.name for p in tmp_path.rglob("*")) == [], "--check записал файл"


def a_check_flags(yw, mp, tmp_path, what):
    """`--check` флагует подложенное нарушение (lev: dA_T = 1e-3; edf: edf + 1e-6) по КОНКРЕТНОЙ причине."""
    mp.setattr(yw, "OUT", tmp_path)
    orig = yw.walk

    def tamper(D, var, *a, **k):
        parts = orig(D, var, *a, **k)
        i = next(i for i, (_, _, r) in enumerate(parts) if r["active"] and r["lnA"] is not None)
        aa, bb, r = parts[i]
        r = dict(r, lev=dict(r["lev"], dA_T=1e-3)) if what == "lev" else dict(r, edf=r["edf"] + 1e-6) if r["edf"] == r["edf"] else r
        return parts[:i] + [(aa, bb, r)] + parts[i + 1:]
    mp.setattr(yw, "walk", tamper)
    bad = yw.check()
    key = {"lev": "|mean_T A − 1|", "edf": "edf_flag"}[what]
    assert any(key in b for b in bad), "check() не флагует подложенное нарушение (%s): %s" % (what, [b[:80] for b in bad])


def test_pit_future_honest():
    a_pit_future(V.YW)


def test_pit_pair_honest():
    a_pit_pair(V.YW)


def test_lamn_knots_state_only_honest():
    a_lamn_state_only(V.YW)


def test_hook_honest_and_guard_and_default_pool():
    a_hook_honest(V.YW)
    a_guard(V.YW)
    a_default_pool(V.YW)


def test_run_refusals_honest(monkeypatch, tmp_path):
    (tmp_path / "a").mkdir()
    a_register(V.YW, monkeypatch, tmp_path / "a")
    monkeypatch.undo()
    (tmp_path / "b").mkdir()
    a_repeat(V.YW, monkeypatch, tmp_path / "b")
    monkeypatch.undo()
    a_run_unknown(V.YW, monkeypatch)


def test_run_honest_writes_series_and_refuses_repeat(monkeypatch, tmp_path):
    a_run_honest(V.YW, monkeypatch, tmp_path)


def test_run_ref_check_honest(monkeypatch, tmp_path):
    a_run_ref_check(V.YW, monkeypatch, tmp_path)


def test_run_finite_check_honest(monkeypatch, tmp_path):
    a_run_finite(V.YW, monkeypatch, tmp_path)


def test_check_readonly_and_flags_honest(monkeypatch, tmp_path):
    a_check_readonly(V.YW, monkeypatch, tmp_path)
    monkeypatch.undo()
    for what in ("lev", "edf"):
        (tmp_path / what).mkdir()
        a_check_flags(V.YW, monkeypatch, tmp_path / what, what)
        monkeypatch.undo()
