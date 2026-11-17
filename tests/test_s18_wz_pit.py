"""W11-Z, проверки тестировщика: PIT на боевом пути `wz_walk.walk`, «закрыто + 1», `run` (реестр до расчёта, отказ при файле, d / t_plus / rv = rck, конечность F), `--check` только читает.
Seeds: 72902 PIT, 72901 мир перераспределения. `run` — на синтетике, rck подменён файлом в tmp_path, OUT подменён; боевых выходов нет."""
from __future__ import annotations

import numpy as np
import pandas as pd

import test_s18_wz_ver as V
from test_s18_wz_ver import D0, _expect_refuse, months, run_df, world

VARS = ("wz1", "wz1e")


def _cuts(D):
    mo = [(a, b) for a, b in months(D["d"]) if (D["tp"] <= D["d"][a]).sum() >= 630]
    return mo, (mo[10][0], mo[40][0] + 3, mo[70][1] - 1)       # первый день месяца (= D), внутри месяца, последний день месяца


def a_pit_future(zw):
    """Порча будущего (RV с t⁺ > d*, F_A, S-RCK, z обоих ключей с d > d*) не меняет F ≤ d* побитно у двух рядов."""
    D, rng = D0(), np.random.default_rng(V.SEED_PIT)
    Ds = world("red")
    base = {v: run_df(zw, Ds, v)["F"].to_numpy() for v in VARS}
    for i in _cuts(D)[1]:
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in VARS:
            assert run_df(zw, C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после %s меняет прогноз ≤ d*" % (v, ds)


def a_pit_pair(zw):
    """Последняя пара пула месяца (t⁺ ≤ D): порча RV или F_A меняет ряд (проверка не слепа), порча S-RCK — нет (опора F_A)."""
    D, Ds = D0(), world("red")
    mo, cuts = _cuts(D)
    i = cuts[1]
    a = max(x for x, _ in mo if x <= i)
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    j = int(P[np.argmax(Ds["tp"][P])])
    base = run_df(zw, Ds, "wz1")["F"].to_numpy()[a: i + 1].tobytes()
    seen = {}
    for what, key in (("RV", "rv"), ("F_A", "F0"), ("S-RCK", "FR")):
        C = dict(Ds, **{key: Ds[key].copy()})
        C[key][j] *= 50.0
        seen[what] = run_df(zw, C, "wz1")["F"].to_numpy()[a: i + 1].tobytes() != base
    assert seen["RV"] and seen["F_A"] and not seen["S-RCK"], "порча пары пула: RV, F_A, S-RCK → %s (ожидается True, True, False)" % seen


def a_guard(zw):
    """Явный пул с парой t⁺ > D (закрыто + 1) — отказ сторожем у двух рядов."""
    Ds = world("null")
    plus1 = lambda a: np.append(np.flatnonzero(Ds["tp"] <= Ds["d"][a]), a)  # noqa: E731
    for v in VARS:
        _expect_refuse(lambda: zw.walk(Ds, v, pool=plus1), "%s: пул «закрыто + 1»" % v)


def a_default_pool(zw):
    """Пул по умолчанию = пары t⁺ ≤ D (свой счёт): ряд побитно равен ряду с явным своим пулом."""
    Ds = world("null")
    own = lambda a: np.flatnonzero(Ds["tp"] <= Ds["d"][a])  # noqa: E731
    for v in VARS:
        assert run_df(zw, Ds, v)["F"].to_numpy().tobytes() == run_df(zw, Ds, v, pool=own)["F"].to_numpy().tobytes(), "%s: пул по умолчанию ≠ t⁺ ≤ D" % v


def a_register(zw, mp, d):
    """Без регистрации отказ до чтения данных (`load` не достигнут); проверяется порядок `REG.require("Z", id)` → `load`."""
    mp.setattr(zw, "OUT", d)
    calls = []

    def boom(*a, **k):
        raise RuntimeError("достигнут load до отказа реестра")
    mp.setattr(zw.UW, "load", boom)
    mp.setattr(zw.REG, "require", lambda team, rid: calls.append((team, rid)) or (_ for _ in ()).throw(SystemExit("нет в реестре")))
    _expect_refuse(lambda: zw.run("wz1"), "запуск без регистрации")
    assert calls == [("Z", "W11-S1cA")], "require вызван не как (Z, id): %s" % calls
    _expect_refuse(lambda: zw.run("wz9"), "неизвестный вариант")


def a_repeat(zw, mp, d):
    (d / "W11-S1cA.parquet").write_bytes(b"x")
    mp.setattr(zw, "OUT", d)
    mp.setattr(zw.REG, "require", lambda *a, **k: None)
    mp.setattr(zw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("достигнут load при существующем файле")))
    _expect_refuse(lambda: zw.run("wz1"), "повторная запись")
    assert (d / "W11-S1cA.parquet").read_bytes() == b"x"


def with_x_rv(Ds):
    """Реальный путь `run` читает rv из `D["x"]` (колонка в ряд, `wk_walk.assemble`): в синтетике x["rv"] = NaN — подставляем синтетическую RV."""
    return dict(Ds, x=Ds["x"].assign(rv=Ds["rv"]))


def _stub_run(zw, mp, d, Ds, ref_mut=None, load=None):
    Ds = with_x_rv(Ds)
    load = None if load is None else with_x_rv(load)
    df0 = run_df(zw, Ds, "wz1")
    ref = df0[["d", "t_plus", "rv"]].copy()
    ref = ref_mut(ref) if ref_mut else ref
    ref.to_parquet(d / "rck.parquet")
    (d / "o").mkdir(exist_ok=True)
    mp.setattr(zw, "OUT", d / "o")
    mp.setattr(zw.REG, "require", lambda *a, **k: None)
    mp.setattr(zw.UW, "load", lambda: Ds if load is None else load)
    mp.setattr(zw.WFD, "RCK", d / "rck.parquet")
    return df0


def a_run_honest(zw, mp, d):
    Ds = world("red")
    df0 = _stub_run(zw, mp, d, Ds)
    zw.run("wz1")
    got = pd.read_parquet(d / "o" / "W11-S1cA.parquet")
    assert list(got.columns) == list(df0.columns) and all(got[c].to_numpy().tobytes() == df0[c].to_numpy().tobytes() for c in df0.columns)
    assert sorted(p.name for p in (d / "o").iterdir()) == ["W11-S1cA.parquet", "_part"]
    _expect_refuse(lambda: zw.run("wz1"), "повторная запись")


def a_run_ref_check(zw, mp, d):
    """d, t_plus, rv ≠ rck (rv на 1 ulp; t_plus + 1 день; d + 1 день) — отказ, файл не записан."""
    Ds = world("red")
    _stub_run(zw, mp, d, Ds, ref_mut=lambda r: r.assign(rv=np.nextafter(r["rv"].to_numpy(), np.inf)))
    _expect_refuse(lambda: zw.run("wz1"), "rv ≠ rck на 1 ulp")
    for col in ("t_plus", "d"):
        r = pd.read_parquet(d / "rck.parquet")
        r[col] = r[col] + pd.Timedelta(days=1)
        r.to_parquet(d / "rck.parquet")
        _expect_refuse(lambda: zw.run("wz1"), "%s ≠ rck" % col)
    assert not (d / "o" / "W11-S1cA.parquet").exists()


def a_run_finite(zw, mp, d):
    Ds = world("red")
    for bad in (np.nan, -1.0):
        F0 = Ds["F0"].copy()
        F0[-1] = bad
        _stub_run(zw, mp, d, Ds, load=dict(Ds, F0=F0))
        try:
            zw.run("wz1")
        except SystemExit as e:
            assert "не конечен" in str(e), "отказ не по конечности F: %s" % e
        else:
            raise AssertionError("F_A = %r: не отказано" % bad)
        assert not (d / "o" / "W11-S1cA.parquet").exists()


def a_run_prop(zw, mp, d):
    """Нарушение свойства уровня (mean_T A − 1 = 1e-3 в одном месяце) — `run` отказан до записи."""
    Ds = world("red")
    _stub_run(zw, mp, d, Ds)
    orig = zw.walk

    def tamper(D, var, *a, **k):
        parts = orig(D, var, *a, **k)
        i = next(i for i, (_, _, r) in enumerate(parts) if r["active"])
        aa, bb, r = parts[i]
        return parts[:i] + [(aa, bb, dict(r, lev=dict(r["lev"], dA_T=1e-3)))] + parts[i + 1:]
    mp.setattr(zw, "walk", tamper)
    try:
        zw.run("wz1")
    except SystemExit as e:
        assert "свойство уровня" in str(e), "отказ не по свойству уровня: %s" % e
    else:
        raise AssertionError("нарушение свойства уровня: не отказано")
    assert not (d / "o" / "W11-S1cA.parquet").exists()


def a_check_readonly(zw, mp, d):
    mp.setattr(zw, "OUT", d)
    assert zw.main(["--check"]) == 0 and sorted(p.name for p in d.rglob("*")) == [], "--check записал файл или rc ≠ 0"


def a_check_flags(zw, mp, d, what):
    """`--check` до записи рядов флагует подложенное нарушение: lev — mean_T A = 1e-3; wrap — обёртка ≠ ws_walk побитно."""
    mp.setattr(zw, "OUT", d)
    orig = zw.walk

    def tamper(D, var, *a, **k):
        parts = orig(D, var, *a, **k)
        i = next(i for i, (_, _, r) in enumerate(parts) if r["active"])
        aa, bb, r = parts[i]
        r = dict(r, lev=dict(r["lev"], dA_T=1e-3)) if what == "lev" else dict(r, lnA=r["lnA"] + 1e-9)
        return parts[:i] + [(aa, bb, r)] + parts[i + 1:]
    mp.setattr(zw, "walk", tamper)
    key = {"lev": "mean_T A", "wrap": "обёртка ≠"}[what]
    assert any(key in b for b in zw.check()), "check() не флагует подложенное нарушение (%s)" % what


def test_pit_future_honest():
    a_pit_future(V.ZW)


def test_pit_pair_honest():
    a_pit_pair(V.ZW)


def test_guard_and_default_pool_honest():
    a_guard(V.ZW)
    a_default_pool(V.ZW)


def test_run_refusals_honest(monkeypatch, tmp_path):
    for f, n in ((a_register, "a"), (a_repeat, "b")):
        (tmp_path / n).mkdir()
        f(V.ZW, monkeypatch, tmp_path / n)
        monkeypatch.undo()


def test_run_honest_writes_series_and_refuses_repeat(monkeypatch, tmp_path):
    a_run_honest(V.ZW, monkeypatch, tmp_path)


def test_run_ref_check_honest(monkeypatch, tmp_path):
    a_run_ref_check(V.ZW, monkeypatch, tmp_path)


def test_run_finite_check_honest(monkeypatch, tmp_path):
    a_run_finite(V.ZW, monkeypatch, tmp_path)


def test_run_prop_honest(monkeypatch, tmp_path):
    a_run_prop(V.ZW, monkeypatch, tmp_path)


def test_check_readonly_and_flags_honest(monkeypatch, tmp_path):
    a_check_readonly(V.ZW, monkeypatch, tmp_path)
    for what in ("lev", "wrap"):
        monkeypatch.undo()
        (tmp_path / what).mkdir()
        a_check_flags(V.ZW, monkeypatch, tmp_path / what, what)
