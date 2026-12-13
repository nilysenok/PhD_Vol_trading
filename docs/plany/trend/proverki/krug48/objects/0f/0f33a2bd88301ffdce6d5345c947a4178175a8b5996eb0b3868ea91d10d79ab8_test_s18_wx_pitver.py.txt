"""W9-X, проверки PIT, отказов и источника b̂ боевого `wx_walk` (модуль `xw` — честный или мутантная копия). Seeds — 69603 (см. шапку `test_s18_wx_ver.py`)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from test_s18_wx_ver import SEED_PIT, UW, VARS, XW, KS, SS, D0, _expect_refuse, run_df, src_of, world, a_pit_months


V_MIN = 630     # `r_walk.MIN_POOL`


def pit_world() -> dict:
    return KS.with_rv(D0(), SS.redist(D0(), SEED_PIT))


def a_pit_future(xw):
    """Порча будущих RV (t⁺ > d*), F_A, S-RCK и z (d > d*) не меняет прогнозы ≤ d* ни у одного ряда; d* — первый день месяца D и D + 5."""
    Ds, rng = pit_world(), np.random.default_rng(SEED_PIT)
    _, act = a_pit_months(Ds)
    base = {v: run_df(xw, Ds, v)["F"].to_numpy() for v in VARS}
    for i in (act[40], act[70] + 5):
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > Ds["d"][i], Ds["d"] > Ds["d"][i]
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in VARS:
            assert run_df(xw, C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после d* меняет прогноз ≤ d*" % v


def a_pit_pair(xw):
    """Последняя пара пула: порча её RV и F_A меняет U1n; порча её S-RCK — нет."""
    Ds = pit_world()
    pos, act = a_pit_months(Ds)
    i = act[40] + 3
    a = max(p for p in pos if p <= i)
    P = RL.pool_of("CK", None, D0()["x"], a)
    j = int(P[np.argmax(D0()["tp"][P])])
    base = run_df(xw, Ds, "wx1n")["F"].to_numpy()[a: i + 1].tobytes()
    ch = {}
    for key in ("rv", "F0", "FR"):
        C = dict(Ds, **{key: Ds[key].copy()})
        C[key][j] *= 50.0
        ch[key] = run_df(xw, C, "wx1n")["F"].to_numpy()[a: i + 1].tobytes() != base
    assert ch["rv"] and ch["F0"], "порча RV / F_A пары пула не меняет U1n — проверка слепа"
    assert not ch["FR"], "U1n зависит от S-RCK пары пула"


def a_fixed_b(xw):
    """При закреплённых b̂ порча RV пула не меняет U1n: уровень m_T и обрезка — только по состоянию x (RV, F_A, F⁰ в m_T не входят)."""
    Ds = pit_world()
    pos, act = a_pit_months(Ds)
    srcp = UW.walk(Ds, "wu1")
    base = run_df(xw, Ds, "wx1n", src=srcp)["F"].to_numpy()
    rng = np.random.default_rng(SEED_PIT + 1)
    P = RL.pool_of("CK", None, D0()["x"], act[40] + 3)
    for key in ("rv", "F0", "FR"):
        C = dict(Ds, **{key: Ds[key].copy()})
        C[key][P] *= np.exp(rng.normal(0, 1.0, len(P)))
        if key == "F0":
            F = run_df(xw, C, "wx1n", src=srcp)["F"].to_numpy()
            assert (F / C["F0"]).tobytes() == (base / Ds["F0"]).tobytes() or np.allclose(np.log(F / C["F0"]), np.log(base / Ds["F0"]), atol=1e-12), "множитель A зависит от F_A пула при закреплённых b̂"
        else:
            assert run_df(xw, C, "wx1n", src=srcp)["F"].to_numpy().tobytes() == base.tobytes(), "при закреплённых b̂ U1n зависит от %s пула — уровень не только по x" % key


def mut_pool(Ds):
    """«Закрыто + 1»: к пулу активного месяца добавлена пара дня D (t⁺ > D); неактивные месяцы не трогаются (активность не меняется)."""
    base = lambda a: RL.pool_of("CK", None, D0()["x"], a)  # noqa: E731
    return lambda a: np.append(base(a), a) if len(base(a)) >= V_MIN else base(a)


def a_guard_w9(xw):
    """«Закрыто + 1» только в проходе W9 при честных b̂ — отказ (пул ≠ источнику или t⁺ > D)."""
    Ds = world("null")
    for v in VARS:
        _expect_refuse(lambda: xw.walk(Ds, v, pool=mut_pool(Ds), src=src_of("null", v)), "%s: пул с парой дня D при честных b̂" % v)


def a_guard_isolated(xw):
    """Источник согласован с мутантным пулом (n, nT +1): отказ остаётся за сторожем t⁺ > D, а не за сверкой размеров."""
    Ds = world("null")
    mk = Ds["masks"]["main"]
    srcm = [(a, b, dict(r, n=r["n"] + 1, nT=r["nT"] + (0 if mk[a] else 1), sha="") if r["active"] else r) for a, b, r in src_of("null", "wx1n")]
    _expect_refuse(lambda: xw.walk(Ds, "wx1n", pool=mut_pool(Ds), src=srcm), "пул t⁺ > D при согласованном источнике")


def a_default_pool(xw):
    """Пул по умолчанию = `r_loss.pool_of("CK")` (t⁺ ≤ D): честный проход с честным источником не отказывает."""
    Ds = world("null")
    for v in VARS:
        xw.walk(Ds, v, src=src_of("null", v))
        for a, b, r in xw.walk(Ds, v, src=src_of("null", v)):
            if r["active"]:
                assert r["n"] == len(RL.pool_of("CK", None, Ds["x"], a)) and Ds["tp"][RL.pool_of("CK", None, Ds["x"], a)].max() <= Ds["d"][a]


def a_register(xw, mp, tmp_path):
    """Без регистрации счёт отказан до чтения данных; выходной каталог подменён пустым."""
    mp.setattr(xw, "OUT", tmp_path)
    mp.setattr(xw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("достигнут load до отказа реестра")))
    mp.setattr(xw.REG, "require", lambda *a, **k: (_ for _ in ()).throw(SystemExit("нет в реестре (подмена)")))
    _expect_refuse(lambda: xw.run("wx1n"), "запуск без регистрации")


def a_repeat(xw, mp, tmp_path):
    """Повторная запись при существующем файле отказана до расчёта."""
    (tmp_path / "W9-U1n.parquet").write_bytes(b"x")
    mp.setattr(xw, "OUT", tmp_path)
    mp.setattr(xw.REG, "require", lambda *a, **k: None)
    mp.setattr(xw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("достигнут load при существующем файле")))
    _expect_refuse(lambda: xw.run("wx1n"), "повторная запись")
    assert (tmp_path / "W9-U1n.parquet").read_bytes() == b"x"


def a_run_unknown(xw, mp):
    """Проверочный (неизвестный) вариант не записывается."""
    mp.setattr(xw.REG, "require", lambda *a, **k: None)
    mp.setattr(xw.UW, "load", lambda: (_ for _ in ()).throw(RuntimeError("load")))
    _expect_refuse(lambda: xw.run("wx1x"), "запись неизвестного варианта")


def tampered_src(tmp_path, bump: bool):
    """Копия W8-U1 в tmp: при bump — p3 первой активной строки +1e-9 (содержимое меняется); -> (путь, sha копии)."""
    f = UW.OUT / "W8-U1.parquet"
    df = pd.read_parquet(f)
    if bump:
        df.loc[df["active"].to_numpy(bool), "p3"] = df.loc[df["active"].to_numpy(bool), "p3"] + 1e-9
    g = tmp_path / "W8-U1.parquet"
    df.to_parquet(g, index=False)
    return g, hashlib.sha256(g.read_bytes()).hexdigest()


def a_src_sha(xw, mp, tmp_path):
    """Подмена файла источника при зафиксированном sha — отказ `params_saved`."""
    g, _ = tampered_src(tmp_path, True)
    mp.setattr(xw, "SRC", dict(xw.SRC, wu1=(g, xw.SRC["wu1"][1])))
    _expect_refuse(lambda: xw.params_saved(D0(), "wx1n"), "подменённый источник b̂ при прежнем sha")


def a_src_bad(xw, mp, tmp_path):
    """Файл с подменёнными p3 и согласованным sha: `params_saved` читает, `src_bad` обязана видеть (k + clip(X b̂) ≠ сохранённому ln A); нетронутая копия — чистая."""
    g, sha = tampered_src(tmp_path, True)
    mp.setattr(xw, "SRC", dict(xw.SRC, wu1=(g, sha)))
    D = D0()
    assert xw.src_bad(D, "wx1n", xw.params_saved(D, "wx1n")), "src_bad слепа к подмене параметров при согласованном sha"


def a_check_readonly(xw, mp, tmp_path):
    """`--check` до записи рядов ничего не пишет (каталог выходов подменён пустым)."""
    mp.setattr(xw, "OUT", tmp_path)
    assert xw.main(["--check"]) == 0
    assert sorted(p.name for p in tmp_path.rglob("*")) == [], "--check записал файл: %s" % sorted(p.name for p in tmp_path.rglob("*"))


REASON = {"lev": "|mean_T A − 1|", "const": "ln A − ln A_U не постоянна"}
REASON_SAVED = {"lev": "|mean_T A − 1|", "const": "записанный ряд ≠ повторный walk побитно"}


def a_check_flags(xw, mp, what, tmp=None):
    """`--check` флагует подложенное нарушение (lev: dA_T = 1e-3; const: ln A + 1e-6) по КОНКРЕТНОЙ причине, а не просто отказом.
    tmp задан — выходной каталог подменён пустым: идёт ветка «ряды не записаны» (синтетика; обе причины, независимо от наличия реальных рядов);
    tmp не задан — реальные ряды на месте: ветка сверки с записанным рядом (lev — флаг свойства; const — «записанный ряд ≠ повторный walk»)."""
    if tmp is not None:
        mp.setattr(xw, "OUT", tmp)
    orig = xw.walk

    def tamper(D, var, pool=None, src=None):
        parts = orig(D, var, pool, src)
        i = next(i for i, (_, _, r) in enumerate(parts) if r["active"] and r["lnA"] is not None)
        a, b, r = parts[i]
        r = dict(r, lev=dict(r["lev"], dA_T=1e-3)) if what == "lev" else dict(r, lnA=r["lnA"] + 1e-6)
        return parts[:i] + [(a, b, r)] + parts[i + 1:]
    mp.setattr(xw, "walk", tamper)
    bad = xw.check()
    key = (REASON if tmp is not None else REASON_SAVED)[what]
    assert any(key in b for b in bad), "check() не флагует подложенное нарушение (%s) причиной %r: %s" % (what, key, [b[:80] for b in bad])
