"""W1 команда D: проверки до расчёта (только чтение; `CARD.md` разд. 2, 5, 8). Цели t⁺ D_M в потерях не используются: в PIT прохода цель синтетическая.
Блоки: nest (вес 1 ⇒ признаки = feat.parquet, проход = S-RCK и S-RCD побитно), target (цель, даты, масштаб входа), pit_feat (порча после d0, вес без своего дня, мутанты),
pit_walk (синтетическая цель: порча целей t⁺ > D не меняет месяц D; мутант «закрыто + 1»; путь — боевые `r_walk.fit_month` / `rd_walk.month`), synth (известный ответ веса),
code (запись только после `w1_reg.require`; CLI без аргументов — отказ), archive (sha складов и контрольных рядов до/после = снимок; выходов D нет).
Запуск: python3 -W ignore -m models_v2.s18.wd_chk --all | --nest | --target | --pit-feat | --pit-walk | --synth | --code; rc 0 — всё ok."""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import subprocess
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import rd_walk as RDW
from models_v2.s18 import wd_feat as WF
from models_v2.s18 import wd_walk as WW

R = WW.ROOT
GUARD = {"R/rck.parquet": "97d6fff2", "RD/rcd.parquet": "88b6b8e2", "CM/feat.parquet": "e31691e0", "C/C_sessions.parquet": "c7141053", "RR/rr_days.parquet": "1499f7b4"}
OTHER = ["data/regen/harj_x1/W5/w5g.parquet", "data/regen/harj_deep/E1/x1.parquet", "data/fwd/models/k1.parquet", "data/fwd/models/k23.parquet"]
PIT_DAYS = ("2019-01-03", "2022-06-01", "2025-01-03")


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _eq(a, b) -> bool:
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def _snap() -> dict:
    ps = [R / "data/regen/harj_struct" / k for k in GUARD] + [R / p for p in OTHER]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps}


def check_nest() -> list:
    b, f = WW.base(), pd.read_parquet(CF.FEAT_PATH)
    F = WF.features("nest", b["inp"])
    bad = [k for k in CF.BASE if not _eq(F[k], f[k])]
    D0, D1 = CM.build_data(b["x"], f), CM.build_data(b["x"], F)
    bad += ["Data." + k for k in CM.FIELDS if not np.array_equal(getattr(D0, k), getattr(D1, k))]
    for row, ref in (("nest_ck", WW.RCK), ("nest_cd", WW.RCD)):
        ctx = WW.ctx_of("nest")
        df = WW.assemble(row, ctx, _quiet(WW.walk, row, ctx))
        ok = W._same(df, pd.read_parquet(ref))
        print("nest %s: проход = %s побитно: %s" % (row, ref.name, ok))
        bad += [] if ok else [row]
    print("nest: признаки (13 колонок) и Data = S-RCK побитно: %s" % (not bad))
    return bad


def check_target() -> list:
    b, r = WW.base(), pd.read_parquet(WW.RCK, columns=["d", "t_plus", "rv"])
    bad = [] if all((b["x"][k].to_numpy() == r[k].to_numpy()).all() for k in ("d", "t_plus", "rv")) else ["окно M ≠ rck (d, t_plus, rv)"]
    pos = b["inp"]["index"].get_indexer(pd.DatetimeIndex(b["x"]["d"]))
    for kind in ("main", "abl", "ctrl"):
        ctx = WW.ctx_of(kind)
        bad += [] if np.array_equal(ctx.D.rv, r["rv"].to_numpy(float)) and np.array_equal(ctx.rv, r["rv"].to_numpy(float)) else ["%s: Data.rv ≠ rck.rv" % kind]
        F = WF.features(kind, b["inp"])
        lk, w = np.log(F["k"].to_numpy()[pos]), F["w"].to_numpy()[pos]
        print("target %s: ln k на d D_M — медиана %+.4f, 5–95 %% [%+.4f; %+.4f]; w — среднее %.4f, max %.4f, доля w = 0: %.3f; k ≡ 1 на d D_M: %d"
              % (kind, np.median(lk), *np.quantile(lk, [0.05, 0.95]), np.nanmean(w), np.nanmax(w), np.mean(w == 0.0), int(np.sum(lk == 0.0))))
        bad += [] if np.isfinite(w).all() and abs(np.median(lk)) <= 0.10 else ["%s: масштаб ln k или w не определён на D_M" % kind]
    print("target: цель = rck.rv побитно, масштаб входа в допуске: %s" % (not bad))
    return bad


def _pit_feat_once(i0: int, mut=None) -> bool:
    inp0 = WW.base()["inp"]
    rng = np.random.default_rng(i0)
    inp1 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inp0.items()}
    for k in ("rv", "rv_star", "c", "p", "u", "j"):
        inp1[k][i0 + 1:] = inp1[k][i0 + 1:] * rng.uniform(0.3, 3.0, len(inp1[k]) - i0 - 1)
    orig = (WF.weights, WF._shift)
    try:
        if mut is not None:
            mut()
        same = all(_eq(WF.features(kd, inp0).iloc[:i0 + 1].to_numpy(float), WF.features(kd, inp1).iloc[:i0 + 1].to_numpy(float)) for kd in ("main", "abl", "ctrl"))
        y1 = np.log(inp0["rv"])
        y2 = np.log(inp0["rv_star"])
        w0 = orig[0](y1, y2)
        s = i0 + int(np.argmax((w0[i0:] > 0.05) & (w0[i0:] < 0.95)))   # внутренняя точка: на клипе 0 / 1 своя сессия не видна
        y2b = y2.copy()
        y2b[s - 1] = y2b[s - 1] + 0.3
        moves = orig[0](y1, y2b)[s] != w0[s]                                 # прошлая сессия входит в вес (чувствительность проверки)
        y2b = y2.copy()
        y2b[s] = y2b[s] + 0.3
        own = moves and WF.weights(y1, y2)[s] == WF.weights(y1, y2b)[s]
    finally:
        WF.weights, WF._shift = orig
    return same and own


def _mut_own_day():
    f0 = WF.weights
    WF.weights = lambda y1, y2: np.concatenate([f0(y1, y2)[1:], [np.nan]])        # вес сессии s по окну, включающему s


def _mut_future():
    f0 = WF.weights
    WF.weights = lambda y1, y2: np.concatenate([f0(y1, y2)[30:], np.full(30, np.nan)])    # вес по окну на 30 сессий вперёд


def _mut_roll():
    WF._shift = lambda e, lag=WF.SHIFT: np.concatenate([e[-lag:], e[:-lag]])      # № 173, 181: сдвиг с переносом конца в начало (как np.roll)


def check_pit_feat() -> list:
    idx = WW.base()["inp"]["index"]
    bad = []
    for day in PIT_DAYS:
        i0 = int(idx.get_loc(pd.Timestamp(day)))
        ok = _pit_feat_once(i0)
        print("pit_feat %s: порча входов после d0 не меняет строки ≤ d0, вес сессии без её дня: %s" % (day, ok))
        bad += [] if ok else ["pit_feat " + day]
    i0 = int(idx.get_loc(pd.Timestamp(PIT_DAYS[0])))
    for name, m in (("вес со своим днём", _mut_own_day), ("вес с будущим окном", _mut_future)):
        caught = not _pit_feat_once(i0, m)
        print("pit_feat мутант «%s» пойман: %s" % (name, caught))
        bad += [] if caught else ["мутант не пойман: " + name]
    e = np.arange(10.0)
    ok = _eq(WF._shift(e, 3), np.r_[np.full(3, np.nan), e[:7]])
    orig = WF._shift
    try:
        _mut_roll()
        caught = not _eq(WF._shift(e, 3), np.r_[np.full(3, np.nan), e[:7]])
    finally:
        WF._shift = orig
    print("pit_feat сдвиг контроля без переноса (известный ответ): %s; мутант np.roll пойман: %s (на реальном пути перенос попадает в сессии без w — неразличим, поэтому проверка на известном ответе)" % (ok, caught))
    return bad + ([] if ok and caught and WF._shift is orig else ["сдвиг контроля"])


def _syn_x(seed: int = 20261115) -> pd.DataFrame:
    x = WW.base()["x"].copy()
    z = np.random.default_rng(seed).standard_normal(len(x))
    x["rv"] = x["C"].to_numpy(float) * np.exp(0.5 * z - 0.125)
    return x


def _month_res(row: str, x: pd.DataFrame, a: int) -> dict:
    ctx = WW.ctx_of(WW._spec(row)[0], x=x)
    return _quiet(WW.walk, row, ctx, positions=[a])[0][2]


def _same_res(r0: dict, r1: dict) -> bool:
    return all(_eq(np.ravel(r0[k]), np.ravel(r1[k])) for k in ("lam", "w", "G", "c", "m", "theta", "C"))


def check_pit_walk() -> list:
    x = _syn_x()
    ctx = WW.ctx_of("main", x=x)
    act = [a for a, _ in W.month_bounds(ctx) if len(RL.pool_of("CK", ctx.D, x, a)) >= W.MIN_POOL][:3]
    calls, f_m, r_m, pool0 = {"fit_month": 0, "rd_month": 0}, W.fit_month, RDW.month, RL.pool_of
    bad = []

    def cnt(name, f):
        def g(*a, **k):
            calls[name] += 1
            return f(*a, **k)
        return g
    try:
        W.fit_month, RDW.month = cnt("fit_month", f_m), cnt("rd_month", r_m)
        for row in ("W1-D1", "W1-D1d"):
            for a in act:
                D = pd.Timestamp(x["d"].iloc[a])
                x1 = x.copy()
                fut = pd.DatetimeIndex(x["t_plus"]) > D
                x1.loc[fut, "rv"] = x1.loc[fut, "rv"] * np.random.default_rng(a).uniform(0.2, 5.0, int(fut.sum()))
                ok = _same_res(_month_res(row, x, a), _month_res(row, x1, a))
                print("pit_walk %s %s: порча синтетических целей t⁺ > D не меняет месяц: %s" % (row, D.date(), ok))
                bad += [] if ok else ["pit_walk %s %s" % (row, D.date())]
        RL.pool_of = lambda arch, Dd, xx, a: np.append(pool0(arch, Dd, xx, a), np.flatnonzero(pd.DatetimeIndex(xx["t_plus"]) > pd.Timestamp(xx["d"].iloc[a]))[:1])
        a = act[0]
        x1 = x.copy()
        fut = pd.DatetimeIndex(x["t_plus"]) > pd.Timestamp(x["d"].iloc[a])
        x1.loc[fut, "rv"] = x1.loc[fut, "rv"] * 5.0
        caught = not _same_res(_month_res("W1-D1", x, a), _month_res("W1-D1", x1, a))
        print("pit_walk мутант «закрыто + 1» пойман: %s" % caught)
        bad += [] if caught else ["мутант «закрыто + 1» не пойман"]
    finally:
        W.fit_month, RDW.month, RL.pool_of = f_m, r_m, pool0
    ok = calls["fit_month"] > 0 and calls["rd_month"] > 0 and W.fit_month is f_m and RDW.month is r_m and RL.pool_of is pool0
    print("pit_walk: путь — боевые r_walk.fit_month (%d) и rd_walk.month (%d), подмены сняты: %s" % (calls["fit_month"], calls["rd_month"], ok))
    return bad + ([] if ok else ["путь прохода"])


def check_synth() -> list:
    rng, n = np.random.default_rng(7), 4000
    L = np.zeros(n)
    for t in range(1, n):
        L[t] = 0.9 * L[t - 1] + rng.normal(0, np.sqrt(0.3 * 0.19))
    s11, s22, r12 = 0.08, 0.04, 0.6
    e = rng.multivariate_normal([0, 0], [[s11, r12 * np.sqrt(s11 * s22)], [r12 * np.sqrt(s11 * s22), s22]], n)
    s12 = r12 * np.sqrt(s11 * s22)
    truth = min(max((s22 - s12) / (s11 + s22 - 2 * s12), 0.0), 1.0)
    w = WF.weights(L + e[:, 0], L + e[:, 1])
    est = float(np.median(w[1000:]))
    w0 = WF.weights(L + e[:, 0], L)
    # окно 250: с. о. оценки w0 = −cov(e1, L)/var(e1) ≈ √(0,3·0,08/250)/0,08 ≈ 0,12 — поэтому медиана, а не максимум
    ok1, ok2 = abs(est - truth) <= 0.05, float(np.nanmedian(w0[1000:])) <= 0.05
    print("synth: известный вес %.4f, оценка (медиана) %.4f: %s; вторая мера без шума ⇒ w ≈ 0 (медиана %.4f, max %.4f): %s"
          % (truth, est, ok1, float(np.nanmedian(w0[1000:])), float(np.nanmax(w0[1000:])), ok2))
    return [] if ok1 and ok2 else ["synth"]


def check_code() -> list:
    src = inspect.getsource(WW.run)
    ok1 = 0 <= src.find("REG.require") < src.find("to_parquet")
    rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wd_walk"], cwd=R, capture_output=True).returncode
    from models_v2.s18 import w1_reg as REG
    outs = sorted(p.stem for p in WW.OUT_DIR.glob("*.parquet")) if WW.OUT_DIR.exists() else []
    ok2 = set(outs) <= set(WW.ROWS)
    for r in outs if ok2 else []:
        REG.require("D", r)        # выход без строки реестра — отказ (SystemExit)
    print("code: запись после w1_reg.require: %s; CLI без аргументов — отказ (rc %d): %s; выходы D (%d) — только зарегистрированные id: %s" % (ok1, rc, rc != 0, len(outs), ok2))
    return [] if ok1 and rc != 0 and ok2 else ["code"]


CHECKS = {"--nest": check_nest, "--target": check_target, "--pit-feat": check_pit_feat, "--pit-walk": check_pit_walk, "--synth": check_synth, "--code": check_code}


def main(argv) -> int:
    sel = list(CHECKS) if "--all" in argv else [a for a in argv if a in CHECKS]
    if not sel:
        print("укажите --all или один из %s" % ", ".join(CHECKS))
        return 2
    s0, bad = _snap(), []
    pre = [k for k, v in GUARD.items() if not s0[str(R / "data/regen/harj_struct" / k)].startswith(v)]
    bad += ["sha склада ≠ снимку W1_INFRA: " + ", ".join(pre)] if pre else []
    for a in sel:
        bad += CHECKS[a]()
    same = _snap() == s0
    print("archive: склады и контрольные ряды до/после равны (%d файлов), sha = снимок W1_INFRA: %s" % (len(s0), same and not pre))
    bad += [] if same else ["файлы изменены во время проверки"]
    print("wd_chk %s: %s" % (" ".join(sel), "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
