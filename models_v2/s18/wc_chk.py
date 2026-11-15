"""W1-C, проверки до расчёта (`docs/otchety/harj_struct/W1/C/CARD.md`; `GATES.md` стадии В): только чтение; выходов в `data/regen/harj_struct/W1/C/` не пишет.
- `--nest`: член с весами 1 во всех месяцах = `R/rck.parquet` побитно (C, F, X1_R, λ*, w, G, c, m, θ — весь кадр `r_walk.assemble`); W1-C1 / C1a / C1b при B = 1, w ≡ 1: s_D = 0 точно, C, X1_R, F = rck с допуском 1e-13 отн. (формула среднего в логарифмах; печатается и побитность F).
- `--bag`: агрегатор `bag_c`: члены = cfg8 ⇒ cfg8 побитно; 25 одинаковых членов ⇒ тот же C (≤ 1e-15 отн.); известный ответ e^{±δ} ⇒ cfg8; положительность и конечность.
- `--weights`: веса детерминированы, Poisson(1) на 105 блоках по 21, постоянны внутри блока, не зависят от месяца, различны у членов; b = 0 — все 1; n > 105·21 — отказ.
- `--blocks`: на всех месяцах и 25 членах (без целей): E_b(T_k) ⊂ T_k, E_b(P) ⊂ P, порядок t⁺ не убывает, |E_b(S)| = Σ w, max t⁺ E_b(T_k) < min t⁺ V_k, V_k ∩ T_k = ∅, P закрыт (t⁺ ≤ D).
- `--pit`: реальный путь `wc_walk.month` (члены 1, 2) на 3 активных месяцах: порча признаков C после D и RV пар t⁺ > D (`r_walk_chk._spoiled`) не меняет λ*_b, w, G, c, m, θ_b, s_D; порча после конца месяца — и прогноз C; C > 0 и конечен. Значения λ* и G не печатаются.
- `--dates`: d, t_plus, rv окна = rck побитно; sha256 t⁺ и пар = пакету волны.
- `--archive`: охраняемые входы команды (R/, CM/, harj_x1/, модули r_*, cm_*) = снимку `w1_guard`; статический скан `w1_guard --team C`.
- `--guard`: до регистрации `wc_walk.guard` отказывает (реестр до прогона); после — отказывает при существующих выходах.
- `--all`: всё перечисленное + sha256 файлов `W1/C/` и rck до и после равны (проверка только читает).
Запуск: python3 -W ignore -m models_v2.s18.wc_chk --all | --nest | --bag | --weights | --blocks | --pit | --dates | --archive | --guard"""
from __future__ import annotations

import torch  # noqa: F401  (первым: класс № 152)

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import w1_eval_cfg as EC
from models_v2.s18 import w1_guard as G
from models_v2.s18 import wc_walk as WC

torch.set_num_threads(1)
NEST_TOL = 1e-13     # B = 1: c0·exp(ln C − ln c0) ≠ C в последних битах; член — побитно
_C: dict = {}


def ctx_rk() -> tuple:
    if not _C:
        _C.update(ctx=W.make_ctx("CK"), rk=pd.read_parquet(WC.RCK))
    return _C["ctx"], _C["rk"]


def _eq(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False


def check_nest() -> list:
    ctx, rk = ctx_rk()
    parts = WC.walk(ctx, rk, members=(0,))
    full = W.assemble("rck", ctx, [(a, b, r["res"][0]) for a, b, r in parts])
    ok_full = _eq(full, rk)
    fr, _ = WC.frames(ctx, rk, parts)
    s0 = all(r["s"] == 0.0 for _, _, r in parts)
    rel = {i: max(float(np.max(np.abs(fr[i][c].to_numpy() / rk[c].to_numpy() - 1.0))) for c in ("C", "X1_R", "F")) for i in ("W1-C1", "W1-C1a", "W1-C1b")}
    exact = {i: np.array_equal(fr[i]["F"].to_numpy(), rk["F"].to_numpy()) for i in rel}
    print("nest: член w ≡ 1 = rck.parquet побитно (весь кадр): %s; s_D = 0 во всех месяцах: %s; B = 1: max отн. |C, X1_R, F − rck| %s (допуск %.0e), F побитно %s"
          % (ok_full, s0, {i: "%.1e" % v for i, v in rel.items()}, NEST_TOL, exact))
    return ["nest: член w ≡ 1 ≠ rck"] * (not ok_full) + ["nest: s_D ≠ 0"] * (not s0) + ["nest: %s отн. %.1e > допуска" % (i, v) for i, v in rel.items() if not v <= NEST_TOL]


def check_bag() -> list:
    rng = np.random.default_rng(0)
    c0 = rng.uniform(0.5, 3.0, 40)
    C1, _ = WC.bag_c([c0.copy() for _ in range(WC.B)], c0)
    x = c0 * np.exp(rng.normal(0, 0.05, 40))
    C2, mc2 = WC.bag_c([x.copy() for _ in range(WC.B)], c0)
    d = rng.uniform(0.0, 0.3, 40)
    C3, _ = WC.bag_c([c0 * np.exp(d), c0 * np.exp(-d)], c0)
    e2, e3 = float(np.max(np.abs(C2 / x - 1))), float(np.max(np.abs(C3 / c0 - 1)))
    ok = np.array_equal(C1, c0) and e2 <= 1e-15 and float(np.max(mc2)) <= 1e-15 and e3 <= 1e-15 and bool(np.isfinite(C2).all() and (C2 > 0).all())
    print("bag: члены = cfg8 ⇒ cfg8 побитно %s; 25 одинаковых ⇒ отн. %.1e, MC %.1e; e^{±δ} ⇒ cfg8, отн. %.1e: %s" % (np.array_equal(C1, c0), e2, float(np.max(mc2)), e3, "ok" if ok else "FAIL"))
    return [] if ok else ["bag: агрегатор"]


def check_weights() -> list:
    n, ws = 2198, [WC.weights(b) for b in range(1, WC.B + 1)]
    det = all(np.array_equal(WC.weights(b), w) for b, w in zip(range(1, WC.B + 1), ws))
    blk = all((w.reshape(-1)[: (n // WC.L) * WC.L].reshape(-1, WC.L) == w[: (n // WC.L) * WC.L: WC.L, None]).all() for w in ws)
    g = np.array([w[::WC.L] for w in ws])
    distinct = len({w.tobytes() for w in ws}) == WC.B
    ones = np.array_equal(WC.weights(0), np.ones(n, np.int64))
    try:
        WC.weights(1, WC.NG * WC.L + 1)
        refuse = False
    except ValueError:
        refuse = True
    ok = det and blk and distinct and ones and refuse and g.shape == (WC.B, WC.NG) and 0.9 <= g.mean() <= 1.1 and (g >= 0).all()
    print("weights: детерм. %s, постоянны в блоке %s, блоков %d, среднее %.3f, доля нулей %.3f, различны %s, b = 0 — единицы %s, отказ n > 2205 %s: %s" % (det, blk, g.shape[1], g.mean(), (g == 0).mean(), distinct, ones, refuse, "ok" if ok else "FAIL"))
    return [] if ok else ["weights"]


def check_blocks() -> list:
    ctx, _ = ctx_rk()
    tp, xd = np.asarray(ctx.x["t_plus"], "datetime64[ns]"), pd.DatetimeIndex(ctx.x["d"])
    bad, small, n = [], 0, 0
    ws = [WC.weights(b) for b in range(1, WC.B + 1)]
    for a, _b in W.month_bounds(ctx):
        P = RL.pool_of("CK", ctx.D, ctx.x, a)
        if len(P) < W.MIN_POOL:
            continue
        bad += ["пул не закрыт %s" % xd[a].date()] * bool((tp[P] > np.datetime64(xd[a])).any())
        for w in ws:
            Pe = WC.expand(P, w)
            bad += ["E(P) %s" % xd[a].date()] * (not (set(Pe) <= set(P) and len(Pe) == int(w[P].sum()) and (np.diff(tp[Pe]) >= np.timedelta64(0)).all()))
            for T, V in W.blocks(P):
                Te, n = WC.expand(T, w), n + 1
                small += len(Te) < W.VAL
                sep = len(Te) == 0 or tp[Te].max() < tp[V].min()
                bad += ["блок %s" % xd[a].date()] * (not (set(Te) <= set(T) and not (set(T) & set(V)) and sep and len(Te) == int(w[T].sum())))
    print("blocks: проверено %d пар (член, блок) в активных месяцах; |E_b(T_k)| < 126: %d; нарушений %d" % (n, small, len(bad)))
    return bad[:20]


def check_pit(n_months: int = 3, seed: int = 0) -> list:
    from models_v2.s18 import r_walk_chk as RC
    ctx, rk = ctx_rk()
    xd, rng, bad = pd.DatetimeIndex(ctx.x["d"]), np.random.default_rng(seed), []
    act = [(a, b) for a, b in W.month_bounds(ctx) if xd[a] >= pd.Timestamp("2020-08-03") and b < len(xd)]
    keys = ("lam", "w", "G", "c", "m", "theta")
    for k in rng.choice(len(act) - 1, n_months, replace=False):
        a, b = act[int(k)]
        ca, cb = RC._spoiled("CK", ctx, xd[a], xd[b - 1], int(rng.integers(1_000_000)))
        r = [WC.month(c, a, b, rk, members=(1, 2)) for c in (ctx, ca, cb)]
        ok_a = all(RC._same(m0, m1, keys) for m0, m1 in zip(r[0]["res"], r[1]["res"])) and r[0]["s"] == r[1]["s"]
        ok_b = all(RC._same(m0, m1, keys + ("C",)) for m0, m1 in zip(r[0]["res"], r[2]["res"])) and r[0]["s"] == r[2]["s"] and np.array_equal(r[0]["C"], r[2]["C"])
        pos = bool(np.isfinite(r[0]["C"]).all() and (r[0]["C"] > 0).all())
        print("PIT месяц D = %s (члены 1, 2): порча > D — λ*_b, w, G, c, m, θ_b, s_D неизменны: %s; порча > конца месяца и RV t⁺ > D — плюс C: %s; C > 0, конечен: %s" % (xd[a].date(), ok_a, ok_b, pos))
        bad += ["PIT %s" % xd[a].date()] * (not (ok_a and ok_b and pos))
    return bad


def check_dates() -> list:
    ctx, rk = ctx_rk()
    same = all(np.array_equal(ctx.x[c].to_numpy(), rk[c].to_numpy()) for c in ("d", "t_plus")) and np.array_equal(ctx.x["rv"].to_numpy(float), rk["rv"].to_numpy(float))
    sh = EC.dates_sha(rk["d"], rk["t_plus"])
    ok = same and len(rk) == 2198 and tuple(sh) == (EC.T_SHA, EC.P_SHA)
    print("dates: окно = rck (d, t_plus, rv) побитно %s; n %d; sha t⁺ / пар = пакету %s" % (same, len(rk), tuple(sh) == (EC.T_SHA, EC.P_SHA)))
    return [] if ok else ["dates"]


def check_archive() -> list:
    old, new = json.loads(G.SNAP.read_text(encoding="utf-8")), G.snapshot()
    mine = lambda k: k.startswith(("data/regen/harj_struct/R/", "data/regen/harj_struct/CM/", "data/regen/harj_x1/")) or k.split("/")[-1].startswith(("r_", "cm_"))
    bad = G.compare({k: v for k, v in old.items() if mine(k)}, {k: v for k, v in new.items() if mine(k)})
    scan = G.team_scan("C")
    print("archive: входы команды = снимку w1_guard (%d файлов): %s; скан w1_guard --team C: %s" % (sum(map(mine, old)), "ok" if not bad else "FAIL", "ok" if not scan else scan))
    return bad[:20] + scan


def check_guard() -> list:
    try:
        WC.guard(write=True)
        refused, msg = False, ""
    except SystemExit as e:
        refused, msg = True, str(e)
    ids = set(WC.WR._read(WC.WR.TRIALS)["id"])     # тем же чтением, что `w1_reg.require`
    reg = all(i in ids for i in WC.IDS)
    ok = refused if not reg else (refused == bool([p for p in WC.OUT.rglob("*") if p.is_file()]))
    print("guard: строки W1-C* в реестре %s; отказ %s (%s): %s" % (reg, refused, msg[:70], "ok" if ok else "FAIL"))
    return [] if ok else ["guard"]


def tree() -> dict:
    fs = sorted(p for p in WC.OUT.rglob("*") if p.is_file()) if WC.OUT.exists() else []
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs + [WC.RCK]}


CHECKS = {"--weights": check_weights, "--bag": check_bag, "--dates": check_dates, "--guard": check_guard, "--archive": check_archive, "--blocks": check_blocks, "--pit": check_pit, "--nest": check_nest}


def main(argv) -> int:
    ks = list(CHECKS) if "--all" in argv else [k for k in argv if k in CHECKS]
    if not ks:
        print(__doc__)
        return 2
    h0, bad = tree(), []
    for k in ks:
        bad += CHECKS[k]()
    h1 = tree()
    print("sha256 W1/C и rck до/после равны: %s (%d файлов)" % (h0 == h1, len(h1)))
    bad += [] if h0 == h1 else ["проверка изменила файлы"]
    print("wc_chk %s: %s" % (" ".join(ks), "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
