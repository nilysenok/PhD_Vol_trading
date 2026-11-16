"""W6-Q, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W6/Q/CARD.md`, разд. 7–8; гейты `W6/Q/GATES.md`, стадии Б–В).
Только синтетика: реальные календарь, F⁰ = S-RCK, состояние склада K; RV_syn = F⁰·exp(ε) (`wk_syn`, `wp_syn`). На реальной RV t⁺ — только вложение без подгонки (пустой пул).
- `--pre` (до фиксации; seeds диагностики 1000, 1100, 1101 — уже видны, к допуску не относятся): входы и 75 активных месяцев (`wp_chk.k_inputs/k_act`); вложения; PIT; сдвиг 252; скан изоляции.
- `--smoke` — тот же код условий допуска на seeds диагностики (1000…1049, 1100…1109); проверка исполнимости, **не допуск**, ничего не пишет.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W6/Q/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; иначе **замок `ADMIT.lock` (время, sha замыкания) пишется до первого расчёта**
  и не снимается (исключение в середине оставляет замок); затем всё из `--pre` + условия допуска на seeds координатора (разд. 8 карточки); результат — `ADMIT.json`.
  sha в замке и в `ADMIT.json` — всё замыкание импортов из репозитория (каждый модуль `models_v2/**` в `sys.modules` после импорта) + склад K + rck.
Условия допуска (все обязательны; Q1 и Q2 — отдельно):
  A-B8: средняя цена к F⁰ на активных датах вне маски по 5 реализациям нуля (seeds 52000…52004) ≤ 0,50 % (исходный B8, порог не меняется);
  A-B8w: то же среднее по 50 реализациям (52000…52049) ≤ 0,50 % (ужесточение); разброс — sd, sd среднего 5, 10 групп по 5 (число > 0,50 %, min, max) — печать и файл;
  A-NZ: квадратичный мир (`wp_syn.quadw`, seeds 52100…52119, 20 реализаций): доля разрыва «тот же путь без квадратов → оракул», закрытая квадратами, по средним QLIKE ≥ 0,40
        (Q1 против W6-Q1L, Q2 против q2l; при λ_Q = ∞ доля = 0, обнуление поправки — провал);
  A-F: F > 0 и конечен во всех прогонах; плюс вложения, PIT, сдвиг, скан (как `--pre`).
  Справочно (не условие): линейный мир (52200…52209), мир масштаба K (52300…52309; для Q2 — без ожидаемого сигнала, E[ln U | x] постоянно).
Диапазон seeds 52000…52999 — только для `--admit`.
Запуск: python3 -W ignore -m models_v2.s18.wq_chk --pre | --smoke | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_chk as PC  # noqa: E402
from models_v2.s18 import wp_syn as S  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_walk as Q  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W6/Q"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
B8_MAX, NZ_MIN, TOL_PREV, TOL_BIG, TAUT = 0.50, 0.40, 1e-5, 1e-8, 0.01
PRE_NULL, PRE_QUAD, PRE_PIT = 1000, 1100, 1101
CFG = {
    "admit": dict(null=tuple(range(52000, 52050)), quad=tuple(range(52100, 52120)), lin=tuple(range(52200, 52210)), scale=tuple(range(52300, 52310))),
    "smoke": dict(null=tuple(range(1000, 1050)), quad=tuple(range(1100, 1110)), lin=tuple(range(1100, 1105)), scale=tuple(range(1100, 1105))),
}
N_B8 = 5
PAIRS = {"Q1": ("wq1", "wq1l"), "Q2": ("wq2", "q2l")}      # путь и тот же путь без квадратов (λ_Q = ∞)
FILES_FIX = ["models_v2/s18/wq_model.py", "models_v2/s18/wq_walk.py", "models_v2/s18/wq_chk.py", "models_v2/s18/wq_diag.py",
             "docs/otchety/harj_struct/W6/Q/CARD.md", "docs/otchety/harj_struct/W6/Q/REG.json", "docs/otchety/harj_struct/W6/Q/GATES.md"]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = WK.load(st=WKD.load(WKD.OUT))
    return _C["D"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot() -> dict:
    ds = [WK.OUT, W.OUT, Q.OUT, WKD.ROOT / "docs/otchety/harj_struct/W5/P"]
    fs = [REG.CKPT, REG.TRIALS] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(OUTD.glob("*")) if p.is_file() and p.name not in (ADMIT.name, LOCK.name)]
    return {str(p): _sha(p) for p in fs}


def closure() -> dict:
    """sha256 всего замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK)})
    return out


def _run(D: dict, var: str, pool=None) -> pd.DataFrame:
    return Q.assemble(D, var, Q.walk(D, var, pool))


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def k_nest() -> list:
    D, bad = _D(), []
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    for v in list(Q.VARS) + ["q2l"]:
        df = _run(D, v, pool=lambda a: np.array([], int))
        same = all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")) and df["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ S-RCK побитно" % v]
    print("nest: пустой пул (реальные входы, без подгонки) → F = S-RCK побитно у %d рядов: %s" % (len(Q.VARS) + 1, not bad))
    n = len(D["F0"])
    for name, Ds in (("нуль seed %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("квадратичный seed %d" % PRE_QUAD, KS.with_rv(D, S.quadw(D, PRE_QUAD)))):
        rows = []
        for chk, mod, var in (("p1s", W, "wp1s"), ("k1a", WK, "wk1a"), ("q2p2", W, "wp2")):
            d = float(np.max(np.abs(_lnA(Q.walk(Ds, chk), n) - _lnA(mod.walk(Ds, var), n))))
            rows.append("%s→%s %.2e" % (chk, var, d))
            bad += [] if d <= TOL_PREV else ["[%s] %s к %s: %.2e > %.0e" % (name, chk, var, d, TOL_PREV)]
        for big, lin in (("q1big", "wq1l"), ("q2big", "q2l")):
            d = float(np.max(np.abs(_lnA(Q.walk(Ds, big), n) - _lnA(Q.walk(Ds, lin), n))))
            rows.append("%s→%s %.2e" % (big, lin, d))
            bad += [] if d <= TOL_BIG else ["[%s] %s к %s: %.2e > %.0e" % (name, big, lin, d, TOL_BIG)]
        same_x = all(r1["sha"] == r2["sha"] for (_, _, r1), (_, _, r2) in zip(Q.walk(Ds, "wq1l"), WK.walk(Ds, "wk1a")))
        bad += [] if same_x else ["[%s] T, XT, XR у W6-Q1L ≠ W3-K1a" % name]
        print("nest [%s]: max |Δ ln A| — %s (допуски: к рядам W3/W5 %.0e — точность их L-BFGS, A2; λ_Q = 1e12 к пути без квадратов %.0e); T, XT, XR W6-Q1L = W3-K1a (sha по месяцам): %s"
              % (name, "; ".join(rows), TOL_PREV, TOL_BIG, same_x))
    Dq = KS.with_rv(D, S.quadw(D, PRE_QUAD))
    for v, l_ in PAIRS.values():
        diff = float(np.max(np.abs(np.log(_run(Dq, v)["F"].to_numpy() / _run(Dq, l_)["F"].to_numpy()))))
        print("nest: нетавтологичность — квадратичный мир, max |ln F(%s)/F(%s)| = %.3f (> %.2f)" % (v, l_, diff, TAUT))
        bad += [] if diff > TAUT else ["%s ≈ %s на квадратичном мире — вложение слепо" % (v, l_)]
    return bad


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, S.quadw(D, PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in Q.VARS}
    rng = np.random.default_rng(PRE_PIT)
    for i in PC._cuts(D):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = True
        for v in Q.VARS:
            if _run(C, v)["F"].to_numpy()[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                ok = False
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][j] *= 50.0
        seen = {v: _run(C2, v)["F"].to_numpy()[a: i + 1].tobytes() != base[v][a: i + 1].tobytes() for v in ("wq1", "wq2")}
        print("pit: d* = %s — все ряды VARS ≤ d* побитно: %s; порча пары t⁺ = %s (в пуле месяца) меняет W6-Q1 / W6-Q2: %s / %s"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["wq1"], seen["wq2"]))
        bad += ["проверка PIT слепа (%s) при d* = %s" % (v, pd.Timestamp(ds).date()) for v, s in seen.items() if not s]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in ("wq1", "wq2"):
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем прохода: True" % v)
    return bad


def k_shift() -> list:
    D, bad = _D(), []
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    df = _run(KS.with_rv(D, KS.null(D, PRE_NULL)), "wq1e")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v = Q.spec("wq1e")
    rest = all(v[k] == Q.VARS["wq1"][k] for k in ("fit", "quad", "lam"))
    print("shift: источник W6-Q1e = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; вход z = Z[\"shift\"] (как K1e): %s; маска = K1e (%d строк): %s; подгонка, матрица, λ = W6-Q1: %s"
          % (exact, lag.min(), lag.max(), v["z"] == WK.VARS["wk1e"]["z"], int(D["masks"]["shift"].sum()), same_mask, rest))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and v["z"] == WK.VARS["wk1e"]["z"] and rest else ["маска, вход или подгонка W6-Q1e ≠ K1e / W6-Q1"])


def k_scan() -> list:
    b = GU.team_scan("Q")
    print("scan: w1_guard.team_scan(Q): %s" % (b or "пусто"))
    return b


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def syn(cfg: dict) -> tuple:
    """-> (bad, res): условия A-B8, A-B8w, A-NZ, A-F и справочные миры."""
    D, bad, res = _D(), [], {}
    cost = {k: [] for k in PAIRS}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for k, (v, _) in PAIRS.items():
            c, fin, _ = _cost(Ds, _run(Ds, v))
            cost[k].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for k, c in cost.items():
        c = np.array(c)
        g = c.reshape(-1, N_B8).mean(1)
        r = dict(b8=float(c[:N_B8].mean()), b8_seeds=list(cfg["null"][:N_B8]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)), sd5=float(c.std(ddof=1) / np.sqrt(N_B8)),
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + k] = r
        print("A-B8 %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f, sd среднего 5 %.3f; групп по 5 с B8 > %.2f: %d из %d [min %.3f; max %.3f]"
              % (k, cfg["null"][0], cfg["null"][N_B8 - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        bad += [] if r["b8"] <= B8_MAX else ["A-B8 %s: %.3f %% > %.2f %%" % (k, r["b8"], B8_MAX)]
        bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (k, r["mean_all"], B8_MAX)]
    worlds = (("quad", S.quadw, S.oracle(D, S.G_Q)), ("lin", S.linw, S.oracle(D, S.G_L)),
              ("scale", KS.scale, D["F0"] * np.exp((KS.scale_sigma(D) ** 2 - KS.SIG_S ** 2) / 2.0)))
    for wn, gen, orc in worlds:
        qs = {v: [] for k in PAIRS for v in PAIRS[k]}
        q0, qo = [], []
        for sd in cfg[wn]:
            Ds = KS.with_rv(D, gen(D, sd))
            for v in qs:
                df = _run(Ds, v)
                _, fin, a = _cost(Ds, df)
                qs[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
                bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
            q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
            qo.append(KS.qlike(Ds["rv"][a], orc[a]))
        m0, mo = float(np.mean(q0)), float(np.mean(qo))
        for k, (v, l_) in PAIRS.items():
            mv, ml = float(np.mean(qs[v])), float(np.mean(qs[l_]))
            per = (np.array(qs[l_]) - np.array(qs[v])) / (np.array(qs[l_]) - np.array(qo))
            r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_F0=m0, q_orc=mo, q=mv, q_nolin=ml, share_oracle=(m0 - mv) / (m0 - mo), share_oracle_nolin=(m0 - ml) / (m0 - mo),
                     share_beyond=(ml - mv) / (ml - mo), beyond_min_seed=float(per.min()), vs_F0_pct=100 * (mv / m0 - 1))
            res["%s_%s" % (wn, k)] = r
            tag = "A-NZ" if wn == "quad" else "справочно"
            print("%s [%s] %s: доля оракула %.3f (без квадратов %.3f); доля разрыва «без квадратов → оракул», закрытая квадратами, по средним %.3f (min по реализациям %.3f)%s; к F⁰ %.2f %%"
                  % (tag, wn, k, r["share_oracle"], r["share_oracle_nolin"], r["share_beyond"], r["beyond_min_seed"], " (≥ %.2f)" % NZ_MIN if wn == "quad" else "", r["vs_F0_pct"]))
            if wn == "quad":
                bad += [] if r["share_beyond"] >= NZ_MIN and mv < m0 else ["A-NZ %s: доля %.3f < %.2f или не лучше F⁰" % (k, r["share_beyond"], NZ_MIN)]
    return bad, res


CHECKS = dict(inputs=PC.k_inputs, act=PC.k_act, nest=k_nest, pit=k_pit, shift=k_shift, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out, lock) -> int:
    """Единственный допуск: отказ до расчёта при замке или результате; замок — до первого расчёта, не снимается; результат — `out`."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    lock.write_text(json.dumps({"v": "wq-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot()
    bad = _pre()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha CKPT/TRIALS реестра, рядов K и P, документов W5/P, выходов и документов W6/Q кроме ADMIT.json и ADMIT.lock до и после равны): %s" % ro)
    rec = {"v": "wq-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    bad = _pre() if mode == "pre" else {}
    if mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds диагностики, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad["syn"] = syn(CFG[mode])[0]
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha CKPT/TRIALS реестра, рядов K и P, документов W5/P, выходов и документов W6/Q кроме ADMIT.json и ADMIT.lock до и после равны): %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
