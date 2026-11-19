"""W15-WP, проверки до расчёта, заморозка и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W15/WP/CARD.md`, разд. 7–9; гейты `W15/WP/GATES.md`; seeds — `W15/WP/SEEDS.md`).
Образец — `wdr_chk`. Только синтетика над W9: реальные календарь, W9-U1n (F0), S-RCK (FR), склад wdr-1; RV_syn = W9·exp(ε); реальная RV t⁺ сразу NaN (`wwp_walk.syn_frame`).
Исключение — `--nest-drr`: копия прохода при γ = 0 на рабочем пути против сохранённого W15-DRr побитно (потери не считаются; W15-WP1 на реальной RV не вызывается).
- `--pre` (seeds 85000…85003): inputs, reg, blocks, nest (W9 побитно, независимая сверка оптимума цели WP своей записью), level (mean_T A = 1, мутанты), pit, scan.
- `--smoke` — код условий допуска на seeds разработки 85010…85094 (не допуск, ничего не пишет); `--lock-test` — заморозка, замок, единственность на путях scratchpad `w15/wp/lock/`.
- `--freeze` — **координатор**: `FREEZE.json`; повтор — отказ. `--admit` — **один запуск координатора после «зафиксировано»**: нет FREEZE.json или sha любого файла ≠ FREEZE (по каждому
  файлу, № 192) — отказ до замка; ADMIT.lock / ADMIT.json есть или W15/WP нет в таблице волн — отказ до расчёта; иначе замок (`"v": "wwp-lock-1"`) до первого расчёта, не снимается;
  всё из `--pre` + условия на seeds 96000…96089; результат — `ADMIT.json` (`"v": "wwp-admit-1"`).
Условия (обязательны, процедура W15-WP1): A-B8 / A-B8w ≤ 0,50 % (нуль, 5 / 50); A-NZ — стационарный мир по D/RV: доля оракула ≥ 0,40 и q̄ < q̄_W9; A-WP — неоднородный мир:
  знаменатель D̄_rev(γ = 0) > 0 при t ≥ 3 и доля снятого вреда в обращённых блоках (D̄_rev(γ = 0) − D̄_rev(WP1))/D̄_rev(γ = 0) ≥ 0,40; A-F — F > 0 и конечен.
Запуск: python3 -W ignore -m models_v2.s18.wwp_chk --pre | --smoke | --nest-drr | --lock-test | --freeze | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wwp_model as WM  # noqa: E402
from models_v2.s18 import wwp_syn as WS  # noqa: E402
from models_v2.s18 import wwp_walk as PW  # noqa: E402

OUTD = WFD.ROOT / "docs/otchety/harj_struct/W15/WP"
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/wp")
DRR = WFD.ROOT / "data/regen/harj_struct/W15/DR/W15-DRr.parquet"
DRR_SHA = "6d2120c062b6f051ad27f7d5327d4de71e88de290766cae39b9c211c3d0b9f00"
TOL_KKT, TOL_PROP, TOL_MUT = 1e-9, 1e-12, 1e-6
PRE_NULL, PRE_EFF, PRE_HET, PRE_PIT = PW.PRE_NULL, PW.PRE_EFF, PW.PRE_HET, 85003
CFG = {
    "admit": dict(null=tuple(range(96000, 96050)), eff=tuple(range(96050, 96070)), het=tuple(range(96070, 96090))),
    "smoke": dict(null=tuple(range(85010, 85060)), eff=tuple(range(85060, 85080)), het=tuple(range(85080, 85095))),
    "lock": dict(null=(85095, 85096, 85097), eff=(85098,), het=(85099,)),
}
V1, VC = "wwp1", "ctl"      # пороги условий допуска — `wwp_syn` (B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8)
ROLES = {"W15-WP1": "main"}
FILES_FIX = ["models_v2/s18/wwp_model.py", "models_v2/s18/wwp_walk.py", "models_v2/s18/wwp_syn.py", "models_v2/s18/wwp_chk.py"] + \
            ["docs/otchety/harj_struct/W15/WP/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = PW.syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    ds = [PW.W9_PATH.parent, DRR.parent]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W15/WP существуют"] = str(PW.OUT.exists())
    return out


def closure() -> dict:
    base = WFD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WFD.ROOT): _sha(f) for f in fs}
    out.update({os.path.relpath(p, WFD.ROOT): _sha(p) for p in (WFD.RCK, PW.W9_PATH, PW.STORE, DRR)})
    out["store_sha256"] = PW.STORE_SHA
    return out


def _run(D: dict, var: str, pool=None, th_of=None) -> pd.DataFrame:
    return PW.assemble(D, var, PW.walk(D, var, pool, th_of))


def _worlds(D: dict) -> tuple:
    return (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("эффект D/RV %d" % PRE_EFF, KS.with_rv(D, PW.eff(D, PRE_EFF))),
            ("неоднородный %d" % PRE_HET, KS.with_rv(D, PW.het(D, PRE_HET))))


def _act(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return pos, [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]


def k_inputs() -> list:
    D, bad = _D(), []
    got = {"rck": (WFD.sha_file(WFD.RCK), WFD.RCK_SHA), "W9-U1n": (WFD.sha_file(PW.W9_PATH), PW.W9_SHA), "склад wdr-1 (файл)": (WFD.sha_file(PW.STORE), PW.STORE_FILE_SHA),
           "W15-DRr (только G6)": (WFD.sha_file(DRR), DRR_SHA)}
    for k, (g, w) in got.items():
        print("inputs: %s sha %s… (зафиксирован %s…): %s" % (k, g[:12], w[:12], g == w))
        bad += [] if g == w else ["sha %s ≠ зафиксированному" % k]
    st = PW.store()
    pos, act = _act(D)
    na = sum(b - a for a, b in zip(pos, pos[1:] + [len(D["d"])]) if a in act)
    print("inputs: склад v %s, R %s; sha массивов = %s…; дат %d; маска (нет u, dr или er) %d; активных месяцев %d с %s, активных дат %d"
          % (st["meta"].get("v"), st["meta"].get("R"), PW.STORE_SHA[:12], len(D["d"]), int(D["mask"].sum()), len(act), pd.Timestamp(D["d"][act[0]]).date(), na))
    return bad + ([] if len(act) == 75 and pd.Timestamp(D["d"][act[0]]) == pd.Timestamp("2020-08-03") and na == 1549 else ["активных месяцев ≠ 75, начало ≠ 2020-08-03 или дат ≠ 1549"])


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    rows = r.get("rows", [])
    got = {x.get("id"): x.get("role", "main") for x in rows}
    card = r.get("card_sha256") == _sha(OUTD / "CARD.md")
    try:
        RW2.rows_roles(r, _sha(p), "WP")
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "WP" and got == ROLES and card and not parse
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), len(rows), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, ROLES, parse)]


def k_blocks() -> list:
    """Блоки на реальном календаре (без RV): покрытие T, размеры, последний блок — 126 последних пар по t⁺, все t⁺ ≤ D; где пара t⁺ 24.02.2022 (раскрытие, план разд. 9.2 п. 4)."""
    D, bad, Ks, n2402 = _D(), [], [], 0
    pos, act = _act(D)
    for a in act:
        P = np.asarray(RL.pool_of("CK", None, D["x"], a), int)
        T = P[~D["mask"][P]]
        lab, tp = WM.blocks(len(T)), D["tp"][T]
        nb = np.bincount(lab)
        last = T[np.argsort(tp, kind="stable")][-WM.BLOCK:]
        ok = nb.sum() == len(T) and (nb[1:] == WM.BLOCK).all() and WM.BLOCK <= nb[0] < 2 * WM.BLOCK and set(T[lab == lab[-1]]) == set(last) and tp.max() <= D["d"][a]
        bad += [] if ok else ["блоки месяца %s" % pd.Timestamp(D["d"][a]).date()]
        Ks.append(len(nb))
        n2402 += int(np.any(tp == PW.T2402))
    print("blocks: %d активных месяцев; K ∈ [%d; %d]; размер старшего блока 126…251, остальные 126, последний = 126 последних пар по t⁺, t⁺ ≤ D: %s; пара t⁺ 24.02.2022 в T — %d месяцев"
          % (len(act), min(Ks), max(Ks), not bad, n2402))
    return bad


def _jobj(th, X, U, lab, gamma) -> tuple:
    """Независимая запись: блоки списком срезов, d = U e^{−h} + h − U, J и градиенты блоков."""
    G, g = [], []
    for k in range(int(lab.max()) + 1):
        i = np.flatnonzero(lab == k)
        h = X[i] @ th
        q = U[i] * np.exp(-h)
        G.append(float(np.mean(q + h - U[i])))
        g.append(np.array([float(np.mean(X[i, j] * (1.0 - q))) for j in range(X.shape[1])]))
    h = X @ th
    q = U * np.exp(-h)
    F0, g0 = float(np.mean(q + h - U)), np.array([float(np.mean(X[:, j] * (1.0 - q))) for j in range(X.shape[1])])
    return (1.0 - gamma) * F0 + gamma * max(G) + WM.LAM_L * th[1] ** 2, np.array(G), np.array(g), g0


def _indep(D: dict, var: str) -> tuple:
    """Независимая сверка оптимума выпуклой цели WP: двойственные веса почти активных блоков по NNLS (Σ y = γ строкой), невязка стационарности; J(θ̂) ≤ J(θ̂ + δ) по 8 направлениям |δ| = 1e-6;
    затем ln A своей записью против прохода. -> (max невязки, min прироста J, max |Δ ln A|, пути)."""
    gamma, U = PW.spec(var)["gamma"], D["rv"] / D["F0"]
    st_w, inc_w, la_w, paths = 0.0, np.inf, 0.0, {}
    dirs = [np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for a, b, r in PW.walk(D, var):
        if not r["active"]:
            continue
        paths[r["wp"]["path"]] = paths.get(r["wp"]["path"], 0) + 1
        P = np.asarray(RL.pool_of("CK", None, D["x"], a), int)
        T, okR, XT, XR = PW.month(D, var, a, b, P)
        th, n = np.asarray(r["p"], float), len(T)
        lab = np.maximum(n // 126 - 1 - (n - 1 - np.arange(n)) // 126, 0)      # своя разметка: от конца по 126, остаток — к старшему (не `wwp_model.blocks`)
        J0, G, g, g0 = _jobj(th, XT, U[T], lab, gamma)
        A = np.flatnonzero(G >= G.max() - 1e-8)
        tgt = -((1.0 - gamma) * g0 + 2.0 * np.r_[0.0, WM.LAM_L * th[1]])
        y, _ = nnls(np.vstack([g[A].T, np.ones(len(A))]), np.r_[tgt, gamma])
        st_w = max(st_w, float(np.max(np.abs(g[A].T @ y - tgt))), abs(float(y.sum()) - gamma))
        inc_w = min(inc_w, min(_jobj(th + 1e-6 * v, XT, U[T], lab, gamma)[0] for v in dirs) - J0)
        h = th[1] * XT[:, 1]
        la = np.clip(th[1] * XR[:, 1], h.min(), h.max()) - np.log(np.mean(np.exp(h)))
        la_w = max(la_w, float(np.max(np.abs(la - r["lnA"][okR]))) if okR.any() else 0.0)
    return st_w, inc_w, la_w, paths


def k_nest() -> list:
    D, bad = _D(), []
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in PW.VARS:
        bad += [] if _run(D, v, pool=empty)["F"].to_numpy().tobytes() == D["F0"].tobytes() else ["%s: пустой пул — F ≠ W9 побитно" % v]
    print("nest: пустой пул → F = W9 побитно у WP1 и γ = 0: %s" % (not bad))
    Ds = _worlds(D)[1][1]
    for c in (0.0, 0.37, -1.2):
        ok = _run(Ds, V1, th_of=lambda X, e, a, c=c: np.array([c, 0.0]))["F"].to_numpy().tobytes() == Ds["F0"].tobytes()
        bad += [] if ok else ["θ̂₁ = 0, θ̂₀ = %.2f — F ≠ W9 побитно" % c]
    print("nest: θ̂₁ = 0 (θ̂₀ = 0; 0,37; −1,2) → F = W9 побитно: %s" % (not bad))
    for name, Dw in _worlds(D):
        st, inc, la, paths = _indep(Dw, V1)
        df = _run(Dw, V1)
        org = df.groupby("refit")["path"].first() == PW.PATHS["origin"]
        o_ok = bool(np.all(df["F"].to_numpy()[df["refit"].isin(org[org].index).to_numpy()] == Dw["F0"][df["refit"].isin(org[org].index).to_numpy()]))
        print("nest [%s]: W15-WP1 — независимая сверка: невязка стационарности (NNLS, допуск %.0e) %.1e; min J(θ̂ + δ) − J(θ̂) = %.1e (≥ −1e-13); max |Δ ln A| %.1e; пути %s; месяцы θ̂ = 0 → F = W9 побитно: %s"
              % (name, TOL_KKT, st, inc, la, paths, o_ok))
        bad += [] if st <= TOL_KKT and inc >= -1e-13 and la <= 1e-12 and o_ok else ["[%s] оптимум WP1 не подтверждён (%.1e, %.1e, %.1e, %s)" % (name, st, inc, la, o_ok)]
    d1 = float(np.max(np.abs(_run(Ds, V1)["lnA"].to_numpy())))
    d2 = float(np.max(np.abs(_run(Ds, V1)["lnA"].to_numpy() - _run(Ds, VC)["lnA"].to_numpy())))
    print("nest: нетавтологичность (стационарный мир): max |ln A(WP1)| = %.4f; max |ln A(WP1) − ln A(γ = 0)| = %.4f (оба > %.0e)" % (d1, d2, TOL_MUT))
    return bad + ([] if d1 > TOL_MUT and d2 > TOL_MUT else ["WP1 ≈ W9 или ≈ γ = 0 в стационарном мире — цель слепа"])


def k_level() -> list:
    D, bad = _D(), []
    for name, Ds in _worlds(D):
        for v in PW.VARS:
            parts = PW.walk(Ds, v)
            bad += ["[%s] %s %s" % (name, v, x) for x in SW._prop_bad(Ds, parts)]
            print("level [%s] %s" % (name, SW._summary(PW.VARS[v]["id"], SW.levels(Ds, parts))))
    Dr = _worlds(D)[1][1]
    U, worst, mut_a, mut_k = Dr["rv"] / Dr["F0"], 0.0, [], []
    for a, b, r in PW.walk(Dr, V1):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T, _, XT, _ = PW.month(Dr, V1, a, b, P)
        hT = XT @ r["p"]
        la = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut_a.append(abs(float(np.mean(np.exp(la))) - 1.0))
        mut_k.append(abs(float(np.mean(np.exp(float(np.log(np.mean(U[T] * np.exp(-hT)))) + hT))) - 1.0))
        worst = max(worst, abs(r["lev"]["dA_T"]))      # применённый множитель WP1 на T из прохода (D1, № 205), не пересчёт
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» — %.2e (оба > %.0e); применённый множитель WP1 на T (проход) — %.1e"
          % (max(mut_a), max(mut_k), TOL_MUT, worst))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, PW.eff(D, PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in PW.VARS}
    rng = np.random.default_rng(PRE_PIT)
    pos, act = _act(D)
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        C["FR"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = all(_run(C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in PW.VARS)
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        seen = {}
        for j in (int(P[np.argmax(D["tp"][P])]), int(P[0])):        # последняя пара пула (последний блок) и самая ранняя (старший блок)
            for what, key in (("RV", "rv"), ("W9", "F0"), ("S-RCK", "FR")):
                C2 = dict(Ds, **{key: Ds[key].copy()})
                C2[key][j] *= 50.0
                seen["%s@%d" % (what, j)] = _run(C2, V1)["F"].to_numpy()[a: i + 1].tobytes() != base[V1][a: i + 1].tobytes()
        print("pit: d* = %s — WP1 и γ = 0 ≤ d* побитно при порче будущих RV, W9, S-RCK, x: %s; порча пары пула (последняя / самая ранняя) меняет WP1: %s"
              % (pd.Timestamp(ds).date(), ok, {k: v for k, v in seen.items()}))
        need = [k for k in seen if not k.startswith("S-RCK")]
        bad += [] if any(seen[k] for k in need) else ["PIT слепа: порча пар пула не меняет WP1 (d* = %s)" % pd.Timestamp(ds).date()]
        bad += [] if not any(seen[k] for k in seen if k.startswith("S-RCK")) else ["WP1 зависит от S-RCK (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»
    for v in PW.VARS:
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % PW.VARS[v]["id"])
    print("pit: γ = %.2f и λ = %.2f постоянны (выбора и сетки нет); блоки — только пары T (t⁺ ≤ D), m_T и границы обрезки — по h пула T" % (WM.GAMMA, WM.LAM_L))
    return bad


def connected() -> bool:
    return any("WP" in tuple(t) for w, t in GU.WAVE_TEAMS.items() if w == "W15")


def k_scan() -> list:
    if not connected():
        return ["W15/WP нет в таблице волн — скан отложен"]
    b = GU.team_scan("WP")
    print("scan: w1_guard.team_scan(WP): %s" % (b or "пусто"))
    return b


def nest_drr() -> list:
    """G6: γ = 0 на рабочем пути (реальная RV в подгонке DRr) против сохранённого W15-DRr — все колонки файла DR побитно. Потери не считаются; WP1 не вызывается."""
    if WFD.sha_file(DRR) != DRR_SHA:
        return ["sha W15-DRr ≠ зафиксированному"]
    old, new = pd.read_parquet(DRR), _run(PW.load(), VC)
    diff = [c for c in old.columns if c not in new.columns or old[c].to_numpy().tobytes() != new[c].to_numpy().tobytes()]
    print("nest-drr: колонок W15-DRr %d (%s); побитно равны %d; расхождения: %s; строк %d" % (len(old.columns), ", ".join(old.columns), len(old.columns) - len(diff), diff or "нет", len(old)))
    return ["γ = 0 ≠ W15-DRr: %s" % diff] if diff else []


CHECKS = dict(inputs=k_inputs, reg=k_reg, blocks=k_blocks, nest=k_nest, level=k_level, pit=k_pit, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WFD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def freeze(path: Path, out: Path, lock: Path) -> dict:
    if path.exists() or out.exists() or lock.exists():
        raise SystemExit("%s, %s или %s уже есть — заморозка одна, повтор отказан" % (path.name, out.name, lock.name))
    rec = {"v": "wwp-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "gamma": WM.GAMMA, "sha256": _shas()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s: файлов %d, модулей и входов замыкания %d" % (path.name, len(rec["sha256"]["files"]), len(rec["sha256"]["closure"])))
    return rec


def frozen_bad(path: Path) -> list:
    """Сверка по каждому файлу каждой группы отдельно (не через объединение словарей, № 192)."""
    if not path.exists():
        return ["нет %s (заморозка до допуска)" % path.name]
    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()
    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "closure") for k in sorted(set(fr[g]) | set(now[g])) if fr[g].get(k) != now[g].get(k)]


def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:
    """Единственный допуск. До замка: FREEZE есть и sha каждого файла и входа = FREEZE; нет замка и результата; W15/WP в таблице волн. Замок — до первого расчёта, не снимается."""
    fb = frozen_bad(frz)
    if fb:
        raise SystemExit("заморозка не сверяется — допуск отказан до замка: %s" % "; ".join(fb[:5]))
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if not connected():
        raise SystemExit("W15/WP нет в таблице волн — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wwp-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "gamma": WM.GAMMA,
                                "sha256": _shas()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name, frz.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = WS.syn(_D(), cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "wwp-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro, "gamma": WM.GAMMA,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("только чтение: %s; записан %s; admit: %s" % (ro, out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def _refused(call, bad: list, what: str) -> None:
    try:
        call()
        bad.append("%s не отказан" % what)
    except SystemExit as e:
        print("lock-test: %s — отказ до расчёта: %s" % (what, str(e)[:90]))


def lock_test() -> list:
    """Заморозка, замок и единственность на временных путях scratchpad (seeds `CFG["lock"]`); `--pre` заменён пустым набором (его проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, frz, bad = d / "ADMIT.json", d / "ADMIT.lock", d / "FREEZE.json", []
    for p in (out, lock, frz):
        if p.exists():
            p.unlink()
    _refused(lambda: admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт без заморозки") or {}), bad, "допуск без FREEZE")
    bad += [] if not lock.exists() else ["замок записан без FREEZE"]
    freeze(frz, out, lock)
    rec = json.loads(frz.read_text(encoding="utf-8"))
    for g in ("files", "closure"):        # подмена sha в каждой группе (№ 192: сверка не через объединение словарей)
        r2 = json.loads(json.dumps(rec))
        r2["sha256"][g][next(iter(r2["sha256"][g]))] = "0" * 64
        frz2 = d / "FREEZE_bad.json"
        frz2.write_text(json.dumps(r2, ensure_ascii=False), encoding="utf-8")
        _refused(lambda: admit(CFG["lock"], out, lock, frz2, pre=lambda: bad.append("расчёт при чужом sha") or {}), bad, "sha (%s) ≠ FREEZE" % g)
        frz2.unlink()
    bad += [] if not lock.exists() else ["замок записан при отказе заморозки"]
    order = []
    rc = admit(CFG["lock"], out, lock, frz, pre=lambda: order.append(lock.exists()) or {})
    r1, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wwp-lock-1" and lk["seeds"]["null"] == [85095, 85097] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if r1["v"] == "wwp-admit-1" and "null_wwp1" in r1["result"] and "het" in r1["result"] and "eff_wwp1" in r1["result"] else ["содержимое результата"]
    _refused(lambda: admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт при существующем результате") or {}), bad, "повтор при замке и результате")
    out.unlink()
    _refused(lambda: admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт при существующем замке") or {}), bad, "повтор при одном замке")
    _refused(lambda: freeze(frz, out, lock), bad, "повторная заморозка")
    lock.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, frz, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    _refused(lambda: admit(CFG["lock"], out2, lock2, frz, pre=lambda: bad.append("расчёт после исключения") or {}), bad, "повтор после исключения")
    for p in (lock2, frz):
        p.unlink()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые FREEZE.json / ADMIT.* существуют: %s" % (rc, order == [True], FREEZE.exists() or ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой FREEZE.json или ADMIT.* существует"] if FREEZE.exists() or ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "nest-drr", "lock-test", "freeze", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK, FREEZE)
    if mode == "freeze":
        freeze(FREEZE, ADMIT, LOCK)
        return 0
    before = snapshot()
    if mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": WS.syn(_D(), CFG[mode])[0]}
    elif mode == "nest-drr":
        bad = {"nest-drr": nest_drr()}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра и ключей, rck, рядов W9/X и W15/DR, документов W15/WP кроме FREEZE/ADMIT.*; выходов W15/WP нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
