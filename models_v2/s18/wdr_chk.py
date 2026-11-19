"""W15-DR, проверки до расчёта, заморозка и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W15/DR/CARD.md`, разд. 8–10; гейты `W15/DR/GATES.md`; seeds — `W15/DR/SEEDS.md`).
Образец — `wx_chk`. Только синтетика над W9: реальные календарь, W9-U1n (F0), S-RCK (FR), признаки `wdr_data`; RV_syn = W9·exp(ε); реальная RV t⁺ сразу NaN (`wdr_walk.syn_frame`).
- `--pre` (seeds 84100…84103): inputs, store (тождества перестановки, PIT склада, u = dr − er), reg, nest (W9 побитно, независимая формула), level (mean_T A = 1, мутанты), pit, scan.
- `--smoke` — код условий допуска на seeds разработки 84110…84184 (не допуск, ничего не пишет); `--diag` — пересечение с W1-A, AG, G3 (`c_park`), z склада K (только входы).
- `--lock-test` — заморозка, замок, единственность на путях scratchpad `w15/dr/lock/`; `--freeze` — **координатор**: `FREEZE.json` (sha файлов, замыкания, склада); повтор — отказ.
- `--admit` — **один запуск координатора после «зафиксировано»**: нет FREEZE.json или sha любого файла ≠ FREEZE — отказ до замка; ADMIT.lock / ADMIT.json есть или W15/DR нет в таблице волн —
  отказ до расчёта; иначе замок (`"v": "wdr-lock-1"`) до первого расчёта, не снимается; всё из `--pre` + условия на seeds 95100…95179; результат — `ADMIT.json` (`"v": "wdr-admit-1"`).
Условия допуска (обязательны; проверяется процедура W15-DR1; W15-DRr, W15-DRe — та же процедура с другим x, проверяется вложением):
  A-B8: средняя цена W15-DR1 к W9 на активных датах вне маски по 5 реализациям нуля ≤ 0,50 %; A-B8w: то же по 50 ≤ 0,50 %;
  A-NZ: мир эффекта по u (20 реализаций): доля оракула (q̄_W9 − q̄)/(q̄_W9 − q̄_orc) ≥ 0,40 и q̄ < q̄_W9; A-SH: среднее R²_shape ≥ 0,50 и min sd(ln A)/sd(g) ≥ 0,25; A-F: F > 0 и конечен.
  Справочно (не условия): разброс B8 (sd, группы по 5), W15-DRr и W15-DRe на тех же мирах, мир эффекта по E/RV (различимость контроля).
Запуск: python3 -W ignore -m models_v2.s18.wdr_chk --pre | --smoke | --diag | --lock-test | --freeze | --admit"""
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

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUTD = WFD.ROOT / "docs/otchety/harj_struct/W15/DR"
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/dr")
B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25
TOL_GRAD, TOL_PROP, TOL_MUT, TOL_IND = 1e-10, 1e-12, 1e-6, 1e-12
PRE_NULL, PRE_EFF, PRE_PIT, PRE_EFFE = DW.PRE_NULL, DW.PRE_EFF, 84102, 84103
CFG = {
    "admit": dict(null=tuple(range(95100, 95150)), eff=tuple(range(95150, 95170)), effe=tuple(range(95170, 95180))),
    "smoke": dict(null=tuple(range(84110, 84160)), eff=tuple(range(84160, 84180)), effe=tuple(range(84180, 84185))),
    "lock": dict(null=(84185, 84186, 84187), eff=(84188,), effe=(84189,)),
}
N_B8 = 5
ROLES = {"W15-DR1": "main", "W15-DRr": "abl", "W15-DRe": "ctrl"}
FILES_FIX = ["models_v2/s18/wdr_data.py", "models_v2/s18/wdr_walk.py", "models_v2/s18/wdr_chk.py"] + \
            ["docs/otchety/harj_struct/W15/DR/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = DW.syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    ds = [DW.W9_PATH.parent, DW.OUT]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W15/DR существуют"] = str(DW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + rck + W9-U1n + бары SBER (архив, новый период) + IMOEX; sha массивов склада."""
    base = WFD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WFD.ROOT): _sha(f) for f in fs}
    src = WDD.Src().p
    out.update({os.path.relpath(p, WFD.ROOT): _sha(p) for p in (WFD.RCK, DW.W9_PATH, src.bars_dir / "SBER.parquet", src.new_sber, src.imoex_archive)})
    out["store_sha256"] = DW.STORE_SHA
    return out


def _run(D: dict, var: str, pool=None, th_of=None) -> pd.DataFrame:
    return DW.assemble(D, var, DW.walk(D, var, pool, th_of))


def _worlds(D: dict) -> tuple:
    return (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("эффект u %d" % PRE_EFF, KS.with_rv(D, DW.eff(D, PRE_EFF, "u"))),
            ("эффект E/RV %d" % PRE_EFFE, KS.with_rv(D, DW.eff(D, PRE_EFFE, "er"))))


def k_inputs() -> list:
    D, bad = _D(), []
    st = WDD.get()
    got = {"rck": (WFD.sha_file(WFD.RCK), WFD.RCK_SHA), "W9-U1n": (WFD.sha_file(DW.W9_PATH), DW.W9_SHA), "склад wdr (массивы)": (WDD.store_sha(st), DW.STORE_SHA)}
    for k, (g, w) in got.items():
        print("inputs: %s sha %s… (зафиксирован %s…): %s" % (k, g[:12], w[:12], g == w))
        bad += [] if g == w else ["sha %s ≠ зафиксированному" % k]
    src = WDD.Src().p
    for p in (src.bars_dir / "SBER.parquet", src.new_sber, src.imoex_archive):
        print("inputs: %s sha %s…" % (os.path.relpath(p, WFD.ROOT), _sha(p)[:12]))
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    na = sum(b - a for a, b in zip(pos, pos[1:] + [len(D["d"])]) if a in act)
    print("inputs: склад %s, v %s, R %d, TAG %d; дат %d; маска (нет x) %d; активных месяцев %d с %s, активных дат %d; W9 ≠ S-RCK на %d датах"
          % (st["path"], st["meta"]["v"], st["meta"]["R"], st["meta"]["tag"], len(D["d"]), int(D["mask"].sum()), len(act), pd.Timestamp(D["d"][act[0]]).date(), na,
             int((D["F0"] != D["FR"]).sum())))
    return bad + ([] if len(act) == 75 and pd.Timestamp(D["d"][act[0]]) == pd.Timestamp("2020-08-03") else ["активных месяцев ≠ 75 или начало ≠ 2020-08-03"])


def k_store() -> list:
    bad = WDD.selftest(days_step=29, n_perm=2)
    st = WDD.get()
    with np.errstate(invalid="ignore"):
        dev = np.nanmax(np.abs(st["u"] - (st["dr"] - st["er"])) / (1.0 + np.abs(st["u"])))
    print("store: u = dr − er (разложение main = abl − ctrl), max отн. %.1e (допуск %.0e)" % (dev, TOL_IND))
    return bad + ([] if dev <= TOL_IND else ["u ≠ dr − er"])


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
        RW2.rows_roles(r, _sha(p), "DR")       # тот же разбор строк, что у регистратора волн ≥ W4 (только чтение)
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "DR" and got == ROLES and card and not parse
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), len(rows), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, ROLES, parse)]


def _indep(D: dict, var: str) -> float:
    """Независимая сверка: условия оптимума выпуклой цели mean_T[U e^{−θ₀−θ₁z̃} + θ₀ + θ₁z̃] + λθ₁² своей записью (∂/∂θ₀ = 1 − mean q, ∂/∂θ₁ = mean z̃(1 − q) + 2λθ₁, q = U e^{−h}),
    затем ln A = clip(θ₁z̃_R; min_T θ₁z̃, max_T θ₁z̃) − ln mean_T e^{θ₁z̃} без свободного члена (он сокращается) против прохода. -> (max |∇|, max |Δ ln A|)."""
    gw, lw, U = 0.0, 0.0, D["rv"] / D["F0"]
    for a, b, r in DW.walk(D, var):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, D["x"], a), int)
        T, okR, XT, XR = DW.month(D, var, a, b, P)
        z, zr, (t0, t1) = XT[:, 1], XR[:, 1], r["p"]
        q = U[T] * np.exp(-(t0 + t1 * z))
        gw = max(gw, abs(1.0 - float(np.mean(q))), abs(float(np.mean(z * (1.0 - q))) + 2.0 * DW.LAM_L * t1))
        h = t1 * z
        la = np.clip(t1 * zr, h.min(), h.max()) - np.log(np.mean(np.exp(h)))
        lw = max(lw, float(np.max(np.abs(la - r["lnA"][okR]))) if okR.any() else 0.0)
    return gw, lw


def k_nest() -> list:
    D, bad = _D(), []
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in DW.VARS:
        df = _run(D, v, pool=empty)
        bad += [] if df["F"].to_numpy().tobytes() == D["F0"].tobytes() else ["%s: пустой пул — F ≠ W9 побитно" % v]
    print("nest: пустой пул (реальные входы, rv = NaN, без подгонки) → F = W9 побитно у %d рядов: %s" % (len(DW.VARS), not bad))
    Ds = _worlds(D)[1][1]
    for v in DW.VARS:
        okc = True
        for c in (0.0, 0.37, -1.2):
            ok = _run(Ds, v, th_of=lambda X, e, a, c=c: np.array([c, 0.0]))["F"].to_numpy().tobytes() == Ds["F0"].tobytes()
            okc &= ok
            bad += [] if ok else ["%s: b̂₁ = 0, b̂₀ = %.2f — F ≠ W9 побитно" % (v, c)]
        print("nest [%s]: %s — нейтральная точка b̂₁ = 0 (b̂₀ = 0; 0,37; −1,2) → F = W9 побитно: %s" % (_worlds(D)[1][0], DW.VARS[v]["id"], okc))
    for name, Dw in _worlds(D):
        w = {v: _indep(Dw, v) for v in DW.VARS}
        print("nest [%s]: независимая сверка — max |∇| цели в θ̂ (допуск %.0e) и max |Δ ln A| (допуск %.0e): %s"
              % (name, TOL_GRAD, TOL_IND, {DW.VARS[v]["id"]: "%.1e / %.1e" % x for v, x in w.items()}))
        bad += ["[%s] %s: условия оптимума или ln A ≠ проходу (%.1e, %.1e)" % (name, v, *x) for v, x in w.items() if not (x[0] <= TOL_GRAD and x[1] <= TOL_IND)]
    d1 = float(np.max(np.abs(_run(Ds, "wdr1")["lnA"].to_numpy())))
    d2 = float(np.max(np.abs(_run(Ds, "wdr1")["lnA"].to_numpy() - _run(Ds, "wdrr")["lnA"].to_numpy())))
    print("nest: нетавтологичность (мир эффекта u): max |ln A(DR1)| = %.4f; max |ln A(DR1) − ln A(DRr)| = %.4f (оба > %.0e)" % (d1, d2, TOL_MUT))
    return bad + ([] if d1 > TOL_MUT and d2 > TOL_MUT else ["DR1 ≈ W9 или ≈ DRr на мире эффекта — поправка слепа"])


def k_level() -> list:
    """mean_T A = 1 на конечной функции после обрезки — каждый активный месяц, 3 ряда, 3 мира; мутанты (а) clip(h − mean_T h) и «k_T применён» обязаны его нарушать."""
    D, bad = _D(), []
    for name, Ds in _worlds(D):
        for v in DW.VARS:
            parts = DW.walk(Ds, v)
            bad += ["[%s] %s %s" % (name, v, x) for x in SW._prop_bad(Ds, parts)]
            print("level [%s] %s" % (name, SW._summary(DW.VARS[v]["id"], SW.levels(Ds, parts))))
    Dr = _worlds(D)[1][1]
    U, worst, mut_a, mut_k = Dr["rv"] / Dr["F0"], 0.0, [], []
    for a, b, r in DW.walk(Dr, "wdr1"):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T, _, XT, _ = DW.month(Dr, "wdr1", a, b, P)
        hT = XT @ r["p"]
        la = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut_a.append(abs(float(np.mean(np.exp(la))) - 1.0))
        kT = float(np.log(np.mean(U[T] * np.exp(-hT))))
        mut_k.append(abs(float(np.mean(np.exp(kT + hT))) - 1.0))
        worst = max(worst, abs(r["lev"]["dA_T"]))      # применённый множитель DR1 на T из прохода (`wdr_walk.walk`), не пересчёт (↺ D1)
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» — %.2e (оба обязаны > %.0e); применённый множитель DR1 на том же T (проход) — %.1e"
          % (max(mut_a), max(mut_k), TOL_MUT, worst))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, DW.eff(D, PRE_PIT, "u"))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in DW.VARS}
    rng = np.random.default_rng(PRE_PIT)
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        C["FR"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = all(_run(C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in DW.VARS)
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV", "rv"), ("W9", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = _run(C2, "wdr1")["F"].to_numpy()[a: i + 1].tobytes() != base["wdr1"][a: i + 1].tobytes()
        C3 = dict(Ds, Z={k: z.copy() for k, z in Ds["Z"].items()})
        C3["Z"]["u"][j] += 3.0
        seen["x"] = _run(C3, "wdr1")["F"].to_numpy()[a: i + 1].tobytes() != base["wdr1"][a: i + 1].tobytes()
        print("pit: d* = %s — 3 ряда ≤ d* побитно при порче будущих RV, W9, S-RCK, x: %s; пара пула t⁺ = %s: порча меняет DR1 — RV %s, W9 %s, x %s; S-RCK %s (ожидается False)"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["RV"], seen["W9"], seen["x"], seen["S-RCK"]))
        bad += [] if seen["RV"] and seen["W9"] and seen["x"] else ["проверка PIT слепа (порча пары пула не меняет DR1) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["DR1 зависит от S-RCK (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in DW.VARS:
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % DW.VARS[v]["id"])
    print("pit: λ_L = %.2f постоянна (выбора λ, сетки и отбора нет); m_T и границы обрезки — только по h пула T (свойство и порча выше)" % DW.LAM_L)
    return bad


def connected() -> bool:
    return any("DR" in tuple(t) for w, t in GU.WAVE_TEAMS.items() if w == "W15")


def k_scan() -> list:
    if not connected():
        return ["W15/DR нет в таблице волн (раздел I пакета, инженер) — скан отложен"]
    b = GU.team_scan("DR")
    print("scan: w1_guard.team_scan(DR): %s" % (b or "пусто"))
    return b


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = (df["active"] & ~df["masked"]).to_numpy(), df["F"].to_numpy()       # активные даты вне маски
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _null(cfg: dict, res: dict) -> list:
    D, bad, cost = _D(), [], {v: [] for v in DW.VARS}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in cost:
            c, fin, _ = _cost(Ds, _run(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0,
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        cond = v == "wdr1"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if cond else "справочно", DW.VARS[v]["id"], cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX,
                 r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if cond:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W15-DR1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W15-DR1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, key: str, res: dict) -> list:
    """Мир эффекта по key: база W9, оракул W9·e^{g} (на пути выпуска: над W9 слоёв нет), знаменатель q̄_W9 − q̄_orc по сценарию (среднее по реализациям), доля и порог — до запуска."""
    D, bad = _D(), []
    go = np.log(DW.oracle(D, key) / D["F0"])
    q, sh, sdr, lev = ({v: [] for v in DW.VARS} for _ in range(4))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, DW.eff(D, sd, key))
        for v in DW.VARS:
            df = _run(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], go[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(go))[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    for v in DW.VARS:
        mv = float(np.mean(q[v]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], key=key, q_W9=m0, q_orc=mo, q=mv, share_oracle=(m0 - mv) / (m0 - mo), share_sd=float(np.std([(a0 - x) / (m0 - mo) for a0, x in zip(q0, q[v])], ddof=1)) if len(q0) > 1 else 0.0,
                 r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])), sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])),
                 vs_W9_pct=100 * (mv / m0 - 1))
        res["%s_%s" % (wn, v)] = r
        cond = wn == "eff" and v == "wdr1"
        print("%s [мир %s, %d реализ.] %s: доля оракула %.3f (sd по реализациям %.3f); R²_shape %.3f (min %.3f); sd(ln A)/sd(g) %.3f (min %.3f); ошибка уровня %+.4f; к W9 %.3f %%"
              % ("A-NZ/A-SH" if cond else "справочно", key, len(cfg[wn]), DW.VARS[v]["id"], r["share_oracle"], r["share_sd"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"],
                 r["sd_ratio_min"], r["level_err"], r["vs_W9_pct"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W15-DR1: доля %.3f < %.2f или не лучше W9" % (r["share_oracle"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH W15-DR1: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    return bad


def syn(cfg: dict) -> tuple:
    res = {}
    bad = _null(cfg, res) + _world(cfg, "eff", "u", res) + _world(cfg, "effe", "er", res)
    return bad, res


CHECKS = dict(inputs=k_inputs, store=k_store, reg=k_reg, nest=k_nest, level=k_level, pit=k_pit, scan=k_scan)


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
    rec = {"v": "wdr-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": _shas()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s: файлов %d, модулей и входов замыкания %d" % (path.name, len(rec["sha256"]["files"]), len(rec["sha256"]["closure"])))
    return rec


def frozen_bad(path: Path) -> list:
    if not path.exists():
        return ["нет %s (заморозка до допуска)" % path.name]
    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()
    bad = ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "closure") for k in sorted(set(fr[g]) | set(now[g])) if fr[g].get(k) != now[g].get(k)]
    return bad


def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:
    """Единственный допуск. До замка: FREEZE есть и sha каждого файла и входа = FREEZE; нет замка и результата; W15/DR в таблице волн. Замок — до первого расчёта, не снимается."""
    fb = frozen_bad(frz)
    if fb:
        raise SystemExit("заморозка не сверяется — допуск отказан до замка: %s" % "; ".join(fb[:5]))
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if not connected():
        raise SystemExit("W15/DR нет в таблице волн — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wdr-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name, frz.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "wdr-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение: %s; записан %s; admit: %s" % (ro, out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Заморозка, замок и единственность на временных путях scratchpad (seeds `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, frz, bad = d / "ADMIT.json", d / "ADMIT.lock", d / "FREEZE.json", []
    for p in (out, lock, frz):
        if p.exists():
            p.unlink()
    try:
        admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт без заморозки") or {})
        bad.append("допуск без FREEZE не отказан")
    except SystemExit as e:
        print("lock-test: без FREEZE отказ до замка (замка нет: %s): %s" % (not lock.exists(), e))
    freeze(frz, out, lock)
    rec = json.loads(frz.read_text(encoding="utf-8"))
    k0 = next(iter(rec["sha256"]["files"]))
    rec["sha256"]["files"][k0] = "0" * 64
    frz2 = d / "FREEZE_bad.json"
    frz2.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    try:
        admit(CFG["lock"], out, lock, frz2, pre=lambda: bad.append("расчёт при чужом sha") or {})
        bad.append("допуск при sha ≠ FREEZE не отказан")
    except SystemExit as e:
        print("lock-test: sha файла ≠ FREEZE — отказ до замка (замка нет: %s): %s" % (not lock.exists(), str(e)[:90]))
    bad += [] if not lock.exists() else ["замок записан при отказе заморозки"]
    frz2.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, frz, pre=lambda: order.append(lock.exists()) or {})
    r1, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wdr-lock-1" and lk["seeds"]["null"] == [84185, 84187] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if r1["v"] == "wdr-admit-1" and "null_wdr1" in r1["result"] and "eff_wdr1" in r1["result"] else ["содержимое результата"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        try:
            admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта: %s" % (what, e))
    try:
        freeze(frz, out, lock)
        bad.append("повторная заморозка не отказана")
    except SystemExit:
        print("lock-test: повторная заморозка отказана: True")
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, frz, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, frz, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения замок остался, результата нет, повтор отказан: True")
    for p in (lock2, frz):
        p.unlink()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые FREEZE.json / ADMIT.* существуют: %s" % (rc, order == [True], FREEZE.exists() or ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой FREEZE.json или ADMIT.* существует"] if FREEZE.exists() or ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "diag", "lock-test", "freeze", "admit") if "--" + m in argv), None)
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
        bad = {"syn": syn(CFG[mode])[0]}
    elif mode == "diag":
        bad = {"diag": DW.diag(_D())}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра и ключей, rck, рядов W9/X, документов W15/DR кроме FREEZE/ADMIT.*; выходов W15/DR нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
