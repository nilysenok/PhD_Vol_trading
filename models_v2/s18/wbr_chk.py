"""W15-BR, проверки до расчёта, заморозка и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W15/BR/CARD.md`, разд. 8–10; гейты `W15/BR/GATES.md`; seeds — `W15/BR/SEEDS.md`).
Образец — `wdr_chk`. Только синтетика над W9: реальные календарь, W9-U1n (F0), S-RCK (FR), признаки `wbr_data`; RV_syn = W9·exp(ε); реальная RV t⁺ сразу NaN (`wbr_walk.syn_frame`).
- `--pre` (seeds 84800…84803): inputs, store (тождества и PIT склада, x = доля − ожидание), reg, nest (W9 побитно, независимая формула), level (mean_T A = 1 на применённом множителе, мутанты), pit, scan.
- `--smoke` — код условий допуска на seeds разработки 84810…84884 (не допуск, ничего не пишет); `--diag` — «дубль по информации» с C и сопоставления (только входы дня d).
- `--lock-test` — заморозка, замок, единственность на путях scratchpad `w15/br/lock/`; `--freeze` — **координатор**: `FREEZE.json` (sha файлов, замыкания, склада); повтор — отказ.
- `--admit` — **один запуск координатора после «зафиксировано»**: нет FREEZE.json или sha любого файла ≠ FREEZE (группы files и closure сверяются раздельно, № 192) — отказ до замка;
  ADMIT.lock / ADMIT.json есть или W15/BR нет в таблице волн — отказ до расчёта; иначе замок (`"v": "wbr-lock-1"`) до первого расчёта, не снимается; всё из `--pre` + условия на seeds 95800…95879;
  результат — `ADMIT.json` (`"v": "wbr-admit-1"`).
Условия допуска (обязательны; процедура W15-BR1; W15-BRp, W15-BRw — та же процедура с другим x): A-B8 ≤ 0,50 % (5), A-B8w ≤ 0,50 % (50), A-NZ доля ≥ 0,40, A-SH R²_shape ≥ 0,50 и min sd-доля ≥ 0,25, A-F.
Запуск: python3 -W ignore -m models_v2.s18.wbr_chk --pre | --smoke | --diag | --lock-test | --freeze | --admit"""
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
from models_v2.s17.fwd_src import Src  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wbr_data as WBD  # noqa: E402
from models_v2.s18 import wbr_syn as BS  # noqa: E402
from models_v2.s18 import wbr_walk as BW  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUTD = WFD.ROOT / "docs/otchety/harj_struct/W15/BR"
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/br")
TOL_GRAD, TOL_PROP, TOL_MUT, TOL_IND = 1e-10, 1e-12, 1e-6, 1e-12
PRE_NULL, PRE_EFF, PRE_PIT, PRE_EFFW = BW.PRE_NULL, BW.PRE_EFF, 84802, 84803
CFG = {
    "admit": dict(null=tuple(range(95800, 95850)), eff=tuple(range(95850, 95870)), effw=tuple(range(95870, 95880))),
    "smoke": dict(null=tuple(range(84810, 84860)), eff=tuple(range(84860, 84880)), effw=tuple(range(84880, 84885))),
    "lock": dict(null=(84885, 84886, 84887), eff=(84888,), effw=(84889,)),
}
ROLES = {"W15-BR1": "main", "W15-BRp": "abl", "W15-BRw": "ctrl"}
FILES_FIX = ["models_v2/s18/%s" % f for f in ("wbr_data.py", "wbr_walk.py", "wbr_syn.py", "wbr_chk.py")] + \
            ["docs/otchety/harj_struct/W15/BR/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = BW.syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    ds = [BW.W9_PATH.parent, BW.OUT]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W15/BR существуют"] = str(BW.OUT.exists())
    return out


def _bars_files() -> list:
    s = Src()
    return [s.archive_path(t) for t in ("SBER", "IMOEX") + WBD.PAP] + [s.new_path(t) for t in ("SBER", "IMOEX") + WBD.PAP]


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + rck + W9-U1n + бары SBER, IMOEX и 16 бумаг (архив, новый период); sha массивов склада."""
    base = WFD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WFD.ROOT): _sha(f) for f in fs}
    out.update({os.path.relpath(p, WFD.ROOT): _sha(p) for p in [WFD.RCK, BW.W9_PATH] + _bars_files()})
    out["store_sha256"] = BW.STORE_SHA
    return out


def _worlds(D: dict) -> tuple:
    return (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("эффект x_b %d" % PRE_EFF, KS.with_rv(D, BW.eff(D, PRE_EFF, "b"))),
            ("эффект x_w %d" % PRE_EFFW, KS.with_rv(D, BW.eff(D, PRE_EFFW, "w"))))


def k_inputs() -> list:
    D, bad = _D(), []
    st = WBD.get()
    got = {"rck": (WFD.sha_file(WFD.RCK), WFD.RCK_SHA), "W9-U1n": (WFD.sha_file(BW.W9_PATH), BW.W9_SHA), "склад wbr (массивы)": (WBD.store_sha(st), BW.STORE_SHA)}
    for k, (g, w) in got.items():
        print("inputs: %s sha %s… (зафиксирован %s…): %s" % (k, g[:12], w[:12], g == w))
        bad += [] if g == w else ["sha %s ≠ зафиксированному" % k]
    print("inputs: баров (SBER, IMOEX, 16 бумаг; архив и новый период) — %d файлов, все есть: %s" % (len(_bars_files()), all(p.exists() for p in _bars_files())))
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    na = sum(b - a for a, b in zip(pos, pos[1:] + [len(D["d"])]) if a in act)
    print("inputs: склад %s, v %s, TAG %d; дат %d; маска (нет x) %d %s; активных месяцев %d с %s, активных дат %d"
          % (st["path"], st["meta"]["v"], st["meta"]["tag"], len(D["d"]), int(D["mask"].sum()), [str(pd.Timestamp(d).date()) for d in D["d"][D["mask"]]], len(act),
             pd.Timestamp(D["d"][act[0]]).date(), na))
    return bad + ([] if len(act) == 75 and pd.Timestamp(D["d"][act[0]]) == pd.Timestamp("2020-08-03") else ["активных месяцев ≠ 75 или начало ≠ 2020-08-03"])


def k_store() -> list:
    bad = WBD.selftest()
    st = WBD.get()
    dev = max(float(np.nanmax(np.abs(np.asarray(st[x]) - (np.asarray(st[a]) - np.asarray(st[h]))))) for x, a, h in (("xb", "b", "bh"), ("xp", "bp", "bph"), ("xw", "w", "wh")))
    print("store: x = доля − ожидание (x_b, x_p, x_w), max |Δ| %.1e (допуск %.0e)" % (dev, TOL_IND))
    return bad + ([] if dev <= TOL_IND else ["x ≠ доля − ожидание"])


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
        RW2.rows_roles(r, _sha(p), "BR")       # тот же разбор строк, что у регистратора волн ≥ W4 (только чтение)
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "BR" and got == ROLES and card and not parse
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), len(rows), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, ROLES, parse)]


def _indep(D: dict, var: str) -> tuple:
    """Независимая сверка: условия оптимума mean_T[U e^{−θ₀−θ₁z̃} + θ₀ + θ₁z̃] + λθ₁² своей записью и ln A = clip(θ₁z̃_R; min_T, max_T) − ln mean_T e^{θ₁z̃} против прохода."""
    gw, lw, U = 0.0, 0.0, D["rv"] / D["F0"]
    for a, b, r in BW.walk(D, var):
        if not r["active"]:
            continue
        T, okR, XT, XR = BW.month(D, var, a, b, np.asarray(RL.pool_of("CK", None, D["x"], a), int))
        z, zr, (t0, t1) = XT[:, 1], XR[:, 1], r["p"]
        qq = U[T] * np.exp(-(t0 + t1 * z))
        gw = max(gw, abs(1.0 - float(np.mean(qq))), abs(float(np.mean(z * (1.0 - qq))) + 2.0 * BW.LAM_L * t1))
        h = t1 * z
        la = np.clip(t1 * zr, h.min(), h.max()) - np.log(np.mean(np.exp(h)))
        lw = max(lw, float(np.max(np.abs(la - r["lnA"][okR]))) if okR.any() else 0.0)
    return gw, lw


def k_nest() -> list:
    D, bad = _D(), []
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in BW.VARS:
        bad += [] if BS.run_var(D, v, pool=empty)["F"].to_numpy().tobytes() == D["F0"].tobytes() else ["%s: пустой пул — F ≠ W9 побитно" % v]
    print("nest: пустой пул (реальные входы, rv = NaN, без подгонки) → F = W9 побитно у %d рядов: %s" % (len(BW.VARS), not bad))
    W = _worlds(D)
    Ds = W[1][1]
    for v in BW.VARS:
        okc = True
        for c in (0.0, 0.37, -1.2):
            ok = BS.run_var(Ds, v, th_of=lambda X, e, a, c=c: np.array([c, 0.0]))["F"].to_numpy().tobytes() == Ds["F0"].tobytes()
            okc &= ok
            bad += [] if ok else ["%s: b̂₁ = 0, b̂₀ = %.2f — F ≠ W9 побитно" % (v, c)]
        print("nest [%s]: %s — нейтральная точка b̂₁ = 0 (b̂₀ = 0; 0,37; −1,2) → F = W9 побитно: %s" % (W[1][0], BW.VARS[v]["id"], okc))
    for name, Dw in W:
        w = {v: _indep(Dw, v) for v in BW.VARS}
        print("nest [%s]: независимая сверка — max |∇| цели в θ̂ (допуск %.0e) и max |Δ ln A| (допуск %.0e): %s"
              % (name, TOL_GRAD, TOL_IND, {BW.VARS[v]["id"]: "%.1e / %.1e" % x for v, x in w.items()}))
        bad += ["[%s] %s: условия оптимума или ln A ≠ проходу (%.1e, %.1e)" % (name, v, *x) for v, x in w.items() if not (x[0] <= TOL_GRAD and x[1] <= TOL_IND)]
    l1, lp = BS.run_var(Ds, "wbr1")["lnA"].to_numpy(), BS.run_var(Ds, "wbrp")["lnA"].to_numpy()
    d1, d2 = float(np.max(np.abs(l1))), float(np.max(np.abs(l1 - lp)))
    print("nest: нетавтологичность (мир эффекта x_b): max |ln A(BR1)| = %.4f; max |ln A(BR1) − ln A(BRp)| = %.4f (оба > %.0e)" % (d1, d2, TOL_MUT))
    return bad + ([] if d1 > TOL_MUT and d2 > TOL_MUT else ["BR1 ≈ W9 или ≈ BRp на мире эффекта — поправка слепа"])


def k_level() -> list:
    """mean_T A = 1 на применённом множителе после обрезки — каждый активный месяц, 3 ряда, 3 мира; мутанты (а) clip(h − mean_T h) и «k_T применён» обязаны его нарушать."""
    D, bad = _D(), []
    for name, Ds in _worlds(D):
        for v in BW.VARS:
            parts = BW.walk(Ds, v)
            bad += ["[%s] %s %s" % (name, v, x) for x in SW._prop_bad(Ds, parts)]
            print("level [%s] %s" % (name, SW._summary(BW.VARS[v]["id"], SW.levels(Ds, parts))))
    Dr = _worlds(D)[1][1]
    U, worst, mut_a, mut_k = Dr["rv"] / Dr["F0"], 0.0, [], []
    for a, b, r in BW.walk(Dr, "wbr1"):
        if not r["active"]:
            continue
        T, _, XT, _ = BW.month(Dr, "wbr1", a, b, np.asarray(RL.pool_of("CK", None, Dr["x"], a), int))
        hT = XT @ r["p"]
        la = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut_a.append(abs(float(np.mean(np.exp(la))) - 1.0))
        kT = float(np.log(np.mean(U[T] * np.exp(-hT))))
        mut_k.append(abs(float(np.mean(np.exp(kT + hT))) - 1.0))
        worst = max(worst, abs(r["lev"]["dA_T"]))      # применённый множитель BR1 на T из прохода (`wbr_walk.walk`), не пересчёт (D1)
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» — %.2e (оба обязаны > %.0e); применённый множитель BR1 на T (проход) — %.1e"
          % (max(mut_a), max(mut_k), TOL_MUT, worst))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, BW.eff(D, PRE_PIT, "b"))
    base = {v: BS.run_var(Ds, v)["F"].to_numpy() for v in BW.VARS}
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
        ok = all(BS.run_var(C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in BW.VARS)
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV", "rv"), ("W9", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = BS.run_var(C2, "wbr1")["F"].to_numpy()[a: i + 1].tobytes() != base["wbr1"][a: i + 1].tobytes()
        C3 = dict(Ds, Z={k: z.copy() for k, z in Ds["Z"].items()})
        C3["Z"]["b"][j] += 3.0
        seen["x"] = BS.run_var(C3, "wbr1")["F"].to_numpy()[a: i + 1].tobytes() != base["wbr1"][a: i + 1].tobytes()
        print("pit: d* = %s — 3 ряда ≤ d* побитно при порче будущих RV, W9, S-RCK, x: %s; пара пула t⁺ = %s: порча меняет BR1 — RV %s, W9 %s, x %s; S-RCK %s (ожидается False)"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["RV"], seen["W9"], seen["x"], seen["S-RCK"]))
        bad += [] if seen["RV"] and seen["W9"] and seen["x"] else ["проверка PIT слепа (порча пары пула не меняет BR1) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["BR1 зависит от S-RCK (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in BW.VARS:
        try:
            BS.run_var(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % BW.VARS[v]["id"])
    print("pit: λ_L = %.2f постоянна (выбора λ, сетки и отбора нет); m_T и границы обрезки — только по h пула T; склад — PIT по барам (store: selftest)" % BW.LAM_L)
    return bad


def connected() -> bool:
    return any("BR" in tuple(t) for w, t in GU.WAVE_TEAMS.items() if w == "W15")


def k_scan() -> list:
    if not connected():
        return ["W15/BR нет в таблице волн (раздел I пакета, инженер) — скан отложен"]
    b = GU.team_scan("BR")
    print("scan: w1_guard.team_scan(BR): %s" % (b or "пусто"))
    return b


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
    rec = {"v": "wbr-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": _shas()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s: файлов %d, модулей и входов замыкания %d" % (path.name, len(rec["sha256"]["files"]), len(rec["sha256"]["closure"])))
    return rec


def frozen_bad(path: Path) -> list:
    if not path.exists():
        return ["нет %s (заморозка до допуска)" % path.name]
    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()
    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "closure") for k in sorted(set(fr[g]) | set(now[g])) if fr[g].get(k) != now[g].get(k)]


def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:
    """Единственный допуск. До замка: FREEZE есть и sha каждого файла и входа = FREEZE; нет замка и результата; W15/BR в таблице волн. Замок — до первого расчёта, не снимается."""
    fb = frozen_bad(frz)
    if fb:
        raise SystemExit("заморозка не сверяется — допуск отказан до замка: %s" % "; ".join(fb[:5]))
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if not connected():
        raise SystemExit("W15/BR нет в таблице волн — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wbr-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name, frz.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = BS.syn(cfg, _D())
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "wbr-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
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
    for g in ("files", "closure"):      # подмена sha в каждой группе по отдельности (№ 192: группы не сливаются)
        r2 = json.loads(json.dumps(rec))
        r2["sha256"][g][next(iter(r2["sha256"][g]))] = "0" * 64
        frz2 = d / "FREEZE_bad.json"
        frz2.write_text(json.dumps(r2, ensure_ascii=False), encoding="utf-8")
        try:
            admit(CFG["lock"], out, lock, frz2, pre=lambda: bad.append("расчёт при чужом sha") or {})
            bad.append("допуск при sha ≠ FREEZE (%s) не отказан" % g)
        except SystemExit as e:
            print("lock-test: sha (%s) ≠ FREEZE — отказ до замка (замка нет: %s): %s" % (g, not lock.exists(), str(e)[:90]))
        frz2.unlink()
    bad += [] if not lock.exists() else ["замок записан при отказе заморозки"]
    order = []
    rc = admit(CFG["lock"], out, lock, frz, pre=lambda: order.append(lock.exists()) or {})
    r1, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wbr-lock-1" and lk["seeds"]["null"] == [84885, 84887] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if r1["v"] == "wbr-admit-1" and "null_wbr1" in r1["result"] and "eff_wbr1" in r1["result"] else ["содержимое результата"]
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
        bad = {"syn": BS.syn(CFG[mode], _D())[0]}
    elif mode == "diag":
        bad = {"diag": BS.diag()}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра и ключей, rck, рядов W9/X, документов W15/BR кроме FREEZE/ADMIT.*; выходов W15/BR нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
