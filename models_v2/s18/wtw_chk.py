"""W15-TW, проверки до расчёта, заморозка и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W15/TW/CARD.md`, разд. 8–9; гейты `W15/TW/GATES.md`; seeds — `W15/TW/SEEDS.md`).
Образец — `wbr_chk` / `wdr_chk`. Синтетика над W9: реальные календарь, W9-U1n (F0), S-RCK (FR), D/RV склада DR; RV_syn = W9·exp(ε); реальная RV t⁺ — NaN (`wtw_walk.syn_frame`).
Исключение (поручение координатора): `long` — длинное окно на реальном пути = воспроизведение зарегистрированного W15-DRr, сравнивается только колонка F; потери не считаются.
- `--pre` (seeds 84900…84904): inputs, reg, nest, long, window, level, pit, scan.
- `--smoke` — код условий допуска на seeds разработки 84910…84989 (не допуск, ничего не пишет).
- `--lock-test` — заморозка, замок, единственность на путях scratchpad `w15/tw/lock/`; `--freeze` — **координатор**: `FREEZE.json`; повтор — отказ.
- `--admit` — **один запуск координатора после «зафиксировано»**: нет FREEZE.json или sha любого файла ≠ FREEZE (группы files и closure раздельно, № 192) — отказ до замка;
  ADMIT.lock / ADMIT.json есть или W15/TW нет в таблице волн — отказ до расчёта; иначе замок (`"v": "wtw-lock-1"`) до первого расчёта, не снимается; всё из `--pre` + условия на seeds
  95900…95979; результат — `ADMIT.json` (`"v": "wtw-admit-1"`).
Условия допуска (процедура W15-TW1): A-B8 ≤ 0,50 % (5), A-B8w ≤ 0,50 % (50), A-NZ доля ≥ 0,40 (мир сдвига), A-SH R²_shape ≥ 0,50 и min sd-доля ≥ 0,25, A-WIN q̄(TW1) < q̄(длинное), A-F.
Запуск: python3 -W ignore -m models_v2.s18.wtw_chk --pre | --smoke | --lock-test | --freeze | --admit"""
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
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wtw_syn as TS  # noqa: E402
from models_v2.s18 import wtw_walk as BW  # noqa: E402

OUTD = WFD.ROOT / "docs/otchety/harj_struct/W15/TW"
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/tw")
TOL_GRAD, TOL_PROP, TOL_MUT, TOL_IND = 1e-10, 1e-12, 1e-6, 1e-12
PRE_NULL, PRE_EFF, PRE_PIT, PRE_STAT, PRE_FLIP = BW.PRE_NULL, BW.PRE_EFF, 84902, 84903, 84904
CFG = {
    "admit": dict(null=tuple(range(95900, 95950)), eff=tuple(range(95950, 95970)), stat=tuple(range(95970, 95975)), flip=tuple(range(95975, 95980))),
    "smoke": dict(null=tuple(range(84910, 84960)), eff=tuple(range(84960, 84980)), stat=tuple(range(84980, 84985)), flip=tuple(range(84985, 84990))),
    "lock": dict(null=(84990, 84991, 84992), eff=(84993,), stat=(84994,), flip=(84995,)),
}
ROLES = {"W15-TW1": "main", "W15-TWs": "abl"}
FILES_FIX = ["models_v2/s18/%s" % f for f in ("wtw_walk.py", "wtw_syn.py", "wtw_chk.py")] + \
            ["docs/otchety/harj_struct/W15/TW/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = BW.syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    ds = [BW.W9_PATH.parent, BW.DRR_PATH.parent]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W15/TW существуют"] = str(BW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + rck + W9-U1n + склад DR (файл) + W15-DRr; sha массивов склада."""
    base = WFD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WFD.ROOT): _sha(f) for f in fs}
    out.update({os.path.relpath(p, WFD.ROOT): _sha(p) for p in (WFD.RCK, BW.W9_PATH, BW.STORE_PATH, BW.DRR_PATH)})
    out["store_sha256"] = BW.STORE_SHA
    return out


def _act(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]


def k_inputs() -> list:
    D, bad = _D(), []
    st = BW.load_store()
    got = {"rck": (WFD.sha_file(WFD.RCK), WFD.RCK_SHA), "W9-U1n": (WFD.sha_file(BW.W9_PATH), BW.W9_SHA), "склад DR (файл)": (_sha(BW.STORE_PATH), BW.STORE_FILE_SHA),
           "склад DR (массивы)": (BW.store_sha(st), BW.STORE_SHA), "W15-DRr": (_sha(BW.DRR_PATH), BW.DRR_SHA)}
    for k, (g, w) in got.items():
        print("inputs: %s sha %s… (зафиксирован %s…): %s" % (k, g[:12], w[:12], g == w))
        bad += [] if g == w else ["sha %s ≠ зафиксированному" % k]
    act, pos = _act(D), YA.month_starts(D["x"]["d"])
    na = sum(b - a for a, b in zip(pos, pos[1:] + [len(D["d"])]) if a in act)
    print("inputs: склад %s, v %s, tag %d, R %d; дат %d; маска %d; активных месяцев %d с %s, активных дат %d"
          % (st["path"], st["meta"]["v"], st["meta"]["tag"], st["meta"]["R"], len(D["d"]), int(D["mask"].sum()), len(act), pd.Timestamp(D["d"][act[0]]).date(), na))
    return bad + ([] if len(act) == 75 and na == 1549 and pd.Timestamp(D["d"][act[0]]) == pd.Timestamp("2020-08-03") else ["активных месяцев ≠ 75, дат ≠ 1549 или начало ≠ 2020-08-03"])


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
        RW2.rows_roles(r, _sha(p), "TW")       # тот же разбор строк, что у регистратора волн ≥ W4 (только чтение)
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "TW" and got == ROLES and card and not parse
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), len(rows), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, ROLES, parse)]


def _indep(D: dict, win: str) -> tuple:
    """Независимая сверка окна: условия оптимума mean_T[U e^{−θ₀−θ₁z̃} + θ₀ + θ₁z̃] + λθ₁² своей записью и ln A = clip(θ₁z̃_R; min_T, max_T) − ln mean_T e^{θ₁z̃} против прохода."""
    gw, lw, U = 0.0, 0.0, D["rv"] / D["F0"]
    for a, b, r in BW.walk(D, win):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, D["x"], a), int)
        T, okR, XT, XR = BW.month(D, a, b, P if win == "l" else P[-BW.K_SHORT:])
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
    o = TS.run_all(D, pool=empty)
    ok = all(o[s].tobytes() == D["F0"].tobytes() for s in TS.SER)
    bad += [] if ok else ["пустой пул — F ≠ W9 побитно"]
    print("nest: пустой пул (реальные входы, rv = NaN, без подгонки) → TW1, TWs, длинное = W9 побитно: %s" % ok)
    Ds = KS.with_rv(D, BW.eff(D, PRE_EFF, "shift"))
    for c in (0.0, 0.37, -1.2):
        o = TS.run_all(Ds, th_of=lambda X, e, a, c=c: np.array([c, 0.0]))
        ok = all(o[s].tobytes() == Ds["F0"].tobytes() for s in TS.SER)
        bad += [] if ok else ["b̂₁ = 0, b̂₀ = %.2f — F ≠ W9 побитно" % c]
        print("nest [сдвиг %d]: b̂₁ = 0, b̂₀ = %.2f в обоих окнах → TW1, TWs, длинное = W9 побитно: %s" % (PRE_EFF, c, ok))
    o = TS.run_all(Ds, k_s=10 ** 9)
    ok = o["TW1"].tobytes() == o["long"].tobytes() and o["TWs"].tobytes() == o["long"].tobytes()
    bad += [] if ok else ["короткое окно ≥ |P| — TW1 ≠ длинному побитно"]
    print("nest: тождество окон (короткое ≥ |P|, один T) → TW1 = TWs = длинное побитно: %s" % ok)
    for name, Dw in (("сдвиг %d" % PRE_EFF, Ds), ("стационарный %d" % PRE_STAT, KS.with_rv(D, BW.eff(D, PRE_STAT, "stat")))):
        w = {win: _indep(Dw, win) for win in BW.WINS}
        print("nest [%s]: независимая сверка — max |∇| в θ̂ (допуск %.0e) / max |Δ ln A| (допуск %.0e): %s" % (name, TOL_GRAD, TOL_IND, {k: "%.1e / %.1e" % x for k, x in w.items()}))
        bad += ["[%s] окно %s: условия оптимума или ln A ≠ проходу (%.1e, %.1e)" % (name, k, *x) for k, x in w.items() if not (x[0] <= TOL_GRAD and x[1] <= TOL_IND)]
    o = TS.run_all(Ds)
    d1 = float(np.max(np.abs(np.log(o["TW1"] / Ds["F0"]))))
    d2 = float(np.max(np.abs(np.log(o["TWs"] / o["long"]))))
    print("nest: нетавтологичность (мир сдвига): max |ln(TW1/W9)| = %.4f; max |ln(F_s/F_l)| = %.4f (оба > %.0e)" % (d1, d2, TOL_MUT))
    return bad + ([] if d1 > TOL_MUT and d2 > TOL_MUT else ["TW1 ≈ W9 или короткое ≈ длинному — поправка слепа"])


def k_long() -> list:
    """Длинное окно на реальном пути = сохранённый W15-DRr побитно (колонка F). Короткое окно и итог на реальной RV не считаются."""
    D = BW.load()
    pl = BW.walk(D, "l")
    eq, n, ok = BW.long_eq_drr(D, pl)
    bad = SW._prop_bad(D, pl)
    print("long: длинное окно (реальный путь, процедура DRr) = W15-DRr побитно: %d из %d строк, весь столбец F: %s; свойство уровня на применённом множителе: %s"
          % (eq, n, ok, "ok" if not bad else bad[:3]))
    return ([] if ok else ["длинное окно ≠ W15-DRr побитно (%d из %d) — нужна W15-TWl" % (eq, n)]) + bad


def k_window() -> list:
    """№ 156: короткое окно — ровно 250 пар с наибольшими t⁺ ≤ D (независимый отбор); активность обоих окон одна."""
    D, bad = KS.with_rv(_D(), KS.null(_D(), PRE_NULL)), []
    ps, pl = BW.both(D)
    tp, d = D["tp"], D["d"]
    for (a, _, rs), (_, _, rl) in zip(ps, pl):
        if rs["active"] != rl["active"]:
            bad.append("%s: активность окон различна" % pd.Timestamp(d[a]).date())
        if not rs["active"]:
            continue
        idx = np.flatnonzero(tp <= d[a])
        full = idx[np.argsort(tp[idx], kind="stable")]
        want = full[-BW.K_SHORT:]
        if not (rs["nw"] == BW.K_SHORT and np.array_equal(rs["T"], want[~D["mask"][want]]) and rl["nw"] == rl["n"] == len(full) and np.array_equal(rl["T"], full[~D["mask"][full]])):
            bad.append("%s: окно ≠ 250 последних закрытых пар или длинное ≠ всему пулу" % pd.Timestamp(d[a]).date())
    na = sum(r["active"] for _, _, r in ps)
    first = next(pd.Timestamp(d[a]).date() for a, _, r in ps if r["active"])
    print("window: активных месяцев (оба окна) %d с %s; короткое = 250 последних пар с t⁺ ≤ D (независимый отбор), длинное = весь пул: %s" % (na, first, not bad))
    return bad


def k_level() -> list:
    """mean_T A = 1 у каждого окна на своём T на применённом множителе (D1, № 205) — нуль, сдвиг, стационарный; мутанты (а) и «k_T применён» на коротком окне обязаны нарушать;
    итог ½A_s + ½A_l — диагностика (ограничение не заявлено)."""
    D, bad = _D(), []
    worlds = (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("сдвиг %d" % PRE_EFF, KS.with_rv(D, BW.eff(D, PRE_EFF, "shift"))),
              ("стационарный %d" % PRE_STAT, KS.with_rv(D, BW.eff(D, PRE_STAT, "stat"))))
    for name, Ds in worlds:
        ps, pl = BW.both(Ds)
        for w, parts in (("s", ps), ("l", pl)):
            bad += ["[%s] окно %s %s" % (name, w, x) for x in SW._prop_bad(Ds, parts)]
            print("level [%s] окно %s: %s" % (name, w, SW._summary(BW.LABEL[w], SW.levels(Ds, parts))))
        ml = BW.mix_levels(Ds, ps, pl)
        print("level [%s] итог (диагностика): max |mean_T_l A_TW1 − 1| = %.2e; max |mean_T_s A_TW1 − 1| = %.2e" % (name, ml["dmix_Tl"].abs().max(), ml["dmix_Ts"].abs().max()))
    Dr = worlds[1][1]
    U, worst, mut_a, mut_k = Dr["rv"] / Dr["F0"], 0.0, [], []
    for a, b, r in BW.walk(Dr, "s"):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T, _, XT, _ = BW.month(Dr, a, b, P[-BW.K_SHORT:])
        hT = XT @ r["p"]
        la = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut_a.append(abs(float(np.mean(np.exp(la))) - 1.0))
        kT = float(np.log(np.mean(U[T] * np.exp(-hT))))
        mut_k.append(abs(float(np.mean(np.exp(kT + hT))) - 1.0))
        worst = max(worst, abs(r["lev"]["dA_T"]))      # применённый множитель короткого окна на T из прохода, не пересчёт (D1)
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» — %.2e (оба обязаны > %.0e); применённый множитель окна s на T (проход) — %.1e"
          % (max(mut_a), max(mut_k), TOL_MUT, worst))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def _changed(C: dict, base: dict, s: str, lo: int, hi: int) -> bool:
    return TS.run_all(C)[s][lo: hi].tobytes() != base[s][lo: hi].tobytes()


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, BW.eff(D, PRE_PIT, "shift"))
    base = TS.run_all(Ds)
    rng = np.random.default_rng(PRE_PIT)
    pos, act = YA.month_starts(D["x"]["d"]), _act(D)
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        C["FR"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        o = TS.run_all(C)
        ok = all(o[s][: i + 1].tobytes() == base[s][: i + 1].tobytes() for s in TS.SER)
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j, j0, j1 = int(P[-1]), int(P[-BW.K_SHORT]), int(P[-BW.K_SHORT - 1])      # последняя пара пула; старшая пара короткого окна; пара сразу перед ним
        seen = {}
        for what, key in (("RV", "rv"), ("W9", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = _changed(C2, base, "TW1", a, i + 1)
        C3 = dict(Ds, Z={k: z.copy() for k, z in Ds["Z"].items()})
        C3["Z"]["dr"][j] += 3.0
        seen["x"] = _changed(C3, base, "TW1", a, i + 1)
        win = {}
        for nm, jj in (("старшая пара окна", j0), ("пара перед окном", j1)):
            C4 = dict(Ds, rv=Ds["rv"].copy())
            C4["rv"][jj] *= 50.0
            win[nm] = (_changed(C4, base, "TWs", a, i + 1), _changed(C4, base, "long", a, i + 1))
        print("pit: d* = %s — TW1, TWs, длинное ≤ d* побитно при порче будущих RV, W9, S-RCK, x: %s; последняя пара пула: порча меняет TW1 — RV %s, W9 %s, x %s; S-RCK %s (ожидается False);"
              " граница окна (TWs, длинное): старшая пара %s, пара перед окном %s (ожидается (True, True) и (False, True))"
              % (pd.Timestamp(ds).date(), ok, seen["RV"], seen["W9"], seen["x"], seen["S-RCK"], win["старшая пара окна"], win["пара перед окном"]))
        bad += [] if seen["RV"] and seen["W9"] and seen["x"] else ["проверка PIT слепа (порча пары пула не меняет TW1) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["TW1 зависит от S-RCK (d* = %s)" % pd.Timestamp(ds).date()]
        bad += [] if win["старшая пара окна"] == (True, True) and win["пара перед окном"] == (False, True) else ["длина короткого окна ≠ 250 по порче пар (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for w in BW.WINS:
        try:
            BW.walk(Ds, w, pool=mut)
            bad.append("окно %s: мутант «закрыто + 1» не отказан" % w)
        except SystemExit:
            print("pit: окно %s — мутант пула «закрыто + 1» отказан сторожем: True" % w)
    print("pit: λ_L = %.2f постоянна (выбора λ, сетки и отбора нет); m_T и границы обрезки — только по h своего T; вход — склад DR (PIT склада — DR)" % BW.LAM_L)
    return bad


def connected() -> bool:
    return any("TW" in tuple(t) for w, t in GU.WAVE_TEAMS.items() if w == "W15")


def k_scan() -> list:
    if not connected():
        return ["W15/TW нет в таблице волн — скан отложен"]
    b = GU.team_scan("TW")
    print("scan: w1_guard.team_scan(TW): %s" % (b or "пусто"))
    return b


CHECKS = dict(inputs=k_inputs, reg=k_reg, nest=k_nest, long=k_long, window=k_window, level=k_level, pit=k_pit, scan=k_scan)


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
    rec = {"v": "wtw-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": _shas()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s: файлов %d, модулей и входов замыкания %d" % (path.name, len(rec["sha256"]["files"]), len(rec["sha256"]["closure"])))
    return rec


def frozen_bad(path: Path) -> list:
    if not path.exists():
        return ["нет %s (заморозка до допуска)" % path.name]
    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()
    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "closure") for k in sorted(set(fr[g]) | set(now[g])) if fr[g].get(k) != now[g].get(k)]


def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:
    """Единственный допуск. До замка: FREEZE есть и sha каждого файла и входа = FREEZE; нет замка и результата; W15/TW в таблице волн. Замок — до первого расчёта, не снимается."""
    fb = frozen_bad(frz)
    if fb:
        raise SystemExit("заморозка не сверяется — допуск отказан до замка: %s" % "; ".join(fb[:5]))
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if not connected():
        raise SystemExit("W15/TW нет в таблице волн — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wtw-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name, frz.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = TS.syn(cfg, _D())
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "wtw-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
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
    bad += [] if lk["v"] == "wtw-lock-1" and lk["seeds"]["null"] == [84990, 84992] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if r1["v"] == "wtw-admit-1" and "null_TW1" in r1["result"] and "eff_TW1" in r1["result"] and "eff_win" in r1["result"] else ["содержимое результата"]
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
    mode = next((m for m in ("pre", "smoke", "lock-test", "freeze", "admit") if "--" + m in argv), None)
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
        bad = {"syn": TS.syn(CFG[mode], _D())[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра и ключей, rck, рядов W9/X и W15/DR, документов W15/TW кроме FREEZE/ADMIT.*; выходов W15/TW нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
