"""W8-U, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W8/U/CARD.md`, разд. 7–8; гейты `W8/U/GATES.md`). Образец — `wq_chk` (структура повторена; свои пути, seeds и условия; `wq_*` не меняются).
Только синтетика: реальные календарь, F_A (W1-A1), S-RCK, состояние склада K; RV_syn = F_A·exp(ε) (`wk_syn.null`, `wp_syn.quadw` над кадром `wu_walk.over_a`). Реальная RV t⁺ не участвует ни в одном расчёте:
на реальном кадре — только вложение без подгонки (пустой пул). Seeds разработки — `W8/U/GATES.md` (644xx, 645xx); 55000…55999 — только `--admit`.
- `--pre`: inputs (sha, даты, F_A, равенство F_A = S-RCK по датам, refit_R), act (75 месяцев с 2020-08-03), reg (черновик ролей), nest (вложения), pit (боевой `wu_walk.walk`), shift (W8-U1e), scan (`w1_guard.team_scan("U")`).
- `--smoke` — тот же код условий допуска на seeds разработки; проверка исполнимости, **не допуск**, ничего не пишет.
- `--lock-test` — замок и единственность допуска на временных путях scratchpad `w8/u/lock/` с seeds разработки (64460…64464, 64520…64521); боевые `W8/U/ADMIT.*` не трогаются.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W8/U/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; иначе замок (`"v": "wu-lock-1"`: время, seeds, sha замыкания) пишется до первого
  расчёта и не снимается; затем всё из `--pre` + условия допуска на seeds 55000…; результат — `ADMIT.json` (`"v": "wu-admit-1"`).
Условия допуска (все обязательны; проверяется W8-U1):
  A-B8: средняя цена W8-U1 к F_A на активных датах вне маски по 5 реализациям нуля (55000…55004) ≤ 0,50 %;
  A-B8w: то же среднее по 50 реализациям (55000…55049) ≤ 0,50 %; разброс — sd, sd среднего 5, 10 групп по 5 (число > 0,50 %, min, max);
  A-NZ: квадратичный мир над F_A (55100…55119): доля разрыва «W8-U1 без квадратов (u1l) → оракул», закрытая квадратами, по средним QLIKE ≥ 0,40 и QLIKE(W8-U1) < QLIKE(F_A);
  A-OR: там же доля выигрыша оракула (QLIKE(F_A) − QLIKE(U1)) / (QLIKE(F_A) − QLIKE(оракул)) по средним ≥ 0,50 (обнуление поправки — провал);
  A-FORM: там же corr(ln A_U1, m) на активных датах вне маски (m — истинный ln E[U | x] мира), среднее по реализациям ≥ 0,70 — сохранение формы, не только уровня;
  A-F: F > 0 и конечен во всех прогонах; плюс inputs, act, reg, nest, pit, shift, scan (как `--pre`).
  Справочно (не условие): цена W8-U1t, W8-U1c, W8-U1e в нуле; доли оракула U1t, U1c в квадратичном мире.
Запуск: python3 -W ignore -m models_v2.s18.wu_chk --pre | --smoke | --lock-test | --admit"""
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
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_syn as S  # noqa: E402
from models_v2.s18 import wq_walk as Q  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W8/U"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w8/u")
B8_MAX, NZ_MIN, OR_MIN, FORM_MIN, TOL_BIG, TAUT = 0.50, 0.40, 0.50, 0.70, 1e-8, 0.01
PRE_NULL, PRE_QUAD, PRE_PIT = 64400, 64500, 64501
CFG = {
    "admit": dict(null=tuple(range(55000, 55050)), quad=tuple(range(55100, 55120))),
    "smoke": dict(null=tuple(range(64400, 64450)), quad=tuple(range(64500, 64520))),
    "lock": dict(null=tuple(range(64460, 64465)), quad=tuple(range(64520, 64522))),
}
N_B8 = 5
ACT0, N_ACT = "2020-08-03", 75
N_EQ, N_NE = 649, 1549           # F_A = S-RCK побитно / ≠ (просмотр 16.11 23:14, RISKS.md разд. 1)
VARS_ID = {k: v["id"] for k, v in UW.VARS.items()}
ROLES = {"W8-U1": ("main", None), "W8-U1c": ("abl", "retrain"), "W8-U1t": ("ablx", "off"), "W8-U1e": ("ctrl", "retrain")}
FILES_FIX = ["models_v2/s18/wu_walk.py", "models_v2/s18/wu_chk.py", "docs/otchety/harj_struct/W8/U/CARD.md", "docs/otchety/harj_struct/W8/U/REG.json",
             "docs/otchety/harj_struct/W8/U/GATES.md", "docs/otchety/harj_struct/W8/U/DIFF.md", "docs/otchety/harj_struct/W8/U/RISKS.md"]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = UW.load()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    ds = [WK.OUT, Q.OUT, UW.A_PATH.parent, WKD.ROOT / "data/regen/harj_struct/W7/R", WKD.ROOT / "docs/otchety/harj_struct/W6/Q", UW.OUT]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W8/U существуют"] = str(UW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck + W1-A1 + W6-Q2."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK, UW.A_PATH, UW.Q2_PATH)})
    return out


def rck_view(DU: dict) -> dict:
    """Тот же мир с опорой S-RCK (для пути W6-Q2 и переноса): F0 := FR."""
    return dict(DU, F0=DU["FR"])


def world(D: dict, rv: np.ndarray) -> dict:
    """Синтетический мир над F_A: rv заменена, lnT — ln A пути W6-Q2 над S-RCK в этом же мире (перенос считается в мире, не берётся из реальных данных)."""
    Ds = KS.with_rv(D, rv)
    Ds["lnT"] = UW.trans_ln(rck_view(Ds))
    return Ds


def _run(D: dict, var: str, pool=None) -> pd.DataFrame:
    return UW.assemble(D, var, UW.walk(D, var, pool))


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def k_inputs() -> list:
    bad = []
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus"])
    bad += [] if WFD.sha_file(WFD.RCK) == WFD.RCK_SHA else ["sha256 rck ≠ зафиксированному"]
    bad += [] if WFD.sha_dates(x) == (WFD.SHA_T, WFD.SHA_DT) else ["sha списков дат ≠ пакету"]
    D = _D()      # load_base: sha W1-A1 / W6-Q2, даты, F_A > 0, refit_R в месяце d и ≤ d, F_Q2 = S-RCK·exp(lnA) побитно — иначе SystemExit
    eq = D["F0"] == D["FR"]
    d0 = np.datetime64(ACT0)
    eq_ok = int(eq.sum()) == N_EQ and int((~eq).sum()) == N_NE and bool(eq[D["d"] < d0].all()) and not bool(eq[D["d"] >= d0].any())
    bad += [] if eq_ok else ["F_A = S-RCK: %d дат, ≠ %d (ожидается %d до %s и %d после)" % (eq.sum(), (~eq).sum(), N_EQ, ACT0, N_NE)]
    st = WKD.load(WKD.OUT)
    bad += [] if st["meta"]["v"] == WKD.VERSION else ["склад K не wk-1"]
    print("inputs: rck %s…; W1-A1 %s…; W6-Q2 %s…; склад K %s… (v %s); n = %d; F_A = S-RCK побитно на %d датах (все < %s), ≠ на %d (все ≥ %s): %s; refit_R в месяце d и ≤ d: True; F_Q2 = S-RCK·exp(lnA) побитно: True"
          % (WFD.RCK_SHA[:12], UW.A_SHA[:12], UW.Q2_SHA[:12], _sha(WKD.OUT)[:12], st["meta"]["v"], len(D["d"]), eq.sum(), ACT0, (~eq).sum(), ACT0, eq_ok))
    return bad


def k_act() -> list:
    D = _D()
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    first = str(pd.Timestamp(D["d"][act[0]]).date())
    eq = D["F0"] == D["FR"]
    sh = []
    for a in (act[0], act[1], act[12], act[36], act[-1]):
        P = RL.pool_of("CK", None, D["x"], a)
        sh.append("%s: %d пар, из них F_A ≠ S-RCK %d (%.3f)" % (pd.Timestamp(D["d"][a]).date(), len(P), int((~eq[P]).sum()), float((~eq[P]).mean())))
    print("act: активных месяцев %d, первый %s (ожидается %d, %s); доля пар пула с F_A ≠ S-RCK (по датам, без целей) — %s" % (len(act), first, N_ACT, ACT0, "; ".join(sh)))
    return [] if (len(act), first) == (N_ACT, ACT0) else ["включение ≠ %d месяцев с %s" % (N_ACT, ACT0)]


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    rows = r.get("rows", [])
    got = [(x.get("id"), x.get("role"), x.get("kind")) for x in rows]
    want = [(VARS_ID[k], *ROLES[VARS_ID[k]]) for k in UW.VARS]
    miss = [x for x in rows if not all(isinstance(x.get(f), str) and x.get(f) for f in ("id", "name", "formula", "params", "status"))]
    ok = r.get("team") == "U" and got == want and not miss and len(rows) <= 4
    print("reg: команда %s, строк %d; (id, роль, kind) = %s; поля id/name/formula/params/status заполнены: %s" % (r.get("team"), len(rows), got, not miss))
    return [] if ok else ["REG.json: роли %s ≠ %s или пустые поля" % (got, want)]


def k_nest() -> list:
    D, bad, n = _D(), [], len(_D()["d"])
    for v in list(UW.VARS) + list(UW.CHK):
        df = _run(D, v, pool=lambda a: np.array([], int))
        same = np.array_equal(df["d"].to_numpy("datetime64[ns]"), D["d"]) and df["F"].to_numpy().tobytes() == D["F0"].tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ F_A побитно" % v]
    print("nest: пустой пул (реальные входы, без подгонки) → F = F_A побитно у %d рядов: %s" % (len(UW.VARS) + len(UW.CHK), not bad))
    for name, rv in (("нуль seed %d" % PRE_NULL, KS.null(D, PRE_NULL)), ("квадратичный seed %d" % PRE_QUAD, S.quadw(D, PRE_QUAD))):
        Ds, rows = world(D, rv), []
        for mine, qv in (("wu1", "wq2"), ("u1l", "q2l"), ("u1big", "q2big")):
            same = _lnA(UW.walk(Ds, mine), n).tobytes() == _lnA(Q.walk(Ds, qv), n).tobytes()      # тот же код W6-Q2 при F⁰ := F_A
            rows.append("%s = wq_walk %s (F⁰ := F_A) побитно: %s" % (mine, qv, same))
            bad += [] if same else ["[%s] %s ≠ wq_walk %s над F_A" % (name, mine, qv)]
        dbig = float(np.max(np.abs(_lnA(UW.walk(Ds, "u1big"), n) - _lnA(UW.walk(Ds, "u1l"), n))))
        rows.append("λ_Q = 1e12 → u1l: %.2e" % dbig)
        bad += [] if dbig <= TOL_BIG else ["[%s] u1big к u1l %.2e > %.0e" % (name, dbig, TOL_BIG)]
        U, ok_c = Ds["rv"] / Ds["F0"], True
        for a, b, r in UW.walk(Ds, "wu1c"):
            if r["lnA"] is not None:
                T = RL.pool_of("CK", None, Ds["x"], a)
                T = T[~Ds["masks"]["main"][T]]
                okR = ~Ds["masks"]["main"][a:b]
                ok_c &= r["lnA"][okR].tobytes() == np.full(int(okR.sum()), np.log(np.mean(U[T]))).tobytes() and not r["lnA"][~okR].any()
        rows.append("U1c = ln mean_T U побитно: %s" % ok_c)
        bad += [] if ok_c else ["[%s] U1c ≠ ln mean_T U" % name]
        q2 = Q.walk(rck_view(Ds), "wq2")
        u1 = UW.walk(Ds, "wu1")
        a0 = next(i for i, (_, _, r) in enumerate(u1) if r["active"])
        first = u1[a0][2]["lnA"].tobytes() == q2[a0][2]["lnA"].tobytes()
        later = float(np.max(np.abs(u1[a0 + 12][2]["lnA"] - q2[a0 + 12][2]["lnA"])))
        rows.append("месяц %s (пул — только даты F_A = S-RCK): ln A U1 = ln A W6-Q2 побитно: %s; через 12 месяцев max |Δ| = %.3e" % (pd.Timestamp(Ds["d"][u1[a0][0]]).date(), first, later))
        bad += [] if first and later > 0 else ["[%s] первый месяц U1 ≠ W6-Q2 или позже совпадает (переобучение не действует)" % name]
        lin = 0.0       # DIFF.md разд. 1: b(ε_A) = b(ε_R) − b(δ) — гребень линеен по цели (те же T, X, Λ)
        for a, b, r in u1:
            if r["active"]:
                T = RL.pool_of("CK", None, Ds["x"], a)
                T = T[~Ds["masks"]["main"][T]]
                QT = UW.W.design(*UW.M.std(Ds["Z"]["main"][T], Ds["Z"]["main"][T[:1]]), "scale")[0]
                L = UW.QM.lam_vec(*UW.LAM, QT.shape[1])
                bA = UW.QM.fit_ln(QT, np.log(Ds["rv"][T] / Ds["F0"][T]), L)
                bR, bd = UW.QM.fit_ln(QT, np.log(Ds["rv"][T] / Ds["FR"][T]), L), UW.QM.fit_ln(QT, np.log(Ds["F0"][T] / Ds["FR"][T]), L)
                lin = max(lin, float(np.max(np.abs(bA - (bR - bd)))), float(np.max(np.abs(bA - r["p"][:7]))))
        rows.append("b(ε_A) = b(ε_R) − b(δ) и = параметрам прохода, max |Δ| по месяцам %.1e" % lin)
        bad += [] if lin <= 1e-10 else ["[%s] тождество гребня b(ε_A) = b(ε_R) − b(δ): %.2e" % (name, lin)]
        ft = _run(Ds, "wu1t")["F"].to_numpy()
        tr = ft.tobytes() == (Ds["F0"] * np.exp(Ds["lnT"])).tobytes()
        rows.append("U1t = F_A·exp(ln A W6-Q2 этого мира) побитно: %s" % tr)
        bad += [] if tr else ["[%s] U1t ≠ F_A·exp(ln A_Q2)" % name]
        print("nest [%s]: %s" % (name, "; ".join(rows)))
    Dn = world(D, KS.null(D, PRE_NULL))
    Dr = KS.with_rv(rck_view(D), KS.null(rck_view(D), PRE_NULL))      # тот же ε над S-RCK
    cu, _, _ = _cost(Dn, _run(Dn, "wu1"))
    cq, _, _ = _cost(Dr, Q.assemble(Dr, "wq2", Q.walk(Dr, "wq2")))
    print("nest: нуль-мир — цена W8-U1 к F_A %.6f %% = цена W6-Q2 к S-RCK %.6f %% при том же ε (|Δ| %.1e; U = e^ε не зависит от опоры — B8 U1 по закону = B8 Q2)" % (cu, cq, abs(cu - cq)))
    bad += [] if abs(cu - cq) <= 1e-8 else ["нуль-мир: цена U1 ≠ цене Q2 при том же ε (%.2e)" % abs(cu - cq)]
    Dq = world(D, S.quadw(D, PRE_QUAD))
    for v, l_, Dw in (("wu1", "u1l", Dq), ("wu1", "wu1t", Dn)):
        diff = float(np.max(np.abs(np.log(_run(Dw, v)["F"].to_numpy() / _run(Dw, l_)["F"].to_numpy()))))
        print("nest: нетавтологичность — max |ln F(%s)/F(%s)| = %.3f (> %.2f)" % (v, l_, diff, TAUT))
        bad += [] if diff > TAUT else ["%s ≈ %s — вложение слепо" % (v, l_)]
    return bad


def k_pit() -> list:
    D, bad = _D(), []
    Ds = world(D, S.quadw(D, PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in UW.VARS}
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
        C["lnT"] = UW.trans_ln(rck_view(C))
        ok = True
        for v in UW.VARS:
            if _run(C, v)["F"].to_numpy()[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                ok = False
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV", "rv"), ("F_A", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = _run(C2, "wu1")["F"].to_numpy()[a: i + 1].tobytes() != base["wu1"][a: i + 1].tobytes()
        print("pit: d* = %s — 4 ряда ≤ d* побитно при порче будущих RV, F_A, S-RCK, z: %s; пара пула t⁺ = %s: порча RV меняет U1 %s, порча F_A меняет U1 %s, порча S-RCK меняет U1 %s (ожидается False)"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["RV"], seen["F_A"], seen["S-RCK"]))
        bad += [] if seen["RV"] and seen["F_A"] else ["проверка PIT слепа (порча пары пула не меняет U1) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["U1 зависит от S-RCK пары пула — ошибки не относительно F_A (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in ("wu1", "wu1c", "wu1e"):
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
    df = _run(world(D, KS.null(D, PRE_NULL)), "wu1e")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v, m = UW.spec("wu1e"), UW.spec("wu1")
    rest = all(v[k] == m[k] for k in ("fit", "quad", "lam"))
    print("shift: источник W8-U1e = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; вход z = Z[\"shift\"] (как K1e, Q1e): %s; маска = K1e (%d строк): %s; подгонка, матрица, λ = W8-U1: %s"
          % (exact, lag.min(), lag.max(), v["z"] == WK.VARS["wk1e"]["z"], int(D["masks"]["shift"].sum()), same_mask, rest))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and v["z"] == WK.VARS["wk1e"]["z"] and rest else ["маска, вход или подгонка W8-U1e ≠ K1e / W8-U1"])


def k_scan() -> list:
    if "W8" not in GU.WAVE_TEAMS or "U" not in GU.WAVE_TEAMS["W8"]:
        print("scan: команда U не подключена в WAVE_TEAMS (раздел I пакета, инженер) — скан не проверяет пути W8/U")
        return ["W8/U нет в WAVE_TEAMS — подключение волны не выполнено"]
    b = GU.team_scan("U")
    print("scan: w1_guard.team_scan(U): %s" % (b or "пусто"))
    return b


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def syn(cfg: dict) -> tuple:
    """-> (bad, res): A-B8, A-B8w (W8-U1), A-NZ, A-OR, A-FORM, A-F; справочно — U1t, U1c, U1e."""
    D, bad, res = _D(), [], {}
    cost = {v: [] for v in UW.VARS}
    for sd in cfg["null"]:
        Ds = world(D, KS.null(D, sd))
        for v in UW.VARS:
            c, fin, _ = _cost(Ds, _run(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    c = np.array(cost["wu1"])
    nb = min(N_B8, len(c))
    g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
    r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)), sd5=float(c.std(ddof=1) / np.sqrt(nb)),
             groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c],
             ref_mean={UW.VARS[v]["id"]: float(np.mean(cost[v])) for v in UW.VARS if v != "wu1"})
    res["null_U1"] = r
    print("A-B8 W8-U1: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f, sd среднего 5 %.3f; групп по 5 с B8 > %.2f: %d из %d [min %.3f; max %.3f]"
          % (cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
    print("справочно, нуль-мир над F_A (средняя цена к F_A по %d): %s" % (len(c), {k: round(x, 3) for k, x in r["ref_mean"].items()}))
    bad += [] if r["b8"] <= B8_MAX else ["A-B8 W8-U1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
    bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W8-U1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    vs = ("wu1", "u1l", "wu1t", "wu1c")
    qs, q0, qo, cor = {v: [] for v in vs}, [], [], []
    m = S.m_of(D, S.G_Q)
    for sd in cfg["quad"]:
        Ds = world(D, S.quadw(D, sd))
        orc = S.oracle(Ds, S.G_Q)
        for v in vs:
            df = _run(Ds, v)
            _, fin, a = _cost(Ds, df)
            qs[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (квадратичный мир, seed %d)" % (v, sd)]
            if v == "wu1":
                cor.append(float(np.corrcoef(df["lnA"].to_numpy()[a], m[a])[0, 1]))
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], orc[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    mu = {v: float(np.mean(qs[v])) for v in vs}
    per = (np.array(qs["u1l"]) - np.array(qs["wu1"])) / (np.array(qs["u1l"]) - np.array(qo))
    r = dict(seeds=[cfg["quad"][0], cfg["quad"][-1]], q_FA=m0, q_orc=mo, q={UW.spec(v).get("id", v): x for v, x in mu.items()},
             share_oracle={UW.spec(v).get("id", v): (m0 - mu[v]) / (m0 - mo) for v in vs}, share_beyond=(mu["u1l"] - mu["wu1"]) / (mu["u1l"] - mo), beyond_min_seed=float(per.min()),
             corr_form=float(np.mean(cor)), corr_form_min=float(np.min(cor)), vs_FA_pct=100 * (mu["wu1"] / m0 - 1))
    res["quad"] = r
    so = r["share_oracle"]["W8-U1"]
    print("A-NZ [квадратичный мир над F_A, seeds %d…%d]: доля разрыва «u1l → оракул», закрытая квадратами, по средним %.3f (min по реализациям %.3f; ≥ %.2f); QLIKE U1 %.6f < F_A %.6f: %s; к F_A %.2f %%"
          % (r["seeds"][0], r["seeds"][1], r["share_beyond"], r["beyond_min_seed"], NZ_MIN, mu["wu1"], m0, mu["wu1"] < m0, r["vs_FA_pct"]))
    print("A-OR: доля выигрыша оракула W8-U1 %.3f (≥ %.2f); справочно — u1l %.3f, W8-U1t %.3f, W8-U1c %.3f" % (so, OR_MIN, r["share_oracle"]["u1l"], r["share_oracle"]["W8-U1t"], r["share_oracle"]["W8-U1c"]))
    print("A-FORM: corr(ln A_U1, m) на активных датах вне маски — среднее %.3f, min %.3f (≥ %.2f)" % (r["corr_form"], r["corr_form_min"], FORM_MIN))
    bad += [] if r["share_beyond"] >= NZ_MIN and mu["wu1"] < m0 else ["A-NZ: доля %.3f < %.2f или не лучше F_A" % (r["share_beyond"], NZ_MIN)]
    bad += [] if so >= OR_MIN else ["A-OR: доля оракула %.3f < %.2f" % (so, OR_MIN)]
    bad += [] if r["corr_form"] >= FORM_MIN else ["A-FORM: corr %.3f < %.2f" % (r["corr_form"], FORM_MIN)]
    return bad, res


CHECKS = dict(inputs=k_inputs, act=k_act, reg=k_reg, nest=k_nest, pit=k_pit, shift=k_shift, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск: отказ до расчёта при замке или результате; замок — до первого расчёта, не снимается; результат — `out`. `pre` — подмена набора проверок (только для `--lock-test`)."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    lock.write_text(json.dumps({"v": "wu-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    print("только чтение (sha CKPT/TRIALS реестра, rck, склада и рядов K, W6-Q, W1-A, W7-R, документов W6/Q, документов W8/U кроме ADMIT.*; выходов W8/U нет) до и после равны: %s" % ro)
    rec = {"v": "wu-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Замок и единственность на временных путях scratchpad (seeds разработки `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad = d / "ADMIT.json", d / "ADMIT.lock", []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    rec = json.loads(out.read_text(encoding="utf-8"))
    lk = json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wu-lock-1" and lk["seeds"]["null"] == [64460, 64464] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if rec["v"] == "wu-admit-1" and "null_U1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        t0, b0 = time.time(), out.exists()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт начат при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта (%.2f с): %s" % (what, time.time() - t0, e))
        bad += [] if out.exists() == b0 else ["повтор изменил наличие результата (%s)" % what]
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения в середине замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    print("lock-test: первый допуск rc %d; замок до расчёта %s" % (rc, order == [True]))
    return bad


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "lock-test", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    if mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": syn(CFG[mode])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha CKPT/TRIALS реестра, rck, склада и рядов K, W6-Q, W1-A, W7-R, документов W6/Q и W8/U кроме ADMIT.*; выходов W8/U нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
