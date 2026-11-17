"""W11-Z, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W11/Z/CARD.md`, разд. 7–9; гейты `W11/Z/GATES.md`; seeds — `W11/Z/SEEDS.md`). Образец — `wx_chk`, `wy_chk` (их код не меняется).
Только синтетика над F_A: реальные календарь, F_A (W1-A1), S-RCK и состояние склада K; RV_syn = F_A·exp(ε) (`wk_syn.null`, `ws_syn.redist`, `ws_syn.bias`, `wk_syn.scale`).
Кадр — `wz_walk.syn_frame`: rck читается колонками d, t_plus, F; реальная RV t⁺ не читается ни одной проверкой.
Внутренние проверки сверяют обёртку с **независимой** записью (свой пул, маска, z̃, X, цель по формуле, BFGS, конечная функция по формуле), а не с той же функцией (классы № 195, 196).
- `--pre` (seeds разработки 72300…72305): inputs, act, reg (черновик ролей), nest (вложения), indep (независимая реализация), level (mean_T A = 1 по независимой формуле, мутанты),
  opt (градиент, разности, расширенные старты), pit (боевой проход), shift (W11-S1cAe), scan (`w1_guard.team_scan("Z")`).
- `--smoke` — тот же код условий допуска на seeds разработки (72310…72359, 72400…72419, 72450…72459); проверка исполнимости, **не допуск**, ничего не пишет.
- `--lock-test` — замок и единственность допуска на временных путях scratchpad `w11/z/lock/` с seeds разработки; боевые `W11/Z/ADMIT.*` не трогаются.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W11/Z/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; без подключения W11 (команда Z) в таблице волн — отказ до расчёта;
  иначе замок (`"v": "wz-lock-1"`: время, seeds, sha файлов и отдельно замыкания) пишется до первого расчёта и не снимается; затем всё из `--pre` + условия допуска на seeds 59000…; результат — `ADMIT.json`.
Условия допуска (все обязательны):
  A-B8: средняя цена ряда к F_A на активных датах вне маски по 5 реализациям нуля (59000…59004) ≤ 0,50 % — для W11-S1cA и W11-S1cAe;
  A-B8w: то же среднее по 50 (59000…59049) ≤ 0,50 %; разброс — цены по seed, sd, sd среднего 5, 10 групп по 5, реализаций из первых 5 > 0,50 % — только печать и файл;
  A-NZ: мир перераспределения над F_A (59100…59119): доля выигрыша оракула W11-S1cA ≥ 0,40 и QLIKE < QLIKE(F_A);
  A-SH: там же R²_shape ≥ 0,50 и min sd(ln A)/sd(ln A*) ≥ 0,25; A-F: F > 0 и конечен; плюс всё из `--pre`.
  Справочно (не условие): путь W9-U1n и W11-S1cAe на тех же мирах; мир постоянного смещения A (59200…59209).
Запуск: python3 -W ignore -m models_v2.s18.wz_chk --pre | --smoke | --lock-test | --admit"""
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
from scipy.optimize import minimize  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402
from models_v2.s18 import wx_walk as XW  # noqa: E402
from models_v2.s18 import wz_walk as ZW  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W11/Z"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w11/z")
B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25
TOL_SAME, TOL_PROP, TOL_IND, TOL_J, TOL_MUT, TAUT, TOL_GRAD, TOL_FD = 1e-12, 1e-12, 1e-7, 1e-12, 1e-6, 1e-8, 1e-10, 1e-6
PRE_NULL, PRE_RED, PRE_PIT, PRE_BIAS, PRE_START, PRE_SCALE = ZW.PRE_NULL, ZW.PRE_RED, 72302, 72303, 72304, 72305
CFG = {
    "admit": dict(null=tuple(range(59000, 59050)), red=tuple(range(59100, 59120)), bias=tuple(range(59200, 59210))),
    "smoke": dict(null=tuple(range(72310, 72360)), red=tuple(range(72400, 72420)), bias=tuple(range(72450, 72460))),
    "lock": dict(null=tuple(range(72460, 72465)), red=tuple(range(72470, 72472)), bias=tuple(range(72480, 72482))),
}
N_B8 = 5
ACT0, N_ACT, N_EQ, N_NE, N_SHIFT_MASK = "2020-08-03", 75, 649, 1549, 22
ROWS = ("wz1", "wz1e")
ROLES = {"W11-S1cA": ("main", None, None), "W11-S1cAe": ("abl", "retrain", None)}      # abl · retrain — метка грамматики оценщика (прецедент W9-U1ne), по смыслу контроль сдвига
LAM = QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7)
FILES_FIX = ["models_v2/s18/%s.py" % m for m in ("wz_walk", "wz_chk")] + \
            ["docs/otchety/harj_struct/W11/Z/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
WAVE_NOTE = " (W11 не подключена в таблице волн — под временной строкой \"W11\": \"Z\" только в этом процессе; `--admit` требует подключения)"
_C = {}


def _D() -> dict:
    """Реальные календарь, F_A (F0), S-RCK (FR) и состояние; поле rv — NaN; rck прочитан без колонки rv (`wz_walk.syn_frame`)."""
    if "D" not in _C:
        _C["D"] = ZW.syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    ds = [WK.OUT, UW.Q2_PATH.parent, UW.A_PATH.parent, UW.OUT, SW.OUT, XW.OUT, ZW.OUT] + [WKD.ROOT / "docs/otchety/harj_struct" / w for w in ("W8/S", "W8/U", "W9/X", "W10/Z")]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W11/Z существуют"] = str(ZW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck + W1-A1 + W6-Q2."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK, UW.A_PATH, UW.Q2_PATH)})
    return out


def connected() -> bool:
    return "W11" in GU.WAVE_TEAMS and "Z" in GU.WAVE_TEAMS["W11"]


def _with_wave(fn) -> tuple:
    """fn() под строкой W11 таблицы волн: подключена — как есть; нет — временная строка в этом процессе (файл таблицы не меняется), затем восстановление."""
    if connected():
        return fn(), ""
    tabs = (RW2.WAVE_TEAMS, GU.WAVE_TEAMS)
    RW2.WAVE_TEAMS, GU.WAVE_TEAMS = dict(tabs[0], W11="Z"), dict(tabs[1], W11="Z")
    try:
        return fn(), WAVE_NOTE
    finally:
        RW2.WAVE_TEAMS, GU.WAVE_TEAMS = tabs


def _run(D: dict, var: str, pool=None) -> pd.DataFrame:
    return ZW.assemble(D, var, ZW.walk(D, var, pool))


def _u1n(D: dict) -> pd.DataFrame:
    """Путь W9-U1n того же мира: b̂ = `wu_walk.walk(wu1)`, нормировка `wx_walk.walk(wx1n)`."""
    return XW.assemble(D, "wx1n", XW.walk(D, "wx1n"))


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def _worlds(D: dict) -> tuple:
    return (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("перераспределение %d" % PRE_RED, KS.with_rv(D, SS.redist(D, PRE_RED))),
            ("смещение %d" % PRE_BIAS, KS.with_rv(D, SS.bias(D, PRE_BIAS))), ("масштаб %d" % PRE_SCALE, KS.with_rv(D, KS.scale(D, PRE_SCALE))))


# ---------- независимая запись (без `ws_*`, `wk_model`, `wp_walk`, `r_loss`, `x1_ya_walk`) ----------
def _i_months(d: np.ndarray) -> list:
    ym = pd.DatetimeIndex(d).year.to_numpy() * 12 + pd.DatetimeIndex(d).month.to_numpy()
    st = [0] + [i for i in range(1, len(ym)) if ym[i] != ym[i - 1]]
    return list(zip(st, st[1:] + [len(ym)]))


def _i_month(D: dict, key: str, a: int, b: int) -> dict | None:
    """Пул t⁺ ≤ D (по t⁺), маска — строки без конечного z ключа или основного z, z̃ = clip((z − μ_T)/sd_T, ±4) (ddof 1), X₁ = [z̃, z̃²/s_T] (ddof 1)."""
    tp, d = D["tp"], D["d"]
    P = np.flatnonzero(tp <= d[a])
    P = P[np.argsort(tp[P], kind="stable")]
    if len(P) < 630:
        return None
    Z = D["Z"][key]
    mk = ~np.isfinite(Z).all(1) | ~np.isfinite(D["Z"]["main"]).all(1)
    T = P[~mk[P]]
    R = np.arange(a, b)
    R = R[~mk[R]]
    mu, sd = Z[T].mean(0), Z[T].std(0, ddof=1)

    def zt(rows):
        return np.clip((Z[rows] - mu) / sd, -4.0, 4.0)
    zT, zR = zt(T), zt(R)
    s = (zT ** 2).std(0, ddof=1)
    return dict(P=P, T=T, R=R, X1T=np.hstack([zT, zT ** 2 / s]), X1R=np.hstack([zR, zR ** 2 / s]), mask=mk)


def _i_lnF(beta, X1T, X1R, lnFA_R) -> np.ndarray:
    hT, hR = X1T @ beta, X1R @ beta
    return lnFA_R + np.clip(hR, hT.min(), hT.max()) - np.log(np.mean(np.exp(hT)))


def _i_J(beta, X1, Y, FA, lam1):
    """mean_T QLIKE(Y, F_θ) + Σ λ β², F_θ = F_A e^{clip_T h}/mean_T e^{h} — постановка Ж-289 п. 5 по формуле."""
    h = X1 @ beta
    r = Y / (FA * np.exp(np.clip(h, h.min(), h.max())) / np.mean(np.exp(h)))
    return float(np.mean(r - np.log(r) - 1.0) + lam1 @ (beta * beta))


def _i_g(beta, X1, Y, FA, lam1):
    h = X1 @ beta
    p = np.exp(h - h.max())
    p = p / p.sum()
    r = Y / (FA * np.exp(h) / np.mean(np.exp(h)))
    return (X1 - p @ X1).T @ (1.0 - r) / len(Y) + 2.0 * lam1 * beta


def _i_q1(X1, U, lam):
    """Q1 по формуле: argmin mean[U e^{−θ₀−X₁θ} + θ₀ + X₁θ] + Σ λ θ², θ₀ без штрафа (выпукла), BFGS."""
    X = np.hstack([np.ones((len(U), 1)), X1])
    f = lambda t: float(np.mean(U * np.exp(-(X @ t)) + X @ t) + lam @ (t * t))  # noqa: E731
    g = lambda t: X.T @ (1.0 - U * np.exp(-(X @ t))) / len(U) + 2.0 * lam * t  # noqa: E731
    t0 = np.r_[np.log(np.mean(U)), np.zeros(X1.shape[1])]
    return minimize(f, t0, jac=g, method="BFGS", options=dict(gtol=1e-12, maxiter=20000)).x


def _i_walk(D: dict, var: str, lam=LAM, base="F0", rule="joint") -> tuple:
    """Независимый проход: (ln F по всем датам, {a: β}, {a: J}). rule="joint" — постановка Б (старты Q1, 0; минимум J); мутанты: lam, base="FR" (основа S-RCK), rule="post" (наклоны Q1 + нормировка)."""
    key = ZW.spec(var)["z"]
    FA, Y = D[base], D["rv"]
    lnF, betas, Js = np.log(FA).copy(), {}, {}
    for a, b in _i_months(D["d"]):
        m = _i_month(D, key, a, b)
        if m is None:
            continue
        T = m["T"]
        q1 = _i_q1(m["X1T"], Y[T] / FA[T], lam)[1:]
        if rule == "post":
            beta = q1
        else:
            sols = [minimize(_i_J, b0, args=(m["X1T"], Y[T], FA[T], lam[1:]), jac=_i_g, method="BFGS", options=dict(gtol=1e-12, maxiter=20000)) for b0 in (q1, np.zeros(6))]
            k = 1 if sols[1].fun < sols[0].fun - 1e-12 else 0
            beta = sols[k].x
        betas[a], Js[a] = beta, _i_J(beta, m["X1T"], Y[T], FA[T], lam[1:])
        if len(m["R"]):
            lnF[m["R"]] = _i_lnF(beta, m["X1T"], m["X1R"], np.log(FA[m["R"]]))
    return lnF, betas, Js


# ---------- шаги `--pre` ----------
def k_inputs() -> list:
    D, bad = _D(), []
    bad += [] if WFD.sha_file(WFD.RCK) == WFD.RCK_SHA else ["sha256 rck ≠ зафиксированному"]
    eq = D["F0"] == D["FR"]
    d0 = np.datetime64(ACT0)
    eq_ok = int(eq.sum()) == N_EQ and int((~eq).sum()) == N_NE and bool(eq[D["d"] < d0].all()) and not bool(eq[D["d"] >= d0].any())
    bad += [] if eq_ok else ["F_A = S-RCK: %d дат, ≠ %d (ожидается %d до %s и %d после)" % (eq.sum(), (~eq).sum(), N_EQ, ACT0, N_NE)]
    st = WKD.load(WKD.OUT)
    bad += [] if st["meta"]["v"] == WKD.VERSION else ["склад K не wk-1"]
    nan_rv = bool(np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all())
    bad += [] if nan_rv else ["в кадре проверок есть значения rv"]
    print("inputs: rck %s… (колонки %s, без rv); W1-A1 %s…, W6-Q2 %s… (`wu_walk.load_base`: sha, даты, F_A > 0, refit_R); склад K %s… (v %s); n = %d; F_A = S-RCK побитно на %d датах (все < %s), ≠ на %d: %s; rv кадра — NaN: %s"
          % (WFD.RCK_SHA[:12], ZW.RCK_COLS, UW.A_SHA[:12], UW.Q2_SHA[:12], _sha(WKD.OUT)[:12], st["meta"]["v"], len(D["d"]), eq.sum(), ACT0, (~eq).sum(), eq_ok, nan_rv))
    return bad


def k_act() -> list:
    D = _D()
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    ind = [a for a, b in _i_months(D["d"]) if _i_month(D, "main", a, b) is not None]
    first = str(pd.Timestamp(D["d"][act[0]]).date())
    print("act: активных месяцев %d, первый %s (ожидается %d, %s); независимый счёт пула t⁺ ≤ D: те же месяцы %s" % (len(act), first, N_ACT, ACT0, act == ind))
    return [] if (len(act), first) == (N_ACT, ACT0) and act == ind else ["включение ≠ %d месяцев с %s или ≠ независимому счёту" % (N_ACT, ACT0)]


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    rows = r.get("rows", [])
    got = [(x.get("id"), x.get("role", "main"), x.get("kind"), x.get("vs")) for x in rows]
    want = [(ZW.VARS[k]["id"], *ROLES[ZW.VARS[k]["id"]]) for k in ZW.VARS]
    miss = [x for x in rows if not all(isinstance(x.get(f), str) and x.get(f) for f in ("id", "name", "formula", "params", "status"))]
    card = r.get("card_sha256") == _sha(OUTD / "CARD.md")

    def parse():
        try:
            RW2.rows_roles(r, _sha(p), "Z")       # тот же разбор строк, что у регистратора волн ≥ W4 (только чтение)
            return ""
        except SystemExit as e:
            return str(e)
    perr, note = _with_wave(parse)
    ok = r.get("team") == "Z" and got == want and not miss and card and not perr
    print("reg: команда %s, строк %d; (id, роль, kind, vs) = %s; поля заполнены: %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s%s"
          % (r.get("team"), len(rows), got, not miss, card, perr or "ok", note))
    return [] if ok else ["REG.json: роли %s ≠ %s, пустые поля, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, perr)]


def k_nest() -> list:
    D, bad, n = _D(), [], len(_D()["d"])
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in ROWS:
        df = _run(D, v, pool=empty)
        same = np.array_equal(df["d"].to_numpy("datetime64[ns]"), D["d"]) and df["F"].to_numpy().tobytes() == D["F0"].tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ F_A побитно" % v]
    print("nest: пустой пул (реальные входы, rv = NaN, без подгонки) → F = F_A побитно у 2 рядов: %s" % (not bad))
    try:
        ZW.walk({k: v for k, v in D.items() if k not in ("FR", "lnT")}, "wz1")
        bad.append("кадр без over_a (опора не W1-A) не отказан")
    except SystemExit:
        print("nest: кадр не `wu_walk.over_a` (нет FR, lnT) — отказ обёртки: True")
    W0 = _worlds(D)
    for name, Ds in W0[:2]:
        rows = []
        for v, src in (("wz1", "wu1"), ("wz1e", "wu1e")):
            mine, ref, pu = ZW.walk(Ds, v), SW.walk(ZW.frame_for(Ds, v), "ws1c"), UW.walk(Ds, src)
            same = all((r["p"].tobytes() == q["p"].tobytes() and r["lnA"].tobytes() == q["lnA"].tobytes()) if q["active"] else not r["active"] for (_, _, r), (_, _, q) in zip(mine, ref))
            fsame = _run(Ds, v)["F"].to_numpy().tobytes() == SW.assemble(ZW.frame_for(Ds, v), "ws1c", ref)["F"].to_numpy().tobytes()
            tx = all((r["sha"] == u["sha"] and r["nT"] == u["nT"] and r["n"] == u["n"]) if u["active"] else not r["active"] for (_, _, r), (_, _, u) in zip(mine, pu))
            rows.append("%s = ws_walk.walk(ws1c) над over_a побитно (θ, ln A, F): %s; T, X_T, X_R, n = путь %s побитно: %s" % (ZW.VARS[v]["id"], same and fsame, UW.VARS[src]["id"], tx))
            bad += [] if same and fsame and tx else ["[%s] %s: вложение в ws1c или T/X пути %s нарушено" % (name, v, src)]
        print("nest [%s]: %s" % (name, "; ".join(rows)))
    worst = 0.0
    for c in (1.0, 1.3, 0.7):
        Dc = KS.with_rv(D, c * D["F0"])
        for v in ROWS:
            worst = max(worst, float(np.max(np.abs(np.log(_run(Dc, v)["F"].to_numpy()) - np.log(D["F0"])))))
    print("nest: мир без сигнала формы U ≡ c (c = 1; 1,3; 0,7) → F = F_A у 2 рядов: max |ln F − ln F_A| = %.1e (≤ %.0e; уровень по U не оценивается, k_T не применяется; мутант «k_T» дал бы |ln c| ≥ 0,26)" % (worst, TOL_SAME))
    bad += [] if worst <= TOL_SAME else ["U ≡ c: F ≠ F_A (%.1e)" % worst]
    _, Dq = W0[1]
    za, zr = ZW.walk(Dq, "wz1"), SW.walk(dict(Dq, F0=Dq["FR"]), "ws1c")      # тот же RV-мир, опора S-RCK: путь W8-S1c
    a0 = next(i for i, (_, _, r) in enumerate(za) if r["active"])
    first = za[a0][2]["lnA"].tobytes() == zr[a0][2]["lnA"].tobytes() and za[a0][2]["p"].tobytes() == zr[a0][2]["p"].tobytes()
    later = float(np.max(np.abs(za[a0 + 12][2]["lnA"] - zr[a0 + 12][2]["lnA"])))
    print("nest [%s]: месяц %s (пул — только даты F_A = S-RCK): θ и ln A W11-S1cA = W8-S1c-пути побитно: %s; через 12 месяцев max |Δ ln A| = %.3e (> 0: основа действует)"
          % (W0[1][0], pd.Timestamp(Dq["d"][za[a0][0]]).date(), first, later))
    bad += [] if first and later > 0 else ["первый месяц S1cA ≠ S1c или позже совпадает"]
    for name, Ds in (W0[1], W0[3]):
        pa, pu = ZW.walk(Ds, "wz1"), UW.walk(Ds, "wu1")
        la, lu, ln1 = _lnA(pa, n), _lnA(XW.walk(Ds, "wx1n", src=pu), n), _lnA(SW.walk(Ds, "ws1n"), n)
        db = [float(np.max(np.abs(r["p"][1:7] - u["p"][1:7]))) for (_, _, r), (_, _, u) in zip(pa, pu) if r["active"]]
        t1, t2 = float(np.max(np.abs(la - lu))), float(np.max(np.abs(la - ln1)))
        print("nest [%s]: нетавтологичность — max |ln A(S1cA) − ln A(U1n)| = %.4f, |ln A(S1cA) − ln A(S1n над A)| = %.4f (> %.0e); коэффициенты |β̂ − b̂₁…₆(U1)| по месяцам: медиана %.4f, max %.4f"
              % (name, t1, t2, TAUT, float(np.median(db)), float(np.max(db))))
        bad += [] if min(t1, t2) > TAUT else ["[%s] S1cA совпадает с U1n или S1n — проверка слепа" % name]
    return bad


def k_indep() -> list:
    """Обёртка против независимой записи постановки (пул, маска, z̃, X, цель по формуле, BFGS, конечная функция по формуле): ln F всех дат ≤ 1e-7, β ≤ 1e-7, J обёртки ≤ J независимого + 1e-12.
    Мутанты независимой записи (λ ×2, основа S-RCK, нормировка после Q1) обязаны отличаться от обёртки > 1e-6 — сверка не слепа."""
    D, bad = _D(), []
    W0 = _worlds(D)
    for name, Ds, v in ((W0[1][0], W0[1][1], "wz1"), (W0[3][0], W0[3][1], "wz1"), (W0[1][0], W0[1][1], "wz1e")):
        parts = ZW.walk(Ds, v)
        lnW = np.log(_run(Ds, v)["F"].to_numpy())
        lnI, betas, Js = _i_walk(Ds, v)
        key = ZW.spec(v)["z"]
        db, dj = 0.0, -np.inf
        for a, b, r in parts:
            if not r["active"]:
                continue
            m = _i_month(Ds, key, a, b)
            T = m["T"]
            db = max(db, float(np.max(np.abs(r["p"][1:7] - betas[a]))))
            dj = max(dj, _i_J(r["p"][1:7], m["X1T"], Ds["rv"][T], Ds["F0"][T], LAM[1:]) - Js[a])
        dF = float(np.max(np.abs(lnW - lnI)))
        same_act = sorted(a for a, _, r in parts if r["active"]) == sorted(betas)
        ok = dF <= TOL_IND and db <= TOL_IND and dj <= TOL_J and same_act
        print("indep [%s] %s: месяцы = независимые %s; max |Δ ln F| (2198 дат) %.2e, max |Δβ| %.2e, max (J обёртки − J незав.) %.1e (≤ %.0e / %.0e / %.0e): %s"
              % (name, ZW.VARS[v]["id"], same_act, dF, db, dj, TOL_IND, TOL_IND, TOL_J, ok))
        bad += [] if ok else ["[%s] %s: обёртка ≠ независимой записи" % (name, v)]
    _, Dq = W0[1]
    lnW = np.log(_run(Dq, "wz1")["F"].to_numpy())
    muts = {"λ ×2": dict(lam=2.0 * LAM), "основа S-RCK": dict(base="FR"), "нормировка после Q1 (S1n)": dict(rule="post")}
    det = {k: float(np.max(np.abs(_i_walk(Dq, "wz1", **kw)[0] - lnW))) for k, kw in muts.items()}
    print("indep: мутанты независимой записи — max |Δ ln F| против обёртки: %s (каждый обязан > %.0e)" % ({k: "%.2e" % x for k, x in det.items()}, TOL_MUT))
    return bad + ["мутант «%s» не отличим (%.1e)" % (k, x) for k, x in det.items() if not x > TOL_MUT]


def k_level() -> list:
    """mean_T A = 1 на каждом активном месяце по независимой формуле (ln A_T = h − ln mean_T e^{h}, h из β̂ и собственных X); ln A_R обёртки = независимой формуле ≤ 1e-12; мутанты (а) и «k_T применён»."""
    D, bad = _D(), []
    for name, Ds in _worlds(D)[:3]:
        for v in ROWS:
            parts = ZW.walk(Ds, v)
            b = SW._prop_bad(ZW.frame_for(Ds, v), parts)
            key, wp, wr = ZW.spec(v)["z"], 0.0, 0.0
            for a, bb, r in parts:
                if not r["active"]:
                    continue
                m = _i_month(Ds, key, a, bb)
                hT = m["X1T"] @ r["p"][1:7]
                wp = max(wp, abs(float(np.mean(np.exp(hT - np.log(np.mean(np.exp(hT)))))) - 1.0))
                if len(m["R"]):
                    own = _i_lnF(r["p"][1:7], m["X1T"], m["X1R"], np.zeros(len(m["R"])))
                    wr = max(wr, float(np.max(np.abs(r["lnA"][m["R"] - a] - own))))
            ok = not b and wp <= TOL_PROP and wr <= TOL_SAME
            bad += [] if ok else ["[%s] %s: свойство (%s) или ln A ≠ независимой формуле (%.1e, %.1e)" % (name, v, b[:2], wp, wr)]
            print("level [%s] %s; независимо: max |mean_T A − 1| %.1e, max |ln A_R − формула| %.1e" % (name, SW._summary(ZW.VARS[v]["id"], SW.levels(ZW.frame_for(Ds, v), parts)), wp, wr))
    _, Dr = _worlds(D)[1]
    U = Dr["rv"] / Dr["F0"]
    mut_a, mut_k = [], []
    for a, b, r in ZW.walk(Dr, "wz1"):
        if not r["active"]:
            continue
        m = _i_month(Dr, "main", a, b)
        hT = m["X1T"] @ r["p"][1:7]
        hc = hT - hT.mean()
        mut_a.append(abs(float(np.mean(np.exp(np.clip(hc, hc.min(), hc.max())))) - 1.0))
        kT = float(np.log(np.mean(U[m["T"]] * np.exp(-hT))))
        mut_k.append(abs(float(np.mean(np.exp(kT + hT))) - 1.0))
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» — %.2e (оба обязаны > %.0e)" % (max(mut_a), max(mut_k), TOL_MUT))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def k_opt() -> list:
    """Численная оптимизация (мир перераспределения и масштаба, W11-S1cA): max |∇| в решении по независимой формуле ≤ 1e-10; ∇ и гессиан `obj_c` = разностям J по формуле;
    расширенные старты (наклоны Q1, 0, наклоны U1, 5 случайных N(0; 0,3²), seed 72304) не находят цели ниже выбранной (> 1e-12)."""
    D, bad = _D(), []
    rng = np.random.default_rng(PRE_START)
    W0 = _worlds(D)
    for name, Ds in (W0[1], W0[3]):
        U, lam1 = Ds["rv"] / Ds["F0"], LAM[1:]
        gmax, eg, eh, better, spread, starts = 0.0, 0.0, 0.0, -np.inf, 0.0, [0, 0]
        for a, b, r in ZW.walk(Ds, "wz1"):
            if not r["active"]:
                continue
            m = _i_month(Ds, "main", a, b)
            T, X1, beta = m["T"], m["X1T"], r["p"][1:7]
            Y, FA = Ds["rv"][T], Ds["F0"][T]
            gmax = max(gmax, float(np.max(np.abs(_i_g(beta, X1, Y, FA, lam1)))))
            _, g, H = SM.obj_c(beta, X1, U[T], lam1)
            I = np.eye(6) * TOL_FD
            gn = np.array([(_i_J(beta + I[j], X1, Y, FA, lam1) - _i_J(beta - I[j], X1, Y, FA, lam1)) / (2 * TOL_FD) for j in range(6)])
            Hn = np.array([(_i_g(beta + I[j], X1, Y, FA, lam1) - _i_g(beta - I[j], X1, Y, FA, lam1)) / (2 * TOL_FD) for j in range(6)])
            eg, eh = max(eg, float(np.max(np.abs(gn - g)))), max(eh, float(np.max(np.abs(Hn - H))))
            X = np.hstack([np.ones((len(T), 1)), X1])
            st = [QM.fit_point(X, U[T], LAM)[1:], np.zeros(6), QM.fit_ln(X, np.log(U[T]), LAM)[1:]] + [rng.normal(0.0, 0.3, 6) for _ in range(5)]
            _, info = SM.fit_c(X1, U[T], lam1, starts=st)
            fsel = r["fit"]["f"][r["fit"]["start"]]
            better = max(better, fsel - min(info["f"]))
            spread = max(spread, info["spread"])
            starts[r["fit"]["start"]] += 1
        ok = gmax <= TOL_GRAD and eg <= TOL_FD and eh <= TOL_FD and better <= TOL_J
        print("opt [%s]: max |∇J| в решении (формула) %.1e (≤ %.0e); |∇ obj_c − разности J| %.1e, |H − разности ∇| %.1e (≤ %.0e); выбран старт Q1 / 0: %d / %d; "
              "8 стартов: цель выбранного − min %.1e (≤ %.0e), max |Δβ| между стартами %.1e: %s" % (name, gmax, TOL_GRAD, eg, eh, TOL_FD, starts[0], starts[1], better, TOL_J, spread, ok))
        bad += [] if ok else ["[%s] оптимизация: градиент, производные или старты не выполнены" % name]
    return bad


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, SS.redist(D, PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in ROWS}
    rng = np.random.default_rng(PRE_PIT)
    mo = [(a, b) for a, b in _i_months(D["d"]) if _i_month(D, "main", a, b) is not None]
    cuts = (mo[10][0], mo[40][0] + 3, mo[70][1] - 1)       # d* = D (первый день месяца: пара дня D в пуле), внутри месяца, последний день месяца
    for i in cuts:
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        C["FR"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = True
        for v in ROWS:
            if _run(C, v)["F"].to_numpy()[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                ok = False
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(x for x, _ in mo if x <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV", "rv"), ("F_A", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = _run(C2, "wz1")["F"].to_numpy()[a: i + 1].tobytes() != base["wz1"][a: i + 1].tobytes()
        print("pit: d* = %s — 2 ряда ≤ d* побитно при порче будущих RV, F_A, S-RCK, z: %s; последняя пара пула t⁺ = %s (D = %s): порча RV меняет S1cA %s, F_A %s, S-RCK %s (ожидается False)"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), pd.Timestamp(D["d"][a]).date(), seen["RV"], seen["F_A"], seen["S-RCK"]))
        bad += [] if seen["RV"] and seen["F_A"] else ["проверка PIT слепа (порча пары пула не меняет S1cA) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["S1cA зависит от S-RCK пары пула (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in ROWS:
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % ZW.VARS[v]["id"])
    return bad


def k_shift() -> list:
    D, bad = _D(), []
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    df = _run(KS.with_rv(D, KS.null(D, PRE_NULL)), "wz1e")
    ms = D["masks"]["shift"]
    same_mask = bool((df["masked"].to_numpy() == ms).all()) and int(ms.sum()) == N_SHIFT_MASK
    zf = ZW.frame_for(D, "wz1e")
    keys = zf["Z"]["main"] is D["Z"]["shift"] and zf["masks"]["main"] is D["masks"]["shift"] and D["Z"]["main"] is not D["Z"]["shift"] and WK.VARS["wk1e"]["z"] == UW.VARS["wu1e"]["z"] == "shift"
    print("shift: источник x W11-S1cAe = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; маска = K1e (%d строк, ожидается %d): %s; кадр контроля — ключи Z/masks main → shift (исходный кадр не тронут), z = K1e / U1e: %s"
          % (exact, lag.min(), lag.max(), int(ms.sum()), N_SHIFT_MASK, same_mask, keys))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and keys else ["маска или вход W11-S1cAe ≠ K1e / U1e"])


def k_scan() -> list:
    b, note = _with_wave(lambda: GU.team_scan("Z"))
    print("scan: w1_guard.team_scan(Z): %s%s" % (b or "пусто", note))
    return b


# ---------- условия допуска ----------
def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _series(Ds: dict, v: str) -> pd.DataFrame:
    return _u1n(Ds) if v == "u1n" else _run(Ds, v)


def _null(cfg: dict, res: dict) -> list:
    D, bad = _D(), []
    rows = ROWS + ("u1n",)
    cost = {v: [] for v in rows}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in rows:
            c, fin, _ = _cost(Ds, _series(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), first5_over=int((c[:nb] > B8_MAX).sum()), mean_all=float(c.mean()), n_all=len(c),
                 sd=float(c.std(ddof=1)) if len(c) > 1 else float("nan"), sd5=float(c.std(ddof=1) / np.sqrt(nb)) if len(c) > 1 else float("nan"),
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        tag = "A-B8/A-B8w" if v in ROWS else "справочно"
        name = ZW.VARS[v]["id"] if v in ZW.VARS else "путь W9-U1n"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; разброс (не условие): sd %.3f, sd среднего 5 %.3f, реализаций из первых 5 > %.2f — %d; "
              "групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]" % (tag, name, cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"],
                                                                          B8_MAX, r["first5_over"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if v in ROWS:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 %s: %.3f %% > %.2f %%" % (name, r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (name, r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, gen, delta: float, res: dict) -> list:
    D, bad = _D(), []
    orc = SS.oracle(D, delta)
    lo = np.log(orc / D["F0"])
    vs = ("wz1", "u1n", "wz1e")
    q, sh, sdr, lev, q0, qo = ({v: [] for v in vs} for _ in range(6))
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, gen(D, sd))
        for v in vs:
            df = _series(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], lo[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            q0[v].append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))           # F_A и оракул — на активных строках своего ряда (у контроля маска K1e)
            qo[v].append(KS.qlike(Ds["rv"][a], orc[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
    for v in vs:
        mv, m0, mo = float(np.mean(q[v])), float(np.mean(q0[v])), float(np.mean(qo[v]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_FA=m0, q_orc=mo, q=mv, share_oracle=(m0 - mv) / (m0 - mo), r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])),
                 sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])), vs_FA_pct=100 * (mv / m0 - 1))
        res["%s_%s" % (wn, v)] = r
        cond = wn == "red" and v == "wz1"
        name = ZW.VARS[v]["id"] if v in ZW.VARS else "путь W9-U1n"
        print("%s [%s] %s: доля оракула %.3f; R²_shape %.3f (min %.3f); sd(ln A)/sd(ln A*) %.3f (min %.3f); ошибка уровня mean(ln A − ln A*) %+.4f; к F_A %.2f %%"
              % ("A-NZ/A-SH" if cond else "справочно", wn, name, r["share_oracle"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"], r["sd_ratio_min"], r["level_err"], r["vs_FA_pct"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W11-S1cA: доля %.3f < %.2f или не лучше F_A" % (r["share_oracle"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH W11-S1cA: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    return bad


def syn(cfg: dict) -> tuple:
    """-> (bad, res): условия A-B8, A-B8w (2 ряда), A-NZ, A-SH, A-F и справочный мир смещения A."""
    res = {}
    bad = _null(cfg, res) + _world(cfg, "red", SS.redist, 0.0, res) + _world(cfg, "bias", SS.bias, SS.DELTA, res)
    return bad, res


CHECKS = dict(inputs=k_inputs, act=k_act, reg=k_reg, nest=k_nest, indep=k_indep, level=k_level, opt=k_opt, pit=k_pit, shift=k_shift, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        t0 = time.time()
        b = f()
        out[k] = b
        print("%s: %s (%.0f с)" % (k, "ok" if not b else "FAIL " + "; ".join(b), time.time() - t0), flush=True)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск: отказ до расчёта при замке, результате или без подключения W11 (команда Z); замок — до первого расчёта, не снимается; результат — `out`.
    `pre` — подмена набора проверок (только для `--lock-test`)."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W11 (команда Z) не подключена в таблице волн (раздел I) — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wz-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестров, rck, склада и рядов K, W6-Q, W1-A, W8-U, W8-S, W9-X, документов W8/S, W8/U, W9/X, W10/Z и W11/Z кроме ADMIT.*; выходов W11/Z нет) до и после равны: %s" % ro)
    rec = {"v": "wz-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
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
    sep = set(lk["sha256"]) == {"files", "closure"} and all(f in lk["sha256"]["files"] for f in FILES_FIX) and "models_v2/s18/ws_model.py" in lk["sha256"]["closure"]
    bad += [] if lk["v"] == "wz-lock-1" and lk["seeds"]["null"] == [72460, 72464] and sep else ["содержимое замка (files и closure раздельно)"]
    bad += [] if rec["v"] == "wz-admit-1" and "null_wz1" in rec["result"] and "null_wz1e" in rec["result"] and "red_wz1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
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
    lock3, out3 = d / "ADMIT3.lock", d / "ADMIT3.json"
    if not connected():
        try:
            admit(CFG["lock"], out3, lock3)
            bad.append("допуск без подключения W11 не отказан")
        except SystemExit as e:
            print("lock-test: без подключения W11 допуск отказан до расчёта, замок не записан (%s): %s" % (not lock3.exists(), e))
        bad += [] if not lock3.exists() and not out3.exists() else ["без подключения W11 записан замок или результат"]
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые %s, %s существуют: %s" % (rc, order == [True], ADMIT.name, LOCK.name, ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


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
    print("только чтение (sha реестров, rck, склада и рядов K, W6-Q, W1-A, W8-U, W8-S, W9-X, документов W8/S, W8/U, W9/X, W10/Z и W11/Z кроме ADMIT.*; выходов W11/Z нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
