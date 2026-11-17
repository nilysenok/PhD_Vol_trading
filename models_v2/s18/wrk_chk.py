"""W12-RK, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W12/RK/CARD.md`, разд. 8–9; гейты `W12/RK/GATES.md`; seeds — `W12/RK/SEEDS.md`).
Образец — `wx_chk` (его код не меняется). Формат результата `"v": "wrk-admit-1"`, замка `"v": "wrk-lock-1"`.
Только синтетика: реальные пары (d, t⁺), разрыв цепочки и F_A (W1-A1); меры, φ и RV_syn — генератор `wrk_syn` (последовательно). Колонка rv реальных рядов не читается нигде в этом модуле.
- `--pre` (seeds разработки 75000…75013): inputs (sha, цепочка, версии складов без rv), reg (черновик ролей), kf (фильтр = независимая матричная формула), grad (градиент оптимизатора =
  автоматическому torch по независимой реализации), quad (E e^u = квадратура Гаусса — Эрмита), kt (k_T — нуль производной QLIKE), nest (вложения), pit (боевой `wrk_walk.walk`, мутанты),
  known (известный ответ), scan (`w1_guard.team_scan("RK")`).
- `--smoke` — условия допуска на seeds разработки (75100…75409); проверка исполнимости, **не допуск**, ничего не пишет.
- `--lock-test` — замок и единственность на временных путях scratchpad `w12/rk/lock/`; боевые `W12/RK/ADMIT.*` не трогаются.
- `--admit` — **один запуск после «зафиксировано»**: при `ADMIT.lock` или `ADMIT.json` — отказ до расчёта; без подключения W12/RK в таблице волн — отказ до расчёта;
  замок (время, seeds, sha файлов и замыкания) — до первого расчёта, не снимается; затем всё из `--pre` + условия на seeds 79000…79309; результат — `ADMIT.json`.
Условия допуска (обязательные; процедура W12-RK1 = main):
  A-B8 (B8-RK, сопоставимая версия): средняя по 5 реализациям нулевого мира (79000…79004) цена 100·(Q(F_main)/Q(F_A) − 1) на активных датах ≤ 0,50 %; A-B8w — то же по 50 (79000…79049);
  A-NZ: мир pos (79100…79119): (Q̄_F_A − Q̄_main)/(Q̄_F_A − Q̄_O) ≥ 0,40 и Q̄_main < Q̄_F_A (средние QLIKE по реализациям);
  A-NZm: там же доля механизма (Q̄_abl − Q̄_main)/(Q̄_Oc − Q̄_O) ≥ 0,40 (обнуление механизма — 0);
  A-SH: там же δ = ln F_main − ln F_abl против δ* = ln F_O − ln F_Oc: среднее R² = 1 − Var(δ − δ*)/Var(δ*) ≥ 0,50 и min sd(δ)/sd(δ*) ≥ 0,25;
  A-SM: мир simple (79200…79209): среднее 100·(Q(F_main)/Q(F_abl) − 1) ≤ 0,50 %; A-F: F > 0 и конечен во всех прогонах.
  Диагностика (не условие): A-JS — мир stress (79300…79309), та же статистика и печать 0,50 % для сравнения; abl и ctrl на нуле; ctrl, diag на pos; доля общего сдвига мер, принятая в состояние, в дни скачка (k_common); группы по 5, sd.
Запуск: python3 -W ignore -m models_v2.s18.wrk_chk --pre | --smoke | --lock-test | --admit [--jobs N]"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import rr_data as RR  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wrk_model as KM  # noqa: E402
from models_v2.s18 import wrk_syn as KS  # noqa: E402
from models_v2.s18 import wrk_walk as WW  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W12/RK"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/rk")
B8_MAX, NZ_MIN, SH_MIN, SD_MIN, SM_MAX, JS_MAX = 0.50, 0.40, 0.50, 0.25, 0.50, 0.50
TOL_SAME, TOL_REF, TOL_GRAD, TOL_QUAD, TOL_KT = 1e-12, 1e-9, 1e-5, 1e-12, 1e-12
PRE = dict(check=75000, kf=75012, grad=75013, nest=75011, pit=75010, known=75001)
CFG = {
    "admit": dict(null=tuple(range(79000, 79050)), pos=tuple(range(79100, 79120)), simple=tuple(range(79200, 79210)), stress=tuple(range(79300, 79310))),
    "smoke": dict(null=tuple(range(75100, 75150)), pos=tuple(range(75200, 75220)), simple=tuple(range(75300, 75310)), stress=tuple(range(75400, 75410))),
    "lock": dict(null=(75500, 75501), pos=(75510,), simple=(75520,), stress=(75530,)),
}
N_B8, JOBS = 5, 4
VW = {"null": ("rk1", "rk1a"), "pos": ("rk1", "rk1a", "rk1c", "rk1d"), "simple": ("rk1", "rk1a"), "stress": ("rk1", "rk1a")}
ROLES = {"W12-RK1": "main", "W12-RK1a": "abl", "W12-RK1c": "ctrl", "W12-RK1d": "diag"}
FILES_FIX = ["models_v2/s18/%s.py" % m for m in ("wrk_model", "wrk_syn", "wrk_walk", "wrk_chk")] + \
            ["docs/otchety/harj_struct/W12/RK/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
_C = {}


def _F() -> dict:
    """Кадр синтетики: реальные пары и F_A; rv реальных рядов не читается (`wrk_walk.syn_frame`). Кэш на процесс."""
    if "F" not in _C:
        _C["F"] = WW.syn_frame()
    return _C["F"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK, UW.A_PATH, WKD.OUT, RR.PATH] + ([p for p in sorted(WW.OUT.rglob("*")) if p.is_file()] if WW.OUT.exists() else [])
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W12/RK существуют"] = str(WW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + входные файлы (rck, W1-A1, склад K, склад RR)."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(f) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WFD.RCK, UW.A_PATH, WKD.OUT, RR.PATH)})
    return out


def _act(df: pd.DataFrame) -> np.ndarray:
    return df["active"].to_numpy()


# ---------- --pre ----------

def k_inputs() -> list:
    F, bad = _F(), []
    br = np.flatnonzero(F["brk"])
    chain = len(br) == 2 and br[0] == 0 and str(pd.Timestamp(F["d"][br[1]]).date()) == "2022-04-29"
    dates, z2, md = WW.z2_store()
    phi = WW.phi_of(dates, z2, F["tp"])
    rrv = RR.read_meta(RR.PATH).get("v")
    pos = WW.months(F)
    act = [a for a, _ in pos if len(RL.pool_of("CK", None, F["x"], a)) >= RW.MIN_POOL]
    first = str(pd.Timestamp(F["d"][act[0]]).date())
    print("inputs: rck %s… и списки дат = пакету (syn_frame); W1-A1 %s…; пар %d; разрывов цепочки (кроме первой пары) %d, на %s; склад K v %s; склад RR v %s; φ конечен на 2198 t⁺: %s; "
          "активных месяцев %d с %s (rv не читается)" % (WFD.RCK_SHA[:12], UW.A_SHA[:12], len(F["d"]), len(br) - 1, [str(pd.Timestamp(F["d"][i]).date()) for i in br[1:]],
                                                          md["v"], rrv, bool(np.isfinite(phi).all()), len(act), first))
    bad += [] if chain else ["цепочка пар: ожидается один разрыв на 2022-04-29"]
    bad += [] if rrv == RR.VERSION and md["v"] == WKD.VERSION else ["версии складов"]
    return bad + ([] if (len(act), first) == (75, "2020-08-03") else ["включение ≠ 75 месяцев с 2020-08-03"])


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    rows = r.get("rows", [])
    got = [(x.get("id"), x.get("role", "main")) for x in rows]
    want = [(WW.VARS[k]["id"], ROLES[WW.VARS[k]["id"]]) for k in WW.VARS]
    miss = [x for x in rows if not all(isinstance(x.get(f), str) and x.get(f) for f in ("id", "name", "formula", "params", "status"))]
    card = r.get("card_sha256") == _sha(OUTD / "CARD.md")
    try:
        RW2.rows_roles(r, _sha(p), WW.TEAM)      # тот же разбор, что у регистратора волн (только чтение)
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == WW.TEAM and sorted(got) == sorted(want) and not miss and card and not parse
    print("reg: команда %s, строк %d; (id, роль) = %s; поля заполнены: %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), len(rows), got, not miss, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, пустые поля, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, parse)]


def _month_data(Ds: dict, mi: int) -> tuple:
    a, b = WW.months(Ds)[mi]
    P = np.asarray(RL.pool_of("CK", None, Ds["x"], a), int)
    Dm = dict(f=Ds["f"][:b], y1=Ds["y1"][:b], y2=Ds["y2"][:b], brk=Ds["brk"][:b], phit=KM.std_phi(Ds["phi"][:b], P))
    return a, b, P, Dm


def kf_ref(k: int, Dm: dict, e: dict, L: tuple, n: int, nlik: int) -> tuple:
    """Независимая матричная формула фильтра Калмана (np.linalg): H = [1, b2]ᵀ, R = L Lᵀ, S = H P Hᵀ + R, K = P Hᵀ S⁻¹. -> (nll, mp, Pp)."""
    mp, Pp = np.empty(n), np.empty(n)
    m = P = s = 0.0
    nll = 0.0
    H = np.array([[1.0], [e["b2"]]])[:k]
    for i in range(n):
        m0, P0 = (e["c"], e["q"]) if (i == 0 or Dm["brk"][i]) else (e["c"] + e["al"] * m + e["ga"] * s, e["al"] ** 2 * P + e["q"])
        mp[i], Pp[i] = m0, P0
        Lm = np.array([[L[0][i], 0.0], [L[1][i], L[2][i]]])[:k, :k]
        R = Lm @ Lm.T
        S = H @ H.T * P0 + R
        y = np.array([Dm["y1"][i], Dm["y2"][i]])[:k]
        mu = np.array([0.0, e["a2"]])[:k] + H[:, 0] * (Dm["f"][i] + m0)
        v = y - mu
        Si = np.linalg.inv(S)
        K = P0 * (H.T @ Si)
        m = m0 + float(K @ v)
        P = P0 - float(K @ H) * P0
        if i < nlik:
            nll += 0.5 * (np.linalg.slogdet(S)[1] + float(v @ Si @ v) + k * np.log(2 * np.pi))
        s = Dm["y1"][i] - Dm["f"][i]
    return nll, mp, Pp


def k_kf() -> list:
    Ds, bad = KS.gen(_F(), "pos", PRE["kf"]), []
    a, b, P, Dm = _month_data(Ds, 60)
    rng = np.random.default_rng(PRE["kf"])
    worst = [0.0, 0.0, 0.0]
    for k in (2, 1):
        for _ in range(3):
            th = np.array([rng.uniform(lo, hi) for lo, hi in KM.B_ECON[k]])
            e = KM.unpack_econ(th, k)
            psi = KM.psi_const(e, k)
            psi[len(e["l"]):] = rng.uniform(-0.5, 0.5, len(psi) - len(e["l"]))
            L = KM.sig_arrays(psi, Dm["phit"], k)
            if k == 2:      # независимая формула элементов Σ_i (без множителей Холецкого)
                ph, Wm = Dm["phit"], psi[3:9].reshape(3, KM.PHI_P)
                e1_, b_, e3_ = psi[0] + ph @ Wm[0], psi[1] + ph @ Wm[1], psi[2] + ph @ Wm[2]
                ref = (np.exp(2 * e1_), np.exp(e1_) * b_, b_ ** 2 + np.exp(2 * e3_))
                got = (L[0] ** 2, L[0] * L[1], L[1] ** 2 + L[2] ** 2)
                worst[2] = max(worst[2], max(float(np.max(np.abs(g - r_) / np.maximum(np.abs(r_), 1e-300))) for g, r_ in zip(got, ref)))
            else:
                worst[2] = max(worst[2], float(np.max(np.abs(L[0] ** 2 / np.exp(2 * (psi[0] + Dm["phit"] @ psi[1:3])) - 1))))
            nll, (mp, Pp, _, _) = KM._run(Dm, b, e, psi, k, len(P))
            nr, mr, pr = kf_ref(k, Dm, e, L, b, len(P))
            worst[0] = max(worst[0], abs(nll - nr) / abs(nr))
            worst[1] = max(worst[1], float(np.max(np.abs(mp - mr))), float(np.max(np.abs(Pp - pr))))
    print("kf: фильтр numba = независимая матричная формула (k = 2 и 1, 3 случайные точки θ и ψ, месяц 61, %d строк): max отн. |Δ nll| %.1e (≤ %.0e), max |Δ m⁻|, |Δ P⁻| %.1e (≤ %.0e); "
          "элементы Σ_i = независимой формуле: max отн. %.1e (≤ %.0e)" % (b, worst[0], TOL_REF, worst[1], TOL_REF, worst[2], TOL_REF))
    return bad + ([] if max(worst) <= TOL_REF else ["фильтр или Σ_i ≠ независимой формуле"])


def _nll_torch(k: int, Dm: dict, nP: int, th_e, psi, which: str):
    """torch float64 — независимая реализация параметризации (элементы Σ_i напрямую, без Холецкого) и фильтра (обращение 2×2 матрицы).
    which = "econ": NLL/nP, переменные θ_E (w = 0); which = "sig": NLL/nP + LAM_W‖w‖², переменные ψ = (l, w), основа (c, α, γ, q, a2, b2) заморожена. -> (значение, градиент)."""
    import torch
    torch.set_num_threads(1)
    T = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
    x = T(th_e if which == "econ" else psi).requires_grad_(True)
    the = x if which == "econ" else T(th_e)
    zero = torch.zeros((), dtype=torch.float64)
    if k == 2:
        c, al, ga, q, a2, b2 = the[0], the[1], the[2], torch.exp(the[3]), the[4], the[5]
    else:
        c, al, ga, q, a2, b2 = the[0], the[1], zero, torch.exp(the[2]), zero, torch.ones((), dtype=torch.float64)
    nl = 3 if k == 2 else 1
    lv = (the[6:9] if k == 2 else the[3:4]) if which == "econ" else x[:nl]
    w = torch.zeros(nl * KM.PHI_P, dtype=torch.float64) if which == "econ" else x[nl:]
    W = w.reshape(nl, KM.PHI_P)
    ph = T(Dm["phit"][:nP])
    e1v = lv[0] + ph @ W[0]
    S11 = torch.exp(2 * e1v)
    if k == 2:
        bv = lv[1] + ph @ W[1]
        S12, S22 = torch.exp(e1v) * bv, bv ** 2 + torch.exp(2 * (lv[2] + ph @ W[2]))
    f, y1, y2, brk = T(Dm["f"][:nP]), T(Dm["y1"][:nP]), T(Dm["y2"][:nP]), Dm["brk"][:nP]
    m = P = s = zero
    nll = zero
    for i in range(nP):
        m0, P0 = (c, q) if (i == 0 or brk[i]) else (c + al * m + ga * s, al * al * P + q)
        e1 = y1[i] - f[i] - m0
        if k == 1:
            S = P0 + S11[i]
            nll = nll + 0.5 * (torch.log(S) + e1 * e1 / S + np.log(2 * np.pi))
            m, P = m0 + P0 / S * e1, P0 - P0 * P0 / S
        else:
            e2 = y2[i] - a2 - b2 * (f[i] + m0)
            Hv = torch.stack([torch.ones((), dtype=torch.float64), b2])
            R = torch.stack([torch.stack([S11[i], S12[i]]), torch.stack([S12[i], S22[i]])])
            S = torch.outer(Hv, Hv) * P0 + R
            v = torch.stack([e1, e2])
            Si = torch.linalg.inv(S)
            nll = nll + 0.5 * (torch.logdet(S) + v @ Si @ v + 2 * np.log(2 * np.pi))
            Kg = P0 * (Hv @ Si)
            m, P = m0 + Kg @ v, P0 - (Kg @ Hv) * P0
        s = y1[i] - f[i]
    obj = nll / nP + (KM.LAM_W * (w ** 2).sum() if which == "sig" else 0.0)
    obj.backward()
    return float(obj.detach()), x.grad.numpy().copy()


def k_grad() -> list:
    Ds, bad = KS.gen(_F(), "pos", PRE["grad"]), []
    a, b, P, Dm = _month_data(Ds, 20)
    nP = len(P)
    rows = []
    for k in (2, 1):
        e = KM.fit_econ(Dm, nP, k)
        s = KM.fit_sig(Dm, nP, e, k)
        rng = np.random.default_rng(PRE["grad"] + k)
        for which, x0 in (("econ", e["th"]), ("sig", s["psi"])):
            x = x0 + rng.normal(0, 0.02, len(x0))          # не в оптимуме: градиент не нулевой
            fun = (lambda t: KM.nll_econ(t, Dm, nP, k)) if which == "econ" else (lambda p: KM.nll_sig(p, Dm, nP, e, k))
            v_t, g_t = _nll_torch(k, Dm, nP, x if which == "econ" else e["th"], x if which == "sig" else None, which)
            g = KM.grad_cd(fun, x)
            rel = float(np.max(np.abs(g - g_t) / np.maximum(np.abs(g_t), 1e-4)))
            dv = abs(fun(x) - v_t) / abs(v_t)
            rows.append("k %d %s: |Δ цели| отн. %.1e, max отн. |Δ градиента| %.1e" % (k, which, dv, rel))
            bad += [] if dv <= TOL_REF and rel <= TOL_GRAD else ["k %d %s: цель или градиент ≠ torch (%.1e, %.1e)" % (k, which, dv, rel)]
    print("grad: градиент оптимизатора (центральные разности, шаг %.0e) = автоматическому torch float64 по независимой реализации (месяц 21, %d пар; допуск цели %.0e, градиента %.0e): %s"
          % (KM.H_CD, nP, TOL_REF, TOL_GRAD, "; ".join(rows)))
    return bad


def k_quad() -> list:
    x, w = np.polynomial.hermite.hermgauss(80)
    worst = 0.0
    for m in (-1.0, -0.1, 0.0, 0.3):
        for P in (1e-4, 0.01, 0.1, 0.5, 2.0):
            quad = float(np.sum(w * np.exp(m + np.sqrt(2 * P) * x)) / np.sqrt(np.pi))
            worst = max(worst, abs(quad / np.exp(m + P / 2) - 1))
    print("quad: E e^u, u ~ N(m, P) — exp(m + P/2) = квадратура Гаусса — Эрмита (80 узлов) на сетке m × P (P ≤ 2): max отн. |Δ| %.1e (≤ %.0e)" % (worst, TOL_QUAD))
    return [] if worst <= TOL_QUAD else ["квадратура ≠ exp(m + P/2)"]


def k_kt() -> list:
    Ds = KS.gen(_F(), "pos", PRE["check"])
    rng = np.random.default_rng(PRE["check"])
    h = Ds["f"] + rng.normal(0, 0.2, len(Ds["f"]))
    kT = KM.k_T(h, Ds["rv"])
    der = float(np.mean(1.0 - Ds["rv"] * np.exp(-(h + kT))))           # d/dk mean[Y e^{−h−k} + h + k − ln Y − 1]
    print("kt: d/dk средней QLIKE в k_T = %.1e (≤ %.0e)" % (der, TOL_KT))
    return [] if abs(der) <= TOL_KT else ["k_T не QLIKE-оптимальна"]


def k_nest() -> list:
    F, bad = _F(), []
    Ds = KS.gen(F, "pos", PRE["nest"])
    empty = lambda a: np.array([], int)  # noqa: E731
    W0 = WW.walk(Ds, tuple(WW.VARS), pool=empty)
    same = all(WW.assemble(Ds, v, p)["F"].to_numpy().tobytes() == Ds["FA"].tobytes() for v, p in W0.items())
    print("nest: пустой пул → F = F_A побитно у %d рядов: %s" % (len(W0), same))
    bad += [] if same else ["пустой пул: F ≠ F_A"]
    W = WW.walk(Ds)
    eq_abl, d_diag, mono, nm = True, 0.0, True, 0
    for (a, b, r1), (_, _, ra), (_, _, rd) in zip(W["rk1"], W["rk1a"], W["rk1d"]):
        if not r1["active"]:
            continue
        nm += 1
        _, _, P, Dm = _month_data(Ds, [x[0] for x in WW.months(Ds)].index(a))
        e = KM.fit_econ(Dm, len(P), 2) if nm in (1, 40) else None
        if e is not None:
            fc = KM.forecast(Dm, b, e, KM.psi_const(e, 2), 2)
            lnF0 = fc["h"][a:b] + KM.k_T(fc["h"][P], Ds["rv"][P])
            eq_abl &= lnF0.tobytes() == ra["lnF"].tobytes()
            s = KM.fit_sig(Dm, len(P), e, 2)
            mono &= s["obj"] <= s["obj0"] + 1e-12
        kd = r1["lnF"] - rd["lnF"] - 0.5 * r1["Pp"]
        d_diag = max(d_diag, float(np.ptp(kd)) if len(kd) else 0.0)
    print("nest: main при w = 0, l = l_abl (ψ_const) → ln F = ln F_abl побитно (месяцы 1, 40): %s; цель Σ-подгонки ≤ цели в точке abl: %s; "
          "ln F_main − ln F_diag − ½P⁻ постоянна внутри месяца (разброс %.1e ≤ %.0e): %s" % (eq_abl, mono, d_diag, TOL_SAME, d_diag <= TOL_SAME))
    return bad + ([] if eq_abl and mono and d_diag <= TOL_SAME else ["вложение main → abl, монотонность или diag нарушены"])


def _corrupt(Ds: dict, ds, rng) -> dict:
    C = dict(Ds, y1=Ds["y1"].copy(), y2=Ds["y2"].copy(), rv=Ds["rv"].copy(), phi=Ds["phi"].copy(), f=Ds["f"].copy(), FA=Ds["FA"].copy())
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["y1"][ft] += rng.normal(0, 1.5, ft.sum())
    C["rv"][ft] = np.exp(C["y1"][ft])
    C["y2"][ft] += rng.normal(0, 1.5, ft.sum())
    C["phi"][ft] += rng.normal(0, 3.0, (ft.sum(), 2))
    C["f"][fd] += rng.normal(0, 1.0, fd.sum())
    C["FA"][fd] = np.exp(C["f"][fd])
    return C


def k_pit() -> list:
    """Порча будущего на боевом `wrk_walk.walk`: меры, φ, RV дней t⁺ > d* и F_A дней d > d* — прогнозы строк d ≤ d* побитно; пара пула меняет прогноз (не слепо);
    мутанты «закрыто + 1» (пул с парой t⁺ > D) и «стандартизация φ по всей выборке» ловятся."""
    Ds, bad = KS.gen(_F(), "pos", PRE["pit"]), []
    vs = tuple(WW.VARS)
    base = {v: WW.assemble(Ds, v, p)["F"].to_numpy() for v, p in WW.walk(Ds, vs).items()}
    rng = np.random.default_rng(PRE["pit"])
    ms = WW.months(Ds)
    act = [a for a, _ in ms if len(RL.pool_of("CK", None, Ds["x"], a)) >= RW.MIN_POOL]
    for i in (act[10] + 5, act[40], act[70] + 9):            # act[40] — d* = день переоценки D: пара t⁺ = D в пуле (урок № 194)
        ds = Ds["d"][i]
        C = _corrupt(Ds, ds, rng)
        got = {v: WW.assemble(C, v, p)["F"].to_numpy() for v, p in WW.walk(C, vs).items()}
        ok = all(got[v][: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in vs)
        a = max(x for x in act if x <= i)
        j = a - 1                                               # пара пула с t⁺ = D
        C2 = dict(Ds, y1=Ds["y1"].copy(), rv=Ds["rv"].copy())
        C2["y1"][j] += 1.0
        C2["rv"][j] = np.exp(C2["y1"][j])
        seen = WW.assemble(C2, "rk1", WW.walk(C2, ("rk1",))["rk1"])["F"].to_numpy()[a: i + 1].tobytes() != base["rk1"][a: i + 1].tobytes()
        print("pit: d* = %s — 4 ряда ≤ d* побитно при порче будущих мер, φ, RV, F_A: %s; мера пары пула t⁺ = %s меняет rk1: %s" % (pd.Timestamp(ds).date(), ok, pd.Timestamp(Ds["tp"][j]).date(), seen))
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        bad += [] if seen else ["PIT-проверка слепа: пара пула не меняет прогноз (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a) if a < len(Ds["d"]) else RL.pool_of("CK", None, Ds["x"], a)  # noqa: E731  «закрыто + 1»
    try:
        WW.walk(Ds, ("rk1",), pool=mut)
        bad.append("мутант «закрыто + 1» не отказан")
    except SystemExit as e:
        print("pit: мутант пула «закрыто + 1» отказан сторожем: %s" % e)
    orig, i = KM.std_phi, act[40] + 9
    C = _corrupt(Ds, Ds["d"][i], np.random.default_rng(PRE["pit"] + 1))
    try:                                                         # мутант: статистики φ по всем строкам до конца месяца (строки месяца прогноза — будущее для D)
        KM.std_phi = lambda phi, T: orig(phi, np.arange(len(phi)))
        m0 = WW.assemble(Ds, "rk1", WW.walk(Ds, ("rk1",))["rk1"])["F"].to_numpy()
        m1 = WW.assemble(C, "rk1", WW.walk(C, ("rk1",))["rk1"])["F"].to_numpy()
    finally:
        KM.std_phi = orig
    caught = m0[: i + 1].tobytes() != m1[: i + 1].tobytes()
    print("pit: мутант «стандартизация φ с будущими строками» — порча будущего меняет прогноз ≤ d* = %s (ловится): %s; функция восстановлена: %s"
          % (pd.Timestamp(Ds["d"][i]).date(), caught, KM.std_phi is orig))
    return bad + ([] if caught and KM.std_phi is orig else ["мутант полновыборочной стандартизации не ловится"])


def k_known() -> list:
    """Известный ответ: мир pos, полный пул последнего месяца — оценки θ_E и знак/величина w против истины (восстановление параметров; восстановление прогноза — A-SH)."""
    Ds = KS.gen(_F(), "pos", PRE["known"])
    a, b, P, Dm = _month_data(Ds, -1)
    e = KM.fit_econ(Dm, len(P), 2)
    s = KM.fit_sig(Dm, len(P), e, 2)
    w = KS.world("pos")
    Wh = s["psi"][3:9].reshape(3, KM.PHI_P)
    sdp = Ds["phi"][P].std(0, ddof=1)                    # w на φ̃ = w на φ × sd_T(φ)
    Wt = w["W"] * sdp
    rows = dict(al=(e["al"], w["al"], 0.15), ga=(e["ga"], w["ga"], 0.15), b2=(e["b2"], w["b2"], 0.05), w11=(Wh[0, 0], Wt[0, 0], 0.15), w31=(Wh[2, 0], Wt[2, 0], 0.15))
    bad = [k for k, (h, t, tol) in rows.items() if abs(h - t) > tol]
    print("known: мир pos, пул %d пар: %s" % (len(P), "; ".join("%s %.3f (истина %.3f, допуск %.2f)" % (k, h, t, tol) for k, (h, t, tol) in rows.items())))
    return ["известный ответ: %s вне допуска" % bad] if bad else []


def connected() -> bool:
    return any(WW.TEAM in tuple(t) for w, t in GU.WAVE_TEAMS.items() if w == "W12")


def k_scan() -> list:
    if connected():
        b = GU.team_scan(WW.TEAM)
        print("scan: w1_guard.team_scan(RK): %s" % (b or "пусто"))
        return b
    tab = GU.WAVE_TEAMS
    GU.WAVE_TEAMS = dict(tab, W12=(WW.TEAM,))         # только в этом процессе; файл таблицы волн не меняется
    try:
        b = GU.team_scan(WW.TEAM)
    finally:
        GU.WAVE_TEAMS = tab
    print("scan: W12/RK не подключена в таблице волн — скан под временной строкой в процессе: %s; `--admit` требует подключения" % (b or "пусто"))
    return b


CHECKS = dict(inputs=k_inputs, reg=k_reg, kf=k_kf, grad=k_grad, quad=k_quad, kt=k_kt, nest=k_nest, pit=k_pit, known=k_known, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        t0 = time.time()
        b = f()
        out[k] = b
        print("%s: %s (%.0f с)" % (k, "ok" if not b else "FAIL " + "; ".join(b), time.time() - t0), flush=True)
    return out


# ---------- синтетический допуск ----------

def _one(world: str, seed: int) -> dict:
    """Одна реализация мира: QLIKE на активных датах (средние дневных потерь) для рядов мира, оракулов (pos) и F_A; δ-статистики (pos); k_common в дни скачка (stress)."""
    F = _F()
    Ds = KS.gen(F, world, seed)
    W = WW.walk(Ds, VW[world])
    dfs = {v: WW.assemble(Ds, v, p) for v, p in W.items()}
    a = _act(dfs["rk1"])
    Y = Ds["rv"][a]
    out = dict(seed=seed, q={v: KS.qlike(Y, df["F"].to_numpy()[a]) for v, df in dfs.items()}, q_FA=KS.qlike(Y, Ds["FA"][a]),
               fin=all(bool(np.isfinite(df["F"]).all() and (df["F"] > 0).all()) for df in dfs.values()),
               not_conv=int(sum(not r["ok"] for _, _, r in W["rk1"] if r["active"])))
    if world == "pos":
        O, Oc = KS.oracle(Ds), KS.oracle(Ds, True)
        out.update(q_O=KS.qlike(Y, O[a]), q_Oc=KS.qlike(Y, Oc[a]))
        d = np.log(dfs["rk1"]["F"].to_numpy()[a]) - np.log(dfs["rk1a"]["F"].to_numpy()[a])
        dst = np.log(O[a]) - np.log(Oc[a])
        out.update(r2=1.0 - float(np.var(d - dst)) / float(np.var(dst)), sdr=float(np.std(d)) / float(np.std(dst)), sd_d=float(np.std(d)),
                   small=float(np.mean(np.abs(d) < 0.01)))
        rs = [r for _, _, r in W["rk1"] if r["active"]]
        out.update(gain=float(np.mean([r["obj0"] - (r["obj"] - r["pen"]) for r in rs])), pen=float(np.mean([r["pen"] for r in rs])),    # obj Σ-подгонки включает штраф
                   alt_start=float(np.mean([r["start"] != 0 for r in rs])), alt_estart=float(np.mean([r["estart"] != 0 for r in rs])))
    if world == "stress":
        jm = Ds["true"]["jumped"] & a
        out.update(w_jump={v: float(np.nanmean(dfs[v]["k_common"].to_numpy()[jm])) for v in ("rk1", "rk1a")},
                   w_other={v: float(np.nanmean(dfs[v]["k_common"].to_numpy()[a & ~Ds["true"]["jumped"]])) for v in ("rk1", "rk1a")}, n_jump=int(jm.sum()))
    return out


def _many(world: str, seeds, jobs: int) -> list:
    if jobs <= 1:
        return [_one(world, s) for s in seeds]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(_one, [world] * len(seeds), list(seeds)))


def syn(cfg: dict, jobs: int = JOBS) -> tuple:
    """-> (bad, res): A-B8, A-B8w, A-NZ, A-NZm, A-SH, A-SM, A-JS, A-F; справочные строки."""
    res, bad = {}, []
    R = {w: _many(w, cfg[w], jobs) for w in ("null", "pos", "simple", "stress")}
    bad += ["F не конечен или ≤ 0 (%s, seed %d)" % (w, r["seed"]) for w, rs in R.items() for r in rs if not r["fin"]]
    for v in VW["null"]:
        c = np.array([100.0 * (r["q"][v] / r["q_FA"] - 1.0) for r in R["null"]])
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        rr = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, groups_over=int((g > B8_MAX).sum()), groups=len(g),
                  group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = rr
        print("%s нуль %s: B8-RK (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 > %.2f — %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if v == "rk1" else "справочно", v, cfg["null"][0], cfg["null"][nb - 1], rr["b8"], B8_MAX, rr["n_all"], rr["mean_all"], rr["sd"], B8_MAX,
                 rr["groups_over"], rr["groups"], rr["group_min"], rr["group_max"]))
        if v == "rk1":
            bad += [] if rr["b8"] <= B8_MAX else ["A-B8: %.3f %% > %.2f %%" % (rr["b8"], B8_MAX)]
            bad += [] if rr["mean_all"] <= B8_MAX else ["A-B8w: %.3f %% > %.2f %%" % (rr["mean_all"], B8_MAX)]
    P = R["pos"]
    m = {v: float(np.mean([r["q"][v] for r in P])) for v in VW["pos"]}
    mF, mO, mOc = float(np.mean([r["q_FA"] for r in P])), float(np.mean([r["q_O"] for r in P])), float(np.mean([r["q_Oc"] for r in P]))
    sh, shm = (mF - m["rk1"]) / (mF - mO), (m["rk1a"] - m["rk1"]) / (mOc - mO)
    r2, sdr = float(np.mean([r["r2"] for r in P])), float(np.min([r["sdr"] for r in P]))
    res["pos"] = dict(q=m, q_FA=mF, q_O=mO, q_Oc=mOc, share=sh, share_mech=shm, r2=r2, r2_min=float(np.min([r["r2"] for r in P])), sd_ratio_min=sdr,
                      vs_FA_pct={v: 100 * (x / mF - 1) for v, x in m.items()}, vs_abl_pct={v: 100 * (x / m["rk1a"] - 1) for v, x in m.items()},
                      oracle_mech_pct=100 * (mO / mOc - 1), not_conv=[r["not_conv"] for r in P])
    print("A-NZ pos: доля оракула (к F_A) %.3f (≥ %.2f), Q̄_main < Q̄_F_A: %s; A-NZm: доля механизма (abl → main к O_c → O) %.3f (≥ %.2f); эффект оракула O к O_c %.3f %%"
          % (sh, NZ_MIN, m["rk1"] < mF, shm, NZ_MIN, res["pos"]["oracle_mech_pct"]))
    print("A-SH pos: R²(δ, δ*) среднее %.3f (≥ %.2f), min %.3f; min sd(δ)/sd(δ*) %.3f (≥ %.2f)" % (r2, SH_MIN, res["pos"]["r2_min"], sdr, SD_MIN))
    res["pos"].update({k: float(np.mean([r[k] for r in P])) for k in ("sd_d", "small", "gain", "pen", "alt_start", "alt_estart")})
    print("справочно pos: к F_A, %%: %s; к abl, %%: %s" % ({v: round(x, 3) for v, x in res["pos"]["vs_FA_pct"].items()}, {v: round(x, 3) for v, x in res["pos"]["vs_abl_pct"].items()}))
    print("справочно pos: sd(ln F_main − ln F_abl) %.4f; доля |δ| < 0,01 — %.3f; выигрыш средней NLL пары от w (без штрафа) %.5f при штрафе %.6f; доля месяцев с выбранным стартом ≠ 0: Σ %.3f, основа %.3f"
          % tuple(res["pos"][k] for k in ("sd_d", "small", "gain", "pen", "alt_start", "alt_estart")))
    bad += [] if sh >= NZ_MIN and m["rk1"] < mF else ["A-NZ: доля %.3f < %.2f или не лучше F_A" % (sh, NZ_MIN)]
    bad += [] if shm >= NZ_MIN else ["A-NZm: доля механизма %.3f < %.2f" % (shm, NZ_MIN)]
    bad += [] if r2 >= SH_MIN and sdr >= SD_MIN else ["A-SH: R² %.3f < %.2f или min sd-доля %.3f < %.2f" % (r2, SH_MIN, sdr, SD_MIN)]
    for w, lim, tag in (("simple", SM_MAX, "A-SM"), ("stress", JS_MAX, "A-JS (диагностика)")):
        c = np.array([100.0 * (r["q"]["rk1"] / r["q"]["rk1a"] - 1.0) for r in R[w]])
        rr = dict(mean=float(c.mean()), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, per_seed=[round(float(x), 6) for x in c],
                  abl_vs_FA=float(np.mean([100 * (r["q"]["rk1a"] / r["q_FA"] - 1) for r in R[w]])))
        if w == "stress":
            rr.update(w_jump={v: float(np.mean([r["w_jump"][v] for r in R[w]])) for v in ("rk1", "rk1a")},
                      w_other={v: float(np.mean([r["w_other"][v] for r in R[w]])) for v in ("rk1", "rk1a")}, n_jump=int(np.sum([r["n_jump"] for r in R[w]])))
        res[w] = rr
        print("%s %s: среднее 100·(Q(main)/Q(abl) − 1) = %.3f %% (≤ %.2f), sd %.3f; abl к F_A %.3f %%%s" % (tag, w, rr["mean"], lim, rr["sd"], rr["abl_vs_FA"],
              "" if w != "stress" else "; доля общего сдвига мер, принятая в состояние (k_common), в дни скачка main / abl %.3f / %.3f, в прочие %.3f / %.3f (%d дней скачка)" % (
                  rr["w_jump"]["rk1"], rr["w_jump"]["rk1a"], rr["w_other"]["rk1"], rr["w_other"]["rk1a"], rr["n_jump"])))
        if w == "simple":           # A-JS — диагностика (`CARD.md` разд. 9: в мире stress механизм проигрывает по построению — общий шум мер неотличим от истинного сдвига в пределах дня)
            bad += [] if rr["mean"] <= lim else ["%s: %.3f %% > %.2f %%" % (tag, rr["mean"], lim)]
    return bad, res


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out: Path, lock: Path, pre=None, jobs: int = JOBS) -> int:
    """Единственный допуск: отказ до расчёта при замке, результате или без подключения W12/RK; замок — до первого расчёта, не снимается; результат — `out`."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W12/RK не подключена в таблице волн (раздел I) — допуск отказан до расчёта, замок не пишется")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"v": "wrk-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg, jobs)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, rck, W1-A1, складов K и RR, документов W12/RK кроме ADMIT.*; выходов W12/RK) до и после равны: %s" % ro)
    rec = {"v": "wrk-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Замок и единственность на временных путях scratchpad (seeds `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad = d / "ADMIT.json", d / "ADMIT.lock", []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {}, jobs=1)
    rec = json.loads(out.read_text(encoding="utf-8"))
    lk = json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wrk-lock-1" and lk["seeds"]["null"] == [75500, 75501] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if rec["v"] == "wrk-admit-1" and "null_rk1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        t0, b0 = time.time(), out.exists()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт начат при существующем %s" % what) or {}, jobs=1)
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
        admit(CFG["lock"], out2, lock2, pre=boom, jobs=1)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {}, jobs=1)
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения в середине замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    lock3, out3 = d / "ADMIT3.lock", d / "ADMIT3.json"
    if not connected():
        try:
            admit(CFG["lock"], out3, lock3)
            bad.append("допуск без подключения не отказан")
        except SystemExit as e:
            print("lock-test: без подключения W12/RK допуск отказан до расчёта, замок не записан (%s): %s" % (not lock3.exists(), e))
        bad += [] if not lock3.exists() and not out3.exists() else ["без подключения записан замок или результат"]
    else:
        print("lock-test: W12/RK подключена в таблице волн — ветка «без подключения» не проверяется в этом прогоне")
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые %s, %s существуют: %s" % (rc, order == [True], ADMIT.name, LOCK.name, ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "lock-test", "admit") if "--" + m in argv), None)
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else JOBS
    if mode is None or not 1 <= jobs <= 4:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK, jobs=jobs)
    before = snapshot()
    t0 = time.time()
    if mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s; процессов %d" % ({k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()}, jobs))
        bad = {"syn": syn(CFG[mode], jobs)[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, rck, W1-A1, складов K и RR, документов W12/RK кроме ADMIT.*; выходов W12/RK) до и после равны: %s" % ro)
    print("%s: %s (%.0f с)" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b), time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
