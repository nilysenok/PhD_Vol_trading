"""W15-BD, проверки до фиксации на рабочем пути (карточка `docs/otchety/harj_struct/W15/BD/CARD.md`, разд. 5–7, 10; гейты `W15/BD/GATES.md` G5). Только синтетика над W9: кадр `wbd_walk.syn_frame`
(реальные d, t⁺, W9, K2, K3, z; rv = NaN). Реальная RV t⁺ не используется ни в одной подгонке и ни в одном выходе.
- inputs — sha W9-U1n, k23 (архив и продолжение), rck, склад K; 2198 дат; маска BD 6 строк; 75 активных месяцев с 2020-08-03.
- ident — K2 = B·e^{d}, K3 = B·e^{−d}; обмен сохраняет B и |d| побитно; d из переставленных имён = −d (≤ 1e-15); образец обмена ±1, половина месяцев.
- nest — пустой пул → F = W9 побитно (4 ряда); λ_L → ∞ (1e300) → F = W9 побитно (BD1, BDa, BDx); RV ≡ W9 → BDl: k_T = 0, F = W9 побитно.
- swapid — глобальный обмен (CHK bdg) = BD1 (≤ 1e-12, лемма `DIFF.md` разд. 6); частичный BDx ≠ BD1.
- level — mean_T A = 1 после обрезки на каждом активном месяце (3 ряда × 2 мира); мутант (а) clip(h − mean_T h) обязан нарушать.
- pit — порча будущего (RV t⁺ > d*, W9, K2/K3 и z дней > d*) не меняет F ≤ d* побитно (4 ряда, 3 даты); порча пары пула и строки S_D меняет BD1 (проверка не слепа);
  мутант пула «закрыто + 1» отказан; мутант Ê по строкам месяца прогноза ловится той же порчей будущего.
- reg — черновик `REG.json` разбирается регистратором волн (`w1_reg_w2.rows_roles`), роли = `ROLES`, card_sha256 = sha CARD.md.
- scan — `w1_guard.team_scan("BD")` пуст.
API: `CHECKS`, `run_pre(names=None) -> dict`, `snapshot()`, `sha(p)`, `closure()`, `frame()`."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import w1_reg_w2 as RW2
from models_v2.s18 import wbd_data as BD
from models_v2.s18 import wbd_syn as SY
from models_v2.s18 import wbd_walk as WW
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import ws_walk as SW

ROOT = WKD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/W15/BD"
ROLES = {"W15-BD1": "main", "W15-BDl": "ctrl", "W15-BDa": "ctrl", "W15-BDx": "abl"}
SKIP = ("ADMIT.json", "ADMIT.lock", "FREEZE.json")
TOL_SWAP, TOL_PROP, TOL_MUT = 1e-12, 1e-12, 1e-6
WKD_SHA = "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3"
_C = {}


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def frame() -> dict:
    if "D" not in _C:
        _C["D"] = WW.syn_frame()
    return _C["D"]


def snapshot(outd: Path = OUTD, skip=SKIP) -> dict:
    """sha реестра, ключей, rck, склада K, W9, k23, документов W9/X и BD (кроме ADMIT.*, FREEZE.json); наличие выходов BD."""
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK, WKD.OUT, BD.W9_PATH] + [p for p, _ in BD.K23.values()]
    fs += [p for p in sorted((ROOT / "docs/otchety/harj_struct/W9/X").glob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): sha(p) for p in fs}
    out["выходы W15/BD существуют"] = str(WW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из `models_v2/**` (sys.modules) и входов: rck, склад K, W9-U1n, k23."""
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): sha(f) for f in fs}
    out.update({os.path.relpath(p, ROOT): sha(p) for p in (WFD.RCK, WKD.OUT, BD.W9_PATH) + tuple(p for p, _ in BD.K23.values())})
    return out


def F(D: dict, var: str, pool=None) -> np.ndarray:
    return WW.assemble(D, var, WW.walk(D, var, pool))["F"].to_numpy()


def worlds() -> tuple:
    D = frame()
    return (("нуль %d" % SY.PRE_NULL, KS.with_rv(D, SY.null(D, SY.PRE_NULL))), ("эффект %d" % SY.PRE_EFF, KS.with_rv(D, SY.eff(D, SY.PRE_EFF))))


def k_inputs() -> list:
    D, bad = frame(), []
    got = {"W9-U1n": (sha(BD.W9_PATH), BD.W9_SHA), "rck": (sha(WFD.RCK), WFD.RCK_SHA), "склад K": (sha(WKD.OUT), WKD_SHA)}
    got.update({"k23 " + k: (sha(p), s) for k, (p, s) in BD.K23.items()})
    for k, (g, s) in got.items():
        bad += [] if g == s else ["sha %s ≠ зафиксированному" % k]
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    first = pd.Timestamp(D["d"][act[0]]).date() if act else None
    nm, rvnan = int(D["mask_bd"].sum()), bool(np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all())
    print("inputs: sha %s; дат %d; маска BD %d строк (W9 %d + первые %d); активных месяцев %d с %s; rv кадра = NaN: %s"
          % ({k: g == s for k, (g, s) in got.items()}, len(D["d"]), nm, int(D["masks"]["main"].sum()), BD.NLAG, len(act), first, rvnan))
    ok = len(D["d"]) == WFD.N_D and nm == 6 and len(act) == 75 and str(first) == "2020-08-03" and rvnan
    return bad + ([] if ok else ["даты, маска, активные месяцы или rv кадра ≠ ожидаемым"])


def k_ident() -> list:
    D = frame()
    K2, K3, B, d = D["K2"], D["K3"], D["B"], D["c"]
    e1 = max(float(np.max(np.abs(B * np.exp(d) / K2 - 1))), float(np.max(np.abs(B * np.exp(-d) / K3 - 1))))
    Bs, ds = BD.channel(K3, K2)
    e2 = float(np.max(np.abs(ds + d)))
    keepB = Bs.tobytes() == B.tobytes()
    fx = WW.chan(D, "bdx")
    keep_abs = np.abs(fx).tobytes() == np.abs(d).tobytes()
    sg = BD.flip_months(D)
    months = pd.DatetimeIndex(D["d"]).to_period("M")
    share = float(pd.Series(sg, index=months).groupby(level=0).first().eq(-1).mean())
    print("ident: max отн. ошибка K = B·e^{±d} %.1e (≤ 1e-10); d(K3, K2) = −d: max %.1e; B при обмене побитно: %s; |d| BDx = |d| побитно: %s; месяцев с обменом %.3f"
          % (e1, e2, keepB, keep_abs, share))
    ok = e1 <= 1e-10 and e2 <= 1e-15 and keepB and keep_abs and set(np.unique(sg)) == {-1.0, 1.0} and 0.4 <= share <= 0.6
    return [] if ok else ["тождество канала, сохранение B / |d| или образец обмена нарушены"]


def k_nest() -> list:
    D, bad = frame(), []
    empty = lambda a: np.array([], int)  # noqa: E731
    _, Dn = worlds()[0]
    for v in WW.VARS:
        same = F(Dn, v, empty).tobytes() == D["F0"].tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ W9" % v]
    old = WW.LAM
    WW.LAM = np.array([0.0, 1e300])
    try:
        big = {v: F(Dn, v).tobytes() == Dn["F0"].tobytes() for v in WW.NORM}
    finally:
        WW.LAM = old
    D1 = KS.with_rv(D, D["F0"].copy())
    lvl = F(D1, "bdl").tobytes() == D["F0"].tobytes()
    print("nest: пустой пул → F = W9 побитно (4 ряда): %s; λ_L → ∞ (1e300) → F = W9 побитно: %s; RV ≡ W9 → BDl F = W9 побитно: %s" % (not bad, big, lvl))
    bad += ["%s: λ_L → ∞ — F ≠ W9" % v for v, ok in big.items() if not ok]
    return bad + ([] if lvl else ["BDl: RV ≡ W9 — F ≠ W9"])


def k_swapid() -> list:
    bad = []
    for name, Ds in worlds():
        f1, fg, fx = F(Ds, "bd1"), F(Ds, "bdg"), F(Ds, "bdx")
        dg = float(np.max(np.abs(np.log(fg / f1))))
        dx = float(np.max(np.abs(np.log(fx / f1))))
        print("swapid [%s]: глобальный обмен − BD1 max |Δ ln F| = %.1e (побитно: %s; ≤ %.0e); частичный BDx − BD1 = %.4f (> %.0e)" % (name, dg, fg.tobytes() == f1.tobytes(), TOL_SWAP, dx, TOL_MUT))
        bad += [] if dg <= TOL_SWAP and dx > TOL_MUT else ["[%s] глобальный обмен ≠ BD1 или частичный = BD1" % name]
    return bad


def k_level() -> list:
    bad = []
    for name, Ds in worlds():
        for v in WW.NORM:
            parts = WW.walk(Ds, v)
            bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
            print("level [%s] %s" % (name, SW._summary(WW.VARS[v]["id"], SW.levels(Ds, parts))))
    _, De = worlds()[1]
    mut, worst = [], 0.0
    for a, b, r in WW.walk(De, "bd1"):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, De["x"], a), int)
        T = P[~De["mask_bd"][P]]
        u = WW.ehat(De, De["c"], a, T)[0]
        XT = WW.M.std(u[:, None], u[:, None])[0]
        hT = XT @ r["p"][:2]
        la = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut.append(abs(float(np.mean(np.exp(la))) - 1.0))
        worst = max(worst, abs(r["lev"]["dA_T"]))      # применённый множитель BD1 на T (`wbd_walk._applied`), не пересчёт (↺ D1)
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e (> %.0e); применённый множитель BD1 на том же T — %.1e" % (max(mut), TOL_MUT, worst))
    return bad + ([] if max(mut) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а)"])


def _corrupt(Ds: dict, i: int, rng) -> dict:
    ds = Ds["d"][i]
    C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), c=Ds["c"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
    C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
    C["c"][fd] += rng.normal(0, 0.2, fd.sum())
    for z in C["Z"].values():
        z[fd] += rng.normal(0, 2.0, z[fd].shape)
    return C


def k_pit() -> list:
    D, bad = frame(), []
    Ds = KS.with_rv(D, SY.eff(D, SY.PRE_PIT))
    vs = list(WW.VARS)
    base = {v: F(Ds, v) for v in vs}
    rng = np.random.default_rng(SY.PRE_PIT)
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    pts = (act[10] + 5, act[40] + 3, act[70] + 9)
    for i in pts:
        C = _corrupt(Ds, i, rng)
        same = {v: F(C, v)[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in vs}
        bad += ["%s: порча после %s меняет F ≤ d*" % (v, pd.Timestamp(D["d"][i]).date()) for v, ok in same.items() if not ok]
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key, row in (("RV пары пула", "rv", j), ("W9 пары пула", "F0", j), ("d строки S_D", "c", a - 1)):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][row] = C2[key][row] * 50.0 if key != "c" else C2[key][row] + 0.5
            seen[what] = F(C2, "bd1")[a: i + 1].tobytes() != base["bd1"][a: i + 1].tobytes()
        print("pit: d* = %s — 4 ряда ≤ d* побитно при порче будущих RV, W9, K2/K3 (d), z: %s; порча меняет BD1 месяца (ожидается True): %s"
              % (pd.Timestamp(D["d"][i]).date(), all(same.values()), seen))
        bad += ["проверка PIT слепа: порча «%s» не меняет BD1 (d* = %s)" % (k, pd.Timestamp(D["d"][i]).date()) for k, v in seen.items() if not v]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731
    for v in vs:
        try:
            F(Ds, v, mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            pass
    print("pit: мутант пула «закрыто + 1» отказан сторожем у 4 рядов: %s" % (not any("закрыто" in b for b in bad)))
    old = WW.ehat

    def leak(D_, c, a, Q):       # мутант: Ê по строкам до конца месяца прогноза (будущие d месяца)
        b = next((p for p in pos if p > a), len(D_["d"]))
        return old(D_, c, b, Q)
    WW.ehat = leak
    try:
        i = pts[1]
        caught = F(_corrupt(Ds, i, np.random.default_rng(SY.PRE_PIT + 0)), "bd1")[: i + 1].tobytes() != F(Ds, "bd1")[: i + 1].tobytes()
    finally:
        WW.ehat = old
    print("pit: мутант «Ê по строкам месяца прогноза» ловится порчей будущего: %s" % caught)
    return bad + ([] if caught else ["проверка PIT слепа к утечке в Ê"])


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    got = [(x.get("id"), x.get("role", "main")) for x in r.get("rows", [])]
    want = [(WW.VARS[k]["id"], ROLES[WW.VARS[k]["id"]]) for k in WW.VARS]
    card = r.get("card_sha256") == sha(OUTD / "CARD.md")
    try:
        RW2.rows_roles(r, sha(p), "BD")
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "BD" and got == want and card and not parse
    print("reg: команда %s; (id, роль) = %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, parse)]


def connected() -> bool:
    return "W15" in GU.WAVE_TEAMS and "BD" in tuple(GU.WAVE_TEAMS["W15"])


def k_scan() -> list:
    if not connected():
        return ["W15/BD нет в таблице волн — скан и допуск отложены (раздел I, инженер)"]
    b = GU.team_scan("BD")
    print("scan: w1_guard.team_scan(BD): %s" % (b or "пусто"))
    return b


CHECKS = dict(inputs=k_inputs, ident=k_ident, nest=k_nest, swapid=k_swapid, level=k_level, pit=k_pit, reg=k_reg, scan=k_scan)


def run_pre(names=None) -> dict:
    out = {}
    for k in names or CHECKS:
        b = CHECKS[k]()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


if __name__ == "__main__":       # запуск проверок — `wbd_chk --pre`; прямой запуск модуля — отказ с rc 2, а не молчаливый rc 0 (№ 187)
    print(__doc__)
    sys.exit(2)
