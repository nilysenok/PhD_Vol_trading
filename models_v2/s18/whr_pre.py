"""W15-HR, проверки до фиксации на рабочем пути (карточка `docs/otchety/harj_struct/W15/HR/CARD.md`, разд. 5–7, 10; гейты `W15/HR/GATES.md`). Синтетика — над W9: кадр `whr_walk.syn_frame`
(реальные d, t⁺, W9, Δ, ln K1/W9; rv = NaN). Реальная RV t⁺ не используется ни в одной подгонке и ни в одном выходе; `recon` читает RV закрытых пар только внутри прежних слоёв для сверки архива.
- inputs — sha 16 входов; 2198 дат; маска HR 1 строка (= маска W9); 75 активных месяцев с 2020-08-03; rv кадра = NaN; Δ, ln(K1/W9) конечны; corr(Δ, ln K1/W9) — печать.
- recon — `whr_graph.recon`: Z1 C-K, Z2 W1-A, Z3 W9, Z5 копия при опоре K1 — побитно архиву.
- nest — Δ ≡ 0 → HR1 = W9 побитно; пустой пул → F = W9 (2 ряда); λ_L → ∞ (1e300) → F = W9 (2 ряда).
- norv — Δ не зависит от RV t⁺: порча rv окна M, данных C-K и кадра W9 (×e^{N(0,1)}) не меняет Δ побитно.
- level — mean_T A = 1 после обрезки на каждом активном месяце (2 ряда × 2 мира); мутанты «(а) clip(h − mean_T h)» и «k_T применён» в `_applied` обязаны нарушать.
- pit — (1) копия: порча входов дней > d* (опора, z1′, z, H, G, w, ℓ, K2, K3, B, π, β, состояние W1-A, признаки C-K) не меняет F_копия ≤ d* побитно (3 даты), порча строки d* меняет;
  мутант пула W1-A «закрыто + 1» ловится той же порчей; (2) проход: порча RV t⁺ > d*, W9, Δ, ln K1/W9 дней > d* не меняет F ≤ d*; порча пары пула меняет HR1; «закрыто + 1» отказан.
- reg — `REG.json` разбирается регистратором волн (`w1_reg_w2.rows_roles`), роли = `ROLES`, card_sha256 = sha CARD.md. scan — `w1_guard.team_scan("HR")` пуст.
API: `CHECKS`, `run_pre(names=None) -> dict`, `snapshot()`, `sha(p)`, `closure()`, `frame()`, `connected()`."""
from __future__ import annotations

import copy as cpm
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
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import whr_graph as GR
from models_v2.s18 import whr_syn as SY
from models_v2.s18 import whr_walk as WW
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import ws_model as SM
from models_v2.s18 import ws_walk as SW

ROOT = WKD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/W15/HR"
ROLES = {"W15-HR1": "main", "W15-HRk": "abl"}
SKIP = ("ADMIT.json", "ADMIT.lock", "FREEZE.json")
TOL_PROP, TOL_MUT = 1e-12, 1e-6
INPUTS = {"data/regen/harj_struct/W9/X/W9-U1n.parquet": "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313",
          "data/regen/harj_struct/R/rck.parquet": "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81",
          "data/regen/harj_struct/W1/A/W1-A1.parquet": "6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65",
          "data/regen/harj_struct/W1/A/state/wa_state.parquet": "d2f65272faab975b2ef81b86c7c58cb080c65b74dfb2dc66d9c9b21e6bbb3704",
          "data/regen/harj_struct/CM/feat.parquet": "e31691e0d0dfff1f083d17f97f126ff0afb462d7b07db35f1c5549304b433029",
          "data/fwd/models/cfg8.parquet": "9b7062774189ad89f32805318a210ae8e28a762095e6bb21836c9f976978053b",
          "data/fwd/models/new/cfg8.parquet": "c3a658bb8fdc7ad23707fa0f1c940ad181287bd4bdd1501edeacb40c47be8c02",
          "data/fwd/models/k1.parquet": "4092d6080c98de9de78be9c9084f6dfd0256fef78973858abb57a001a1fd3cc9",
          "data/fwd/models/new/k1.parquet": "c1e4b23d67eebf721694bd31baebcffe1a8735424350aae4309309794c7d8842",
          "data/fwd/models/k23.parquet": "61f0548e385ebeb295e19f727bab80c3d0cbbe5f36e0419dc2aeaf6857d1e20d",
          "data/fwd/models/new/k23.parquet": "0ff9ca293639f53830de6be6edd98c20870c28f0d095c0d5d0a2a2e818df20fa",
          "data/regen/harj_deep/E1/x1.parquet": "56d9351607780959a3e2710809f8e4871ccb44cb1f825373c8430a0a3058fea3",
          "data/fwd/models/new/x1.parquet": "12c2b3614fd2a63bdd027af98b0b9dd823217478a7d4f80a800c553a2c34e7d8",
          "data/regen/harj_x1/W5/w5g.parquet": "0ae40e1bcc7691e1ea580ec52224a7f4736c629594505a8bafbd29ba80fca8fe",
          "data/regen/harj_struct/W8/U/W8-U1.parquet": "2a37fcb4e6af0bc1c0292cfc78fa6f65949a9deeb8e72750d2ffb83726e2497b",
          "data/regen/harj_struct/W3/K/store/wk_store.npz": "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3"}
_C = {}


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def frame() -> dict:
    if "D" not in _C:
        _C["D"] = WW.syn_frame()
    return _C["D"]


def snapshot(outd: Path = OUTD, skip=SKIP) -> dict:
    """sha реестра, ключей, всех входов, документов W9/X и HR (кроме ADMIT.*, FREEZE.json); наличие выходов HR."""
    fs = [REG.CKPT, REG.TRIALS] + [ROOT / f for f in INPUTS]
    fs += [p for p in sorted((ROOT / "docs/otchety/harj_struct/W9/X").glob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): sha(p) for p in fs}
    out["выходы W15/HR существуют"] = str(WW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из `models_v2/**` (sys.modules) и всех входов."""
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): sha(f) for f in fs}
    out.update({f: sha(ROOT / f) for f in INPUTS})
    return out


def F(D: dict, var: str, pool=None) -> np.ndarray:
    return WW.assemble(D, var, WW.walk(D, var, pool))["F"].to_numpy()


def worlds() -> tuple:
    D = frame()
    return (("нуль %d" % SY.PRE_NULL, KS.with_rv(D, SY.null(D, SY.PRE_NULL))), ("эффект %d" % SY.PRE_EFF, KS.with_rv(D, SY.eff(D, SY.PRE_EFF))))


def _act(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]


def k_inputs() -> list:
    D, bad = frame(), []
    got = {f: sha(ROOT / f) == s for f, s in INPUTS.items()}
    bad += ["sha %s ≠ зафиксированному" % f for f, ok in got.items() if not ok]
    act = _act(D)
    first = pd.Timestamp(D["d"][act[0]]).date() if act else None
    nm, rvnan = int(D["mask_hr"].sum()), bool(np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all())
    ok = ~D["mask_hr"]
    fin = bool(np.isfinite(D["delta"]).all() and np.isfinite(D["k1"]).all())
    corr = float(np.corrcoef(D["delta"][ok], D["k1"][ok])[0, 1])
    print("inputs: sha ок %d из %d; дат %d; маска HR %d строк (= W9: %s); активных месяцев %d с %s; rv кадра = NaN: %s; Δ, ln K1/W9 конечны: %s; sd Δ %.4f; corr(Δ, ln K1/W9) %.3f"
          % (sum(got.values()), len(got), len(D["d"]), nm, np.array_equal(D["mask_hr"], D["masks"]["main"]), len(act), first, rvnan, fin, float(np.std(D["delta"][ok], ddof=1)), corr))
    good = len(D["d"]) == WFD.N_D and nm == 1 and len(act) == 75 and str(first) == "2020-08-03" and rvnan and fin
    return bad + ([] if good else ["даты, маска, активные месяцы, rv кадра или конечность входов ≠ ожидаемым"])


def k_recon() -> list:
    return GR.recon()["bad"]


def k_nest() -> list:
    D, bad = frame(), []
    empty = lambda a: np.array([], int)  # noqa: E731
    _, Dn = worlds()[0]
    for v in WW.VARS:
        bad += [] if F(Dn, v, empty).tobytes() == D["F0"].tobytes() else ["%s: пустой пул — F ≠ W9" % v]
    old = WW.LAM
    WW.LAM = np.array([0.0, 1e300])
    try:
        big = {v: F(Dn, v).tobytes() == Dn["F0"].tobytes() for v in WW.VARS}
    finally:
        WW.LAM = old
    zero = F(dict(Dn, delta=np.zeros(len(D["d"]))), "hr1").tobytes() == Dn["F0"].tobytes()
    print("nest: пустой пул → F = W9 побитно (2 ряда): %s; λ_L → ∞ (1e300) → F = W9 побитно: %s; Δ ≡ 0 (опора = K1) → HR1 = W9 побитно: %s" % (not bad, big, zero))
    bad += ["%s: λ_L → ∞ — F ≠ W9" % v for v, ok in big.items() if not ok]
    return bad + ([] if zero else ["HR1: Δ ≡ 0 — F ≠ W9"])


def k_norv() -> list:
    A = GR.arch()
    base = GR.delta(A)
    rng = np.random.default_rng(SY.PRE_PIT)
    n = len(A["x"])
    noise = np.exp(rng.normal(0.0, 1.0, n))
    ctx2, D2 = cpm.copy(A["ctx"]), cpm.copy(A["ctx"].D)
    D2.rv = A["ctx"].D.rv * noise
    ctx2.D = D2
    D9 = A["D9"]
    A2 = dict(A, ctx=ctx2, x=A["x"].assign(rv=A["x"]["rv"].to_numpy(float) * noise), D9=dict(D9, rv=D9["rv"] * noise, x=D9["x"].assign(rv=D9["x"]["rv"].to_numpy(float) * noise)))
    same = GR.delta(A2).tobytes() == base.tobytes()
    print("norv: порча RV t⁺ (окно M, данные C-K, кадр W9) ×e^{N(0,1)} — Δ побитно тот же: %s" % same)
    return [] if same else ["Δ зависит от RV t⁺"]


def _mut_a(hT, hR, okR):        # мутант (а): clip(h − mean_T h) вместо ln mean_T e^h
    lnA = np.zeros(len(okR))
    c = hT - hT.mean()
    lnA[okR] = np.clip(hR - hT.mean(), c.min(), c.max())
    return lnA, float(hT.mean()), 0


def _mut_k(hT, hR, okR):        # мутант: k_T применён поверх S (уровень по форме, сдвиг 0,05)
    lnA, m, nc = SM_final(hT, hR, okR)
    return lnA + 0.05 * okR, m, nc


def SM_final(hT, hR, okR):
    lnA = np.zeros(len(okR))
    lnA[okR], m, nc = SM.final(hT, hR)
    return lnA, m, nc


def k_level() -> list:
    bad = []
    for name, Ds in worlds():
        for v in WW.VARS:
            parts = WW.walk(Ds, v)
            bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
            print("level [%s] %s" % (name, SW._summary(WW.VARS[v]["id"], SW.levels(Ds, parts))))
    _, De = worlds()[1]
    old, caught = WW._applied, {}
    for nm_, mut in (("(а) clip(h − mean_T h)", _mut_a), ("k_T применён", _mut_k)):
        WW._applied = mut
        try:
            caught[nm_] = bool(SW._prop_bad(De, WW.walk(De, "hr1")))
        finally:
            WW._applied = old
    print("level: мутанты применённого множителя нарушают свойство: %s" % caught)
    return bad + ["проверка свойства слепа к мутанту «%s»" % k for k, v in caught.items() if not v]


def _over(A: dict, i: int, rng, name: str = "RV") -> dict:
    """Порча входов копии на строках (и сессиях, датах) после d* = d_i."""
    x, n, ds = A["x"], len(A["x"]), A["x"]["d"].iloc[i]
    fd = (x["d"] > ds).to_numpy()
    a, z1 = GR.anchor(A, name)
    mul = lambda v: np.where(fd, v * np.exp(rng.normal(0, 1, n)), v)  # noqa: E731
    add = lambda v: np.where(fd, v + rng.normal(0, 1, n), v)  # noqa: E731
    o = dict(a=mul(a), z1=add(z1), H=mul(A["c8"]["H"]), G=add(A["c8"]["G"]), w=add(A["c8"]["w"]), ell=add(A["c8"]["ell"]), K2=mul(x["K2"].to_numpy(float)),
             K3=mul(x["K3"].to_numpy(float)), M=mul(x["M"].to_numpy(float)), pi=np.where(fd, rng.uniform(0, 1, n), A["w1a"]["pi"].to_numpy(float)),
             beta=np.where(fd, 0.5, A["w1a"]["beta_gap"].to_numpy(float)))
    Z = A["D9"]["Z"]["main"].copy()
    Z[fd] += rng.normal(0, 2.0, Z[fd].shape)
    o["Z"] = Z
    o["y"] = {}
    for Y, f in A["F"].items():
        y = f["dyn"].copy()
        y[fd] += rng.normal(0, 3.0, int(fd.sum()))
        o["y"][Y] = y
    feat = A["feat"].copy()
    late = feat.index > ds
    num = feat.select_dtypes("number").columns
    feat.loc[late, num] = feat.loc[late, num].to_numpy() * np.exp(rng.normal(0, 0.5, (int(late.sum()), len(num))))
    o["feat"] = feat
    return o


def k_pit() -> list:
    bad, A = [], GR.arch()
    D = frame()
    act = _act(D)
    pts = (act[10] + 5, act[40] + 3, act[70] + 9)
    base = GR.copy(A, "RV")["F"]
    rng = np.random.default_rng(SY.PRE_PIT)
    for i in pts:
        o = _over(A, i, rng)
        c = GR.copy(A, "RV", o)["F"]
        same = c[: i + 1].tobytes() == base[: i + 1].tobytes()
        o2 = dict(a=GR.anchor(A, "RV")[0].copy())
        o2["a"][i] *= 3.0
        seen = GR.copy(A, "RV", o2)["F"][i] != base[i]
        print("pit копия: d* = %s — F_копия ≤ d* побитно при порче всех входов дней > d*: %s; порча опоры дня d* меняет F_копия(d*) (ожидается True): %s" % (pd.Timestamp(D["d"][i]).date(), same, seen))
        bad += [] if same else ["копия: порча после %s меняет F ≤ d*" % pd.Timestamp(D["d"][i]).date()]
        bad += [] if seen else ["проверка PIT копии слепа к опоре дня d*"]
    orig, bnd, nx = GR.pool_wa, dict(RW.month_bounds(A["ctx"])), len(A["x"])
    GR.pool_wa = lambda ctx, a: orig(ctx, min(bnd.get(a, a), nx - 1))         # мутант: пул W1-A следующего месяца («закрыто + 1» и дальше)
    try:
        i = pts[1]
        o = _over(A, i, np.random.default_rng(SY.PRE_PIT + 1))
        caught = GR.copy(A, "RV", o)["F"][: i + 1].tobytes() != GR.copy(A, "RV")["F"][: i + 1].tobytes()
    finally:
        GR.pool_wa = orig
    print("pit копия: мутант «пул W1-A следующего месяца» ловится порчей будущего: %s" % caught)
    bad += [] if caught else ["проверка PIT копии слепа к пулу W1-A «закрыто + 1»"]
    Ds = KS.with_rv(D, SY.eff(D, SY.PRE_PIT))
    fb = {v: F(Ds, v) for v in WW.VARS}
    pos = YA.month_starts(D["x"]["d"])
    for i in pts:
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), delta=Ds["delta"].copy(), k1=Ds["k1"].copy())
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, int(ft.sum())))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, int(fd.sum())))
        C["delta"][fd] += rng.normal(0, 0.3, int(fd.sum()))
        C["k1"][fd] += rng.normal(0, 0.3, int(fd.sum()))
        same = {v: F(C, v)[: i + 1].tobytes() == fb[v][: i + 1].tobytes() for v in WW.VARS}
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV пары пула", "rv"), ("Δ пары пула", "delta")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] = C2[key][j] * 50.0 if key == "rv" else C2[key][j] + 1.0
            seen[what] = F(C2, "hr1")[a: i + 1].tobytes() != fb["hr1"][a: i + 1].tobytes()
        print("pit проход: d* = %s — 2 ряда ≤ d* побитно при порче будущих RV, W9, Δ, ln K1/W9: %s; порча пары пула меняет HR1 (ожидается True): %s" % (pd.Timestamp(ds).date(), all(same.values()), seen))
        bad += ["%s: порча после %s меняет F ≤ d*" % (v, pd.Timestamp(ds).date()) for v, ok in same.items() if not ok]
        bad += ["проверка PIT прохода слепа: «%s»" % k for k, v in seen.items() if not v]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731
    for v in WW.VARS:
        try:
            F(Ds, v, mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            pass
    print("pit проход: мутант пула «закрыто + 1» отказан сторожем у 2 рядов: %s" % (not any("закрыто + 1» не" in b for b in bad)))
    return bad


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
        RW2.rows_roles(r, sha(p), "HR")
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "HR" and got == want and card and not parse
    print("reg: команда %s; (id, роль) = %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, parse)]


def connected() -> bool:
    return "W15" in GU.WAVE_TEAMS and "HR" in tuple(GU.WAVE_TEAMS["W15"])


def k_scan() -> list:
    if not connected():
        return ["W15/HR нет в таблице волн — скан и допуск отложены (раздел I, инженер)"]
    b = GU.team_scan("HR")
    print("scan: w1_guard.team_scan(HR): %s" % (b or "пусто"))
    return b


CHECKS = dict(inputs=k_inputs, recon=k_recon, nest=k_nest, norv=k_norv, level=k_level, pit=k_pit, reg=k_reg, scan=k_scan)


def run_pre(names=None) -> dict:
    out = {}
    for k in names or CHECKS:
        b = CHECKS[k]()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


if __name__ == "__main__":       # запуск проверок — `whr_chk --pre`; прямой запуск модуля — отказ с rc 2, а не молчаливый rc 0 (№ 187)
    print(__doc__)
    sys.exit(2)
