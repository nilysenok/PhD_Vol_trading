"""W15-SV, проверки до расчёта (карточка `docs/otchety/harj_struct/W15/SV/CARD.md` разд. 8–9; гейты `W15/SV/GATES.md`; seeds — `W15/SV/SEEDS.md`). Образец — `wx_chk` (не меняется).
Только синтетика над W9: реальные календарь, W9, маска и x_d; цели — синтетические (`wsv_syn`); кадр `wsv_walk.frame(targets=False)` — поля целей NaN.
Реальные Y, Y⁺, Y⁻ читаются только шагом store (тождества склада, rv = rck побитно, сверка с V2, PIT склада; `wsv_data`) — ни подгонки, ни потерь на них.
- `--pre` (seeds разработки 84300…84303): inputs, store, reg, nest, lemma, level, pit, scan.
- `--smoke` — код условий допуска (`wsv_adm.syn`) на seeds разработки 84310…84389; **не допуск**, ничего не пишет.
- `--lock-test` — замок, эталон и единственность на временных путях scratchpad `w15/sv/lock/`; боевые `W15/SV/FREEZE.json`, `ADMIT.*` не трогаются.
- `--freeze` — эталон sha (только координатор, при фиксации); `--admit` — единственный допуск (только координатор); `--check` — `wsv_walk.check()` и сверка с эталоном (если он есть).
Запуск: python3 -W ignore -m models_v2.s18.wsv_chk --pre | --smoke | --lock-test | --freeze | --admit | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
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
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import wsv_data as WD  # noqa: E402
from models_v2.s18 import wsv_syn as SY  # noqa: E402
from models_v2.s18 import wsv_walk as SW  # noqa: E402

OUTD = WD.ROOT / "docs/otchety/harj_struct/W15/SV"
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = WD.SCR_STORE.parents[1]
TOL_SAME, TOL_L1, TOL_L2, TOL_MUT = 1e-12, 1e-10, 1e-9, 1e-6
ROLES = {"W15-SV1": "main", "W15-SV1d": "abl", "W15-SV1p": "ctrl"}
FILES_FIX = ["models_v2/s18/wsv_%s.py" % m for m in ("data", "model", "walk", "syn", "chk", "adm")] + \
            ["docs/otchety/harj_struct/W15/SV/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    """Реальные календарь, W9, маска и x_d; поля целей — NaN (реальные цели t⁺ не участвуют ни в одном расчёте)."""
    if "D" not in _C:
        _C["D"] = SW.frame(targets=False)
    return _C["D"]


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK, SW.W9_PATH, WD.V2] + [p for p in sorted(SW.W9_PATH.parent.glob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): sha(p) for p in fs}
    out["выходы W15/SV существуют"] = str(SW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + входы: rck, W9-U1n, бары SBER (архив и новый период), IMOEX, склад SV (scratchpad)."""
    base = WD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WD.ROOT): sha(WD.ROOT / os.path.relpath(f, WD.ROOT)) for f in fs}
    ins = (WFD.RCK, SW.W9_PATH, WD.ROOT / "data/iss_check/bars_10m_full/SBER.parquet", WD.ROOT / "data/fwd/sber_m10/SBER_m10_fwd.parquet", WD.ROOT / "data/iss_check/index_10m/IMOEX.parquet")
    out.update({os.path.relpath(p, WD.ROOT): sha(p) for p in ins})
    out["scratchpad/w15/sv/store/wsv_days.parquet"] = sha(WD.SCR_STORE)
    return out


def run(D: dict, var: str, **kw) -> pd.DataFrame:
    return SW.assemble(D, var, SW.walk(D, var, **kw))


def act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def k_inputs() -> list:
    D, bad = _D(), []
    pos = YA.month_starts(D["x"]["d"])
    acts = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    first = pd.Timestamp(D["d"][acts[0]]).date() if acts else None
    mk = [str(pd.Timestamp(t).date()) for t in D["d"][D["mask"]]]
    ok = len(D["d"]) == WFD.N_D and np.isfinite(D["Z"]).all() and mk == ["2022-04-29"] and len(acts) == 75 and str(first) == "2020-08-03"
    print("inputs: пар %d (sha t⁺ и пар = пакету); W9 > 0 и конечен; x_d конечен на всех: %s; маска %s; активных месяцев %d с %s; a ∈ [%.3f; %.3f], ρ ∈ [%.2f; %.2f]; цели кадра — NaN: %s"
          % (len(D["d"]), bool(np.isfinite(D["Z"]).all()), mk, len(acts), first, D["Z"][:, 0].min(), D["Z"][:, 0].max(), D["Z"][:, 1].min(), D["Z"][:, 1].max(),
             all(np.isnan(v).all() for v in D["Y"].values())))
    return bad + ([] if ok and all(np.isnan(v).all() for v in D["Y"].values()) else ["входы: число пар, маска, x_d, активные месяцы или цели кадра не NaN"])


def k_store() -> list:
    """Тождества склада и сверки (реальные Y, Y⁺, Y⁻ — только здесь; без потерь)."""
    bad = WD.check() + WD.check_v2() + WD.check_pit()
    st = WD.load(WD.SCR_STORE)
    return bad + ([] if WD.read_meta(WD.SCR_STORE).get("v") == WD.VERSION and not WD.identity_bad(st) else ["склад scratchpad: версия или тождества"])


def k_reg() -> list:
    reg = OUTD / "REG.json"
    if not reg.exists():
        return ["нет REG.json"]
    m = json.loads(reg.read_text(encoding="utf-8"))
    bad = [] if m.get("team") == "SV" and m.get("card_sha256") == sha(OUTD / "CARD.md") else ["REG.json: team ≠ SV или card_sha256 ≠ sha CARD.md"]
    try:
        rows, _, _, roles = RW2.rows_roles(m, sha(reg), "SV")
        got = {i: (roles[i] if isinstance(roles.get(i), str) else roles.get(i, {}).get("role")) for i in [r[0] for r in rows]}
        print("reg: команда SV, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: ok" % (len(rows), got, not bad))
        bad += [] if got == ROLES and [r[0] for r in rows] == [v["id"] for v in SW.VARS.values()] else ["строки или роли REG.json ≠ %s / VARS" % ROLES]
    except SystemExit as e:
        bad.append("разбор REG.json регистратором волн: %s" % e)
    return bad


def k_nest() -> list:
    D, bad = _D(), []
    for nm, Ds in (("NULL", SY.with_y(D, SY.null(D, SY.PRE_NULL))), ("EFF", SY.with_y(D, SY.eff(D, SY.PRE_EFF)))):
        for v in SW.VARS:
            W = Ds["F0"].tobytes()
            e = run(Ds, v, pool=lambda a: np.zeros(0, int))["F"].to_numpy().tobytes() == W
            z = run(Ds, v, slopes=False)["F"].to_numpy().tobytes() == W
            df = run(Ds, v)
            s = not SW.sum_bad(df)
            print("nest [%s] %s: пустой пул → F = W9 побитно %s; нулевые наклоны → F = W9 побитно %s; Fp + Fm = F, F > 0: %s; max |ln A| %.3f" % (nm, SW.VARS[v]["id"], e, z, s, float(np.abs(df["lnA"]).max())))
            bad += [] if e and z and s else ["%s %s: вложение в W9 или сумма частей" % (nm, v)]
        if nm == "EFF":
            d1 = float(np.abs(run(Ds, "sv1")["lnA"] - run(Ds, "sv1d")["lnA"]).max())
            print("nest [EFF]: нетождественность SV1 ≠ SV1d: max |Δ ln A| = %.3f" % d1)
            bad += [] if d1 > 1e-3 else ["SV1 = SV1d в мире EFF — проверка вложений тавтологична"]
    return bad


def k_lemma() -> list:
    D, bad = _D(), []
    Ds = SY.with_y(D, SY.eff(D, SY.PRE_EFF))
    for v in ("sv1", "sv1p"):
        d1 = float(np.abs(run(Ds, v)["lnA"] - run(Ds, v, s_fix=0.3)["lnA"]).max())
        print("lemma 1 (s сокращается) %s: s пула → 0,3: max |Δ ln A| = %.1e (≤ %.0e)" % (SW.VARS[v]["id"], d1, TOL_L1))
        bad += [] if d1 <= TOL_L1 else ["лемма 1 %s: %.1e" % (v, d1)]
    y = Ds["Y"]["y"]
    yp = 0.37 * y
    Dp = SY.with_y(D, dict(Ds["Y"], yp=yp, ym=y - yp))
    d2 = float(np.abs(run(Dp, "sv1")["lnA"] - run(Dp, "sv1d")["lnA"]).max())
    df = run(Ds, "sv1")
    print("lemma 2 (пропорциональные цели Y⁺ = 0,37·Y ⇒ SV1 = SV1d): max |Δ ln A| = %.1e (≤ %.0e); в EFF доля F⁺ в F: %.3f" % (d2, TOL_L2, float(np.nanmean(df["Fp"] / df["F"]))))
    return bad + ([] if d2 <= TOL_L2 else ["лемма 2: %.1e" % d2])


def _mut_dev(parts: list) -> tuple:
    """Мутанты порядка операций, применённые к тем же L_T: нормировка по R вместо T; без нормировки; clip(h − mean_T h) (D1 (а)). -> max по месяцам |mean_T A − 1| каждого."""
    da, db, dc = 0.0, 0.0, 0.0
    for _, _, r in parts:
        if r["active"] and len(r["mo"]["LR"]):        # месяц, целиком попавший в маску, мутанту «по R» нечего нормировать
            LT, LR = r["mo"]["LT"], r["mo"]["LR"]
            da = max(da, abs(float(np.mean(np.exp(LT - SM.lme(LR)))) - 1.0))
            db = max(db, abs(float(np.mean(np.exp(LT))) - 1.0))
            hc = LT - LT.mean()
            dc = max(dc, abs(float(np.mean(np.exp(np.clip(hc, hc.min(), hc.max())))) - 1.0))
    return da, db, dc


def k_level() -> list:
    D, bad = _D(), []
    for nm, Ds in (("NULL", SY.with_y(D, SY.null(D, SY.PRE_NULL))), ("EFF", SY.with_y(D, SY.eff(D, SY.PRE_EFF)))):
        for v in SW.VARS:
            parts = SW.walk(Ds, v)
            b = SW.prop_bad(parts)
            mx = max(abs(r["mo"]["dA"]) for _, _, r in parts if r["active"])      # применённый множитель на T из прохода (`wsv_walk._applied`), не пересчёт (↺ D1)
            nc = sum(r["mo"]["ncT"] for _, _, r in parts if r["active"])
            da, db, dc = _mut_dev(parts)
            print("level [%s] %s: max |mean_T A − 1| = %.1e (применённый множитель прохода), обрезанных строк T %d; мутанты: нормировка по R %.2e, без нормировки %.2e, "
                  "clip(h − mean_T h) %.2e (обязаны > %.0e)" % (nm, SW.VARS[v]["id"], mx, nc, da, db, dc, TOL_MUT))
            bad += ["%s %s %s" % (nm, v, x) for x in b] + ([] if min(da, db, dc) > TOL_MUT else ["%s %s: мутант порядка операций не нарушает свойство — проверка слепа" % (nm, v)])
    return bad


def k_pit() -> list:
    D, bad = _D(), []
    Ds = SY.with_y(D, SY.eff(D, SY.PRE_PIT))
    base = {v: run(Ds, v)["F"].to_numpy() for v in SW.VARS}
    rng = np.random.default_rng(SY.PRE_PIT)
    pos = YA.month_starts(D["x"]["d"])
    acts = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    for i in (acts[10] + 5, acts[40] + 3, acts[70] + 9):
        ds = D["d"][i]
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C = dict(Ds, Y={k: x.copy() for k, x in Ds["Y"].items()}, F0=Ds["F0"].copy(), Z=Ds["Z"].copy())
        for k in C["Y"]:
            C["Y"][k][ft] *= np.exp(rng.normal(0, 1.5, int(ft.sum())))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, int(fd.sum())))
        C["Z"][fd] += rng.normal(0, 2.0, C["Z"][fd].shape)
        ok = all(run(C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in SW.VARS)
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what in ("yp", "y", "ypp", "F0", "Z"):
            C2 = dict(Ds, Y={k: x.copy() for k, x in Ds["Y"].items()}, F0=Ds["F0"].copy(), Z=Ds["Z"].copy())
            if what in C2["Y"]:
                C2["Y"][what][j] *= 50.0
            elif what == "F0":
                C2["F0"][j] *= 50.0
            else:
                C2["Z"][j] += 3.0
            v = {"yp": "sv1", "y": "sv1d", "ypp": "sv1p"}.get(what, "sv1")
            seen[what] = run(C2, v)["F"].to_numpy()[a: i + 1].tobytes() != base[v][a: i + 1].tobytes()
        print("pit: d* = %s — 3 ряда ≤ d* побитно при порче будущих целей (5 полей), W9 и x: %s; пара пула t⁺ = %s: порча меняет месяц — Y⁺ (SV1) %s, Y (SV1d) %s, Y⁺_π (SV1p) %s, W9 %s, x %s"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["yp"], seen["y"], seen["ypp"], seen["F0"], seen["Z"]))
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        bad += [] if all(seen.values()) else ["проверка PIT слепа (порча пары пула не меняет прогноз) при d* = %s: %s" % (pd.Timestamp(ds).date(), seen)]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in SW.VARS:
        try:
            run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % SW.VARS[v]["id"])
    return bad


def connected() -> bool:
    return any("SV" in tuple(t) for w, t in GU.WAVE_TEAMS.items() if w == "W15")


def k_scan() -> list:
    if not connected():
        return ["W15 / SV нет в таблице волн — скан и допуск отложены до правки инженера (раздел I)"]
    b = GU.team_scan("SV")
    print("scan: w1_guard.team_scan(SV): %s" % (b or "пусто"))
    return b


CHECKS = dict(inputs=k_inputs, store=k_store, reg=k_reg, nest=k_nest, lemma=k_lemma, level=k_level, pit=k_pit, scan=k_scan)


def pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


def main(argv) -> int:
    from models_v2.s18 import wsv_adm as AD
    mode = next((m for m in ("pre", "smoke", "lock-test", "freeze", "admit", "check") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return AD.admit(AD.CFG["admit"], ADMIT, LOCK)
    if mode == "freeze":
        return AD.freeze(FREEZE)
    before = snapshot()
    if mode == "pre":
        bad = pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in AD.CFG[mode].items()})
        bad = {"syn": AD.syn(AD.CFG[mode])[0]}
    elif mode == "check":
        bad = {"walk": SW.check(), "freeze": AD.freeze_diff(FREEZE) if FREEZE.exists() else []}
        print("эталон FREEZE.json: %s" % ("сверен" if FREEZE.exists() else "нет (пишет координатор при фиксации)"))
    else:
        bad = {"lock": AD.lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра испытаний и файла ключей, rck, W9/X, V2, документов W15/SV кроме ADMIT.*, FREEZE.json; выходов W15/SV нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
