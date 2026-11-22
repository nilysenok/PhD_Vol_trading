"""RG, проверки до расчёта, заморозка и единственный скрипт допуска (карточка `docs/otchety/harj_struct/DRE/RG/CARD.md` разд. 5–7, 9; гейты `RG/GATES_SYN.md`; seeds — `RG/SEEDS.md`; лист K3). Образец — `wdr_chk`.
Только синтетика над W9: RV_syn = Y (миры `drg_syn`); реальная RV t⁺ — NaN (`wdr_walk.syn_frame`). Единственное чтение реальной RV — `--pre inputs`: сверка двух сохранённых копий RV сессии d (склад ↔ rck), печатается число несовпадений.
- `--pre` (seeds 42100…42104): inputs, frame, nest, fix, pit, level, seeds, scan, reg. `--smoke` — код условий допуска на seeds разработки 42110…42189 (не допуск, ничего не пишет); `--lock-test` — заморозка, замок, единственность на путях scratchpad `rg/lock/` (seeds 42190…42194).
- `--freeze` — **координатор**: `RG/FREEZE.json` (`"v": "drg-freeze-1"`); повтор — отказ. `--admit` — **один запуск координатора после «зафиксировано»**: нет FREEZE или sha ≠ FREEZE — отказ до замка;
  замок `RG/ADMIT.lock` (`"v": "drg-lock-1"`) до первого расчёта, не снимается; результат `RG/ADMIT.json` (`"v": "drg-admit-1"`); seeds 42400…42489.
Условия допуска (A-B8, A-B8w, A-NZ, A-FP, A-F) и диагностика — `drg_syn.syn` (пороги там же; CARD разд. 6). Запуск: python3 -W ignore -m models_v2.s18.drg_syn_chk --pre | --smoke | --lock-test | --freeze | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import drg_rule as RULE  # noqa: E402
from models_v2.s18 import drg_syn as SYN  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402

ROOT = WFD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/DRE/RG"
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
RG_OUT = ROOT / "data/regen/harj_struct/DRE/RG"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rg")
DEV, ADM = (42100, 42199), (42400, 42489)
PRE = dict(null=42100, hi=42101, pit=42102, all=42103, lat=42104)
CFG = {
    "admit": dict(null=tuple(range(42400, 42450)), hi=tuple(range(42450, 42470)), all=tuple(range(42470, 42480)), lat=tuple(range(42480, 42490))),
    "smoke": dict(null=tuple(range(42110, 42160)), hi=tuple(range(42160, 42180)), all=tuple(range(42180, 42185)), lat=tuple(range(42185, 42190))),
    "lock": dict(null=(42190, 42191, 42192), hi=(42193,), all=(42194,), lat=()),
}
ROLES = {"RG-e": "main", "RG-r": "ctrl", "RG-s": "ctrl"}
SHA_IN = {      # входы CARD разд. 3
    "data/regen/harj_struct/R/rck.parquet": "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81",
    "data/regen/harj_struct/W9/X/W9-U1n.parquet": "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313",
    "data/regen/harj_struct/W15/DR/W15-DRe.parquet": "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48",
    "data/regen/harj_struct/W15/DR/W15-DRr.parquet": "6d2120c062b6f051ad27f7d5327d4de71e88de290766cae39b9c211c3d0b9f00",
    "docs/otchety/harj_struct/DRE/DX/DX_T4.csv": "a101c90cb8f7d0eb6a1f93129993057ce13614e6698e489dd5a42b97f85c0912",
    "docs/otchety/harj_struct/DRE/DX/DX_T5.csv": "aba85604247fe2eaa9c262d79d5da1989bfc30d9b982f8c7df22814fe2a093ca",
    "docs/otchety/harj_struct/DRE/DRE_HIST_T1.csv": "b021b1d7735ac10cfe4e86d4222bf6a0c4c2c1ff9073a5721b8319d5fd9eb29a",
    "models_v2/s18/wdr_walk.py": "5f7c4007988ddd16e25b3831d9ac47273a34f3c7f32e4b524e32d83ee315badb",
    "models_v2/s18/wdr_chk.py": "0282990ac05efedaa60871a363c9a68788325ec00efcc68a1e46f31a13159981",
    "models_v2/s18/wk_syn.py": "4f1a6ea85f57deb4224e1df81cbca0b7b08c04beaf258357d252109d10cfff8f",
    "models_v2/s18/dre_dx_feat.py": "76e7ffc887397e1f45c99521493dce0ab1b8d79b0bfc7db6d7b58d012dcaf7d1",
    "models_v2/s18/w15_eval.py": "ecd5ed38728c8ff9a91a187f8b675934689ab6c9ca169d47dc5c3f896bba3c3a",
    "models_v2/s18/w15_bound.py": "dafba06677639d42fd52320b905e78ce862863c97fff70872c0a05b24c92db66",
    "models_v2/s18/dre_hist_t.py": "2e83d4d0286724d22647d07fb9eba7a9274be5bb9aa6ce70231e74c5f261fc71",
}
FILES_FIX = ["models_v2/s18/drg_rule.py", "models_v2/s18/drg_syn.py", "models_v2/s18/drg_syn_chk.py"] + ["docs/otchety/harj_struct/DRE/RG/%s" % f for f in ("CARD.md", "SEEDS.md", "STAT_PLAN.md", "REG.json")]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = SYN.frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _same(a, b) -> bool:
    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    """sha реестра и ключей, rck, рядов W9/X и W15/DR, документов RG (кроме ADMIT.*, FREEZE и файлов GATES*, в которые авторы пишут EVIDENCE); существование выходов RG."""
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in (DW.W9_PATH.parent, DW.OUT) if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip and not p.name.startswith("GATES")]
    out = {str(p): _sha(p) for p in fs}
    out["выходы RG существуют"] = str(RG_OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов (модули `models_v2/**` в sys.modules) + rck, W9-U1n, бары SBER, IMOEX + sha массивов склада."""
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): _sha(f) for f in fs}
    src = WDD.Src().p
    out.update({os.path.relpath(p, ROOT): _sha(p) for p in (WFD.RCK, DW.W9_PATH, src.bars_dir / "SBER.parquet", src.new_sber, src.imoex_archive)})
    out["store_sha256"] = DW.STORE_SHA
    return out


def _shas() -> dict:
    return {"files": {f: _sha(ROOT / f) for f in FILES_FIX}, "inputs": {f: _sha(ROOT / f) for f in SHA_IN}, "closure": closure()}


def k_inputs() -> list:
    bad, st = [], WDD.get()
    for f, w in SHA_IN.items():
        g = _sha(ROOT / f)
        bad += [] if g == w else ["sha %s ≠ CARD разд. 3" % f]
    got = WDD.store_sha(st)
    print("inputs: sha входов разд. 3 (%d) = CARD: %s; склад wdr (массивы) %s… = зафиксированному: %s" % (len(SHA_IN), not bad, got[:12], got == DW.STORE_SHA))
    bad += [] if got == DW.STORE_SHA else ["sha склада ≠ зафиксированному"]
    rk = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])       # единственное чтение реальной RV: две копии одного входа, только число несовпадений
    d, tp, rv = rk["d"].to_numpy("datetime64[ns]"), rk["t_plus"].to_numpy("datetime64[ns]"), rk["rv"].to_numpy(float)
    k = np.searchsorted(tp, d, "left")
    has = (k < np.arange(len(d))) & (tp[np.minimum(k, len(d) - 1)] == d)
    pos = pd.DatetimeIndex(st["dates"]).get_indexer(pd.DatetimeIndex(d))
    m = has & (pos >= 0)
    neq = int(sum(not _same(rv[k[i]], st["rv"][pos[i]]) for i in np.flatnonzero(m)))
    miss = int((has & (pos < 0)).sum())
    print("inputs: rv сессии d склада = rv rck пары с t⁺ = d побитно: дат с парой %d, несовпадений %d, нет сессии в складе %d" % (int(has.sum()), neq, miss))
    return bad + ([] if neq == 0 and miss == 0 else ["rv склада ≠ rv rck на %d датах (нет сессии: %d)" % (neq, miss)])


def k_frame() -> list:
    D, bad = _D(), []
    p = lambda ok, msg: bad.append(msg) if not ok else None  # noqa: E731
    p(bool(np.isnan(D["rv"]).all()), "rv кадра не NaN")
    p(len(D["F0"]) == SYN.N_D and D["tp_incr"], "не 2198 дат или t⁺ не возрастает строго")
    p(int(D["S"].sum()) == SYN.N_S and D["n_act"] == SYN.N_ACT and pd.Timestamp(D["first_act"]) == pd.Timestamp("2020-08-03"), "S ≠ 1549 дат или активных месяцев ≠ 75 или начало ≠ 2020-08-03")
    p(int(D["mask"].sum()) == 0, "маска ≠ 0 строк")
    p([str(pd.Timestamp(D["d"][i]).date()) for i in D["nopair"]] == ["2018-01-03", "2022-04-29"] and D["multipair"] == 0, "даты без пары t⁺ = d ≠ [2018-01-03, 2022-04-29] или есть дубли пар")
    print("frame: дат %d; rv кадра NaN; S %d дат; активных месяцев %d с %s; маска %d; t⁺ строго возрастает: %s; без пары t⁺ = d: %s"
          % (len(D["F0"]), int(D["S"].sum()), D["n_act"], pd.Timestamp(D["first_act"]).date(), int(D["mask"].sum()), D["tp_incr"], [str(pd.Timestamp(D["d"][i]).date()) for i in D["nopair"]]))
    return bad


def _W(kind: str) -> dict:
    if kind not in _C:
        keep = {}
        keep["rec"] = SYN.evaluate(_D(), kind, PRE[kind], keep=keep)
        _C[kind] = keep
    return _C[kind]


def _toy() -> tuple:
    """Короткий ряд из 75 дат с известным ответом (CARD разд. 7 fix): Y = 1, Y[59] = Y[60] = 2, Y[62] = nextafter(1, 2), Y[72] = NaN; t⁺_i = i + 1 (i < 40), t⁺_40 = 42, t⁺_i = i + 2 (i ≥ 41) — у даты 41 нет пары."""
    base, n = np.datetime64("2020-01-01", "ns"), 75
    d = base + np.arange(n) * np.timedelta64(1, "D")
    tp = base + np.array([i + 1 if i < 40 else (42 if i == 40 else i + 2) for i in range(n)]) * np.timedelta64(1, "D")
    Y = np.ones(n)
    Y[59] = Y[60] = 2.0
    Y[62] = np.nextafter(1.0, 2.0)
    Y[72] = np.nan
    return d, tp, Y


def k_fix() -> list:
    bad, D = [], _D()
    for kind in ("null", "hi", "lat", "all"):
        r = _W(kind)["rec"]
        ok = r["fp_gen"] and r["fp_feat"] and r["fp_build"] and r["fp_star"] in (None, True)
        print("fix [%s %d]: метка правила = метка генератора %s; = метка f dre_dx_feat %s; = метка в `build` %s%s; «верх» на S %.3f"
              % (kind, PRE[kind], r["fp_gen"], r["fp_feat"], r["fp_build"], "" if r["fp_star"] is None else "; = ℓ* мира %s" % r["fp_star"], r["top_share"]))
        bad += [] if ok else ["неподвижная точка меток нарушена (%s)" % kind]
    d, tp, Y = _toy()
    L, g = RULE.labels(d, tp, Y), SYN.gen_labels(d, tp, np.where(np.isnan(Y), np.nan, Y))
    exp = np.zeros(len(d), bool)
    exp[[62, 64]] = True
    ans = {0: "нет RV_d", 41: "нет RV_d", 61: "мало истории", 63: "не верх", 74: "нет RV_d"}
    ok = bool(np.array_equal(L["top"], exp)) and bool(np.array_equal(g, exp)) and all(L["lab"][i] == v for i, v in ans.items())
    ok = ok and int(L["n_hist"][61]) == 59 and int(L["n_hist"][62]) == 60 and float(L["q"][62]) == 1.0 and float(L["rv_d"][62]) == 2.0
    print("fix: известный ответ правила на коротком ряду (75 дат; история 59/60, равенство порогу, пропуск RV_d, дата без пары): «верх» только 62, 64: %s" % ok)
    return bad + ([] if ok else ["известный ответ правила на коротком ряду не сошёлся"])


def k_nest() -> list:
    D, bad = _D(), []
    w9, n = D["F0"], len(D["F0"])
    Y0 = _W("null")["Y"]
    Ds = KS.with_rv(D, Y0)
    empty = lambda a: np.array([], int)  # noqa: E731
    F0 = {v: DW.assemble(Ds, v, DW.walk(Ds, v, pool=empty))["F"].to_numpy() for v in ("wdre", "wdrr")}
    R0 = RULE.build(D["d"], D["tp"], Y0, w9, F0["wdre"], F0["wdrr"])
    ok = all(_same(R0[k]["F"].to_numpy(), w9) for k in R0) and _same(F0["wdre"], w9) and _same(F0["wdrr"], w9)
    print("nest: пустой пул (DRe^syn = DRr^syn = W9) → RG-e = RG-r = RG-s = W9 побитно: %s" % ok)
    bad += [] if ok else ["пустой пул: ряды RG ≠ W9 побитно"]
    w = _W("hi")
    P, Y = w["P"], w["Y"]
    e, r, R = P["DRe"]["F"].to_numpy(), P["DRr"]["F"].to_numpy(), P["RG"]
    top = np.asarray(RULE.labels(D["d"], D["tp"], Y)["top"], bool)
    all_on, all_off = RULE.switch(np.ones(n, bool), e, w9)[0], RULE.switch(np.zeros(n, bool), e, w9)[0]
    ok = _same(all_on, e) and _same(all_off, w9)
    print("nest: метка «верх» везде → ряд = DRe^syn побитно, нигде → W9 побитно: %s" % ok)
    bad += [] if ok else ["switch: метка везде / нигде ≠ DRe / W9 побитно"]
    sh = np.r_[np.zeros(252, bool), top[:-252]]
    exp = {"RG-e": np.where(top, e, w9), "RG-r": np.where(top, r, w9), "RG-s": np.where(sh, e, w9)}
    src = {"RG-e": np.where(top, "DRe", "W9"), "RG-r": np.where(top, "DRr", "W9"), "RG-s": np.where(sh, "DRe", "W9")}
    ok = all(_same(R[k]["F"].to_numpy(), v) and list(R[k]["src"]) == list(src[k]) for k, v in exp.items()) and _same(R["RG-s"]["F"].to_numpy()[:252], w9[:252])
    print("nest: строки RG-e / RG-r / RG-s = копии выбранного ряда по независимой сборке (np.where, сдвиг срезом); первые 252 строки RG-s = W9 побитно: %s" % ok)
    bad += [] if ok else ["ряды RG ≠ независимой сборке или первые 252 строки RG-s ≠ W9"]
    cols = all(R[k]["d"].to_numpy().tobytes() == D["d"].tobytes() and R[k]["t_plus"].to_numpy().tobytes() == D["tp"].tobytes() and _same(R[k]["rv"].to_numpy(), Y) for k in R)
    again = DW.assemble(P["Ds"], "wdre", DW.walk(P["Ds"], "wdre"))["F"].to_numpy()
    print("nest: колонки d, t_plus, rv рядов RG = входам побитно: %s; DRe^syn = `assemble(walk)` побитно: %s" % (cols, _same(again, e)))
    return bad + ([] if cols and _same(again, e) else ["колонки d, t_plus, rv ≠ входам или DRe^syn ≠ assemble(walk)"])


def _rows(R: dict, i: int) -> list:
    return [(R[k]["label"].to_numpy(object)[: i + 1].tolist(), R[k]["src"].to_numpy(object)[: i + 1].tolist(), np.ascontiguousarray(R[k]["F"].to_numpy(float)[: i + 1]).tobytes()) for k in sorted(R)]


def k_pit() -> list:
    D, bad = _D(), []
    Y, _, _ = SYN.world_hi(D, PRE["pit"])
    P = SYN.path(D, Y)
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    rng = np.random.default_rng(PRE["pit"])
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        ft, fd = D["tp"] > ds, D["d"] > ds
        C = dict(D, F0=D["F0"].copy(), Z={k: z.copy() for k, z in D["Z"].items()})
        Yc = Y.copy()
        Yc[ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        Pc = SYN.path(C, Yc)
        ok = _rows(Pc["RG"], i) == _rows(P["RG"], i) and all(_same(Pc[k]["F"].to_numpy()[: i + 1], P[k]["F"].to_numpy()[: i + 1]) for k in ("DRe", "DRr"))
        k = np.flatnonzero(D["tp"] == ds)
        Y2 = Y.copy()
        if len(k):
            Y2[k[0]] *= 50.0
        P2 = SYN.path(D, Y2)
        earlier = _rows(P2["RG"], i - 1) == _rows(P["RG"], i - 1) and _same(P2["DRe"]["F"].to_numpy()[:i], P["DRe"]["F"].to_numpy()[:i])
        chg = bool(len(k)) and P2["RG"]["RG-e"]["label"].to_numpy(object)[i] != P["RG"]["RG-e"]["label"].to_numpy(object)[i]
        print("pit: d* = %s — label, src, F трёх рядов и F DRe, DRr на строках ≤ d* побитно при порче Y (t⁺ > d*), W9 и x (d > d*): %s; порча RV_d* не меняет строки до d*: %s (метка d* изменилась: %s)"
              % (pd.Timestamp(ds).date(), ok, earlier, chg))
        bad += [] if ok and earlier else ["PIT пути нарушен при d* = %s" % pd.Timestamp(ds).date()]
    xi, m = SYN.xi_of(PRE["pit"]), 1000
    xi2 = xi.copy()
    xi2[m:] = rng.standard_normal(len(xi) - m)
    a, b = SYN.gen_hi(D, xi), SYN.gen_hi(D, xi2)
    ok = all(_same(x[:m], y[:m]) for x, y in zip(a[::2], b[::2])) and np.array_equal(a[1][:m], b[1][:m]) and not _same(a[0][m:], b[0][m:])
    print("pit: изменение ξ_j при j ≥ %d не меняет Y, μ, ℓ* строк < %d побитно (генератор треугольный): %s; c = %.6f не зависит от реализации" % (m, m, ok, SYN.c_hi(D)))
    bad += [] if ok else ["генератор: ξ_j (j ≥ m) меняет Y_{<m}"]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in ("wdre", "wdrr"):
        try:
            DW.walk(KS.with_rv(D, Y), v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем: True" % DW.VARS[v]["id"])
    return bad


def k_level() -> list:
    from models_v2.s18 import ws_walk as SW
    bad = []
    for kind in ("null", "hi", "all", "lat"):
        w = _W(kind)
        Ds = w["P"]["Ds"]
        bad += ["[%s] %s" % (kind, x) for x in w["rec"]["prop"]]
        for nm, pk in (("DRe^syn", "parts_e"), ("DRr^syn", "parts_r")):
            print("level [%s %d] %s" % (kind, PRE[kind], SW._summary(nm, SW.levels(Ds, w["P"][pk]))))
    return bad


def k_seeds() -> list:
    D, bad = _D(), []
    for f in (SYN.world_null, SYN.world_all, SYN.world_hi, SYN.world_lat):
        for s in (42400, 42450, 42499):
            try:
                f(D, s)
                bad.append("%s(seed %d) без admit не отказан" % (f.__name__, s))
            except SystemExit:
                pass
    ok = _same(SYN.world_null(D, 42400, admit=True), KS.null(D, 42400))
    bad += _cfg_bad(CFG["smoke"], *DEV, "smoke") + _cfg_bad(CFG["lock"], *DEV, "lock") + _cfg_bad(CFG["admit"], *ADM, "admit")
    allx = [s for nm in ("smoke", "lock") for v in CFG[nm].values() for s in v]
    bad += [] if len(set(allx)) == len(allx) and not set(allx) & {s for v in CFG["admit"].values() for s in v} else ["seeds smoke/lock/admit пересекаются"]
    print("seeds: миры отказывают для 42400…42499 без admit=True; с admit=True null считается: %s; smoke 42110…42189 и lock 42190…42194 ⊂ 42100…42199, admit 42400…42489, без пересечений: %s" % (ok, not bad))
    return bad + ([] if ok else ["admit=True не пропускает seed допуска"])


def _cfg_bad(cfg: dict, lo: int, hi: int, nm: str) -> list:
    return ["%s: seed %d вне %d…%d" % (nm, s, lo, hi) for v in cfg.values() for s in v if not lo <= s <= hi]


def _tree(name: str):
    return ast.parse((ROOT / "models_v2/s18" / name).read_text(encoding="utf-8"))


def _is_sub(n, key: str) -> bool:
    return isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == key


def k_scan() -> list:
    bad = []
    if not (ROOT / "models_v2/s18/drg_rule.py").exists():
        return ["нет drg_rule.py"]
    for n in ast.walk(_tree("drg_rule.py")):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
            bad += ["drg_rule импортирует %s" % x for x in names if any(s in x for s in ("dre_dx", "drg_syn", "drg_eval"))]
        if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("__import__", "import_module"):
            bad.append("drg_rule: динамический импорт")
    for nm in ("drg_syn.py", "drg_syn_chk.py"):
        t = _tree(nm)
        bad += ["%s: обращение к D[\"x\"][\"rv\"]" % nm for n in ast.walk(t) if _is_sub(n, "rv") and _is_sub(n.value, "x")]
        bad += ["%s: np.roll / ffill" % nm for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr in ("roll", "ffill", "bfill")]
    gen = ("_lab_i", "gen_labels", "_tri", "gen_hi", "gen_lat", "xgen", "c_hi", "g_hi", "xi_of")
    for n in ast.walk(_tree("drg_syn.py")):
        if isinstance(n, ast.Attribute) and n.attr in ("read_parquet", "read_csv"):
            bad.append("drg_syn: чтение файла (значения W15-DR* не читаются)")
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "W15-DR" in n.value:
            bad.append("drg_syn: ссылка на W15-DR* (%r)" % n.value[:30])
        if isinstance(n, ast.FunctionDef) and (n.name in gen or n.name.startswith("world_")):
            bad += ["drg_syn.%s: генератор зовёт drg_rule (слепота к ошибке правила, № 196)" % n.name for x in ast.walk(n) if isinstance(x, ast.Name) and x.id == "RULE"]
    print("scan: drg_rule не импортирует dre_dx*, drg_syn*, drg_eval*; drg_syn и drg_syn_chk не обращаются к D[\"x\"][\"rv\"], не читают W15-DRe/DRr; генератор не зовёт drg_rule: %s" % (not bad))
    return bad


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    got = {x.get("id"): x.get("role", "main") for x in r.get("rows", [])}
    card = r.get("card_sha256") == _sha(OUTD / "CARD.md")
    try:
        RW2.rows_roles(r, _sha(p), "RG")
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "RG" and got == ROLES and card and not parse
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора: %s" % (r.get("team"), len(got), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, ROLES, parse)]


CHECKS = dict(inputs=k_inputs, frame=k_frame, nest=k_nest, fix=k_fix, pit=k_pit, level=k_level, seeds=k_seeds, scan=k_scan, reg=k_reg)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        out[k] = f()
        print("%s: %s" % (k, "ok" if not out[k] else "FAIL " + "; ".join(out[k])), flush=True)
    return out


def syn(cfg: dict, admit: bool = False) -> tuple:
    return SYN.syn(_D(), cfg, admit)


def freeze(path: Path, out: Path, lock: Path) -> dict:
    if path.exists() or out.exists() or lock.exists():
        raise SystemExit("%s, %s или %s уже есть — заморозка одна, повтор отказан" % (path.name, out.name, lock.name))
    rec = {"v": "drg-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": _shas()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s: файлов %d, входов %d, модулей и входов замыкания %d" % (path.name, len(rec["sha256"]["files"]), len(rec["sha256"]["inputs"]), len(rec["sha256"]["closure"])))
    return rec


def frozen_bad(path: Path) -> list:
    if not path.exists():
        return ["нет %s (заморозка до допуска)" % path.name]
    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()
    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "inputs", "closure") for k in sorted(set(fr.get(g, {})) | set(now[g])) if fr.get(g, {}).get(k) != now[g].get(k)]


def _seeds_rec(cfg: dict) -> dict:
    return {k: ([v[0], v[-1]] if v else []) for k, v in cfg.items()}


def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:
    """Единственный допуск. До замка: FREEZE есть и sha каждого файла, входа и модуля = FREEZE; нет замка и результата. Замок — до первого расчёта, не снимается."""
    fb = frozen_bad(frz)
    if fb:
        raise SystemExit("заморозка не сверяется — допуск отказан до замка: %s" % "; ".join(fb[:5]))
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    t0 = time.time()
    lock.write_text(json.dumps({"v": "drg-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": _seeds_rec(cfg), "sha256": _shas()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name, frz.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items() if v})
    b, res = syn(cfg, admit=True)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "drg-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "elapsed_sec": round(time.time() - t0, 1), "admitted": ok, "fail": {k: x for k, x in bad.items() if x},
           "read_only": ro, "sha256": _shas(), "seeds": _seeds_rec(cfg), "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение: %s; записан %s; admit: %s" % (ro, out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Заморозка, замок и единственность на временных путях scratchpad `rg/lock/` (seeds `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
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
    rec["sha256"]["files"][next(iter(rec["sha256"]["files"]))] = "0" * 64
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
    bad += [] if lk["v"] == "drg-lock-1" and lk["seeds"]["null"] == [42190, 42192] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if r1["v"] == "drg-admit-1" and "null_RGe" in r1["result"] and "hi" in r1["result"] else ["содержимое результата"]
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
    live = FREEZE.exists() or ADMIT.exists() or LOCK.exists()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые FREEZE.json / ADMIT.* существуют: %s" % (rc, order == [True], live))
    return bad + (["боевой FREEZE.json или ADMIT.* существует"] if live else [])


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
    key = "lock" if mode == "lock-test" else mode
    if key in CFG and _cfg_bad(CFG[key], *DEV, key):
        raise SystemExit("режим %s: seeds вне 42100…42199 — отказ" % mode)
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
    print("только чтение (sha реестра и ключей, rck, рядов W9/X и W15/DR, документов RG кроме FREEZE/ADMIT.* и GATES*; выходов RG нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
