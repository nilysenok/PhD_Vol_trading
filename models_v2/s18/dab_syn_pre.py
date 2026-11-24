"""AB: проверки до фиксации `--pre` (карточка `docs/otchety/harj_struct/DRE/AB/CARD.md` разд. 9; гейты `AB/GATES_KB.md`), общие константы и CFG (seeds — `AB/SEEDS.md`).
Выделен из `dab_syn_chk` (лимит 500 строк); `dab_syn_chk` реэкспортирует `CFG`, `PRE`. Реальная RV не читается: `inputs` сверяет sha и колонки d, t⁺, F, src сохранённых копий (потерь нет).
Проверки: inputs, frame, nest, grad, kkt, norm, fix, pit, seeds, scan, reg (seeds разработки 49800…49807). Миры на seeds `PRE` считаются один раз, в процессах."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import dab_core as C  # noqa: E402
from models_v2.s18 import dab_reg as RGS  # noqa: E402
from models_v2.s18 import dab_rule as DR  # noqa: E402
from models_v2.s18 import dab_syn as SY  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402

ROOT = DR.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/DRE/AB"
DEV, ADM = (49800, 49899), (50100, 50199)
PRE = dict(w0=49800, wab=49801, pit=49802, wa=49803, wb=49804, wc=49805, wabm=49806, check=49807)
CFG = {
    "admit": dict(w0=tuple(range(50100, 50150)), wab=tuple(range(50150, 50170)), wa=tuple(range(50170, 50175)), wb=tuple(range(50175, 50180)), wc=tuple(range(50180, 50185)), wabm=tuple(range(50185, 50190))),
    "smoke": dict(w0=tuple(range(49810, 49860)), wab=tuple(range(49860, 49880)), wa=tuple(range(49880, 49885)), wb=tuple(range(49885, 49890)), wc=tuple(range(49890, 49895)), wabm=tuple(range(49895, 49898))),
    "lock": dict(w0=(49898,), wab=(49899,)),
}
PROCS = 6          # не больше 6 процессов; результат от числа процессов не зависит (G4)
ROLES = {"AB-j": "main", "AB-a": "ctrl", "AB-b": "ctrl", "AB-c": "ctrl"}
SHA_IN = {      # входы CARD разд. 5
    "data/regen/harj_struct/R/rck.parquet": "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81",
    "data/regen/harj_struct/W9/X/W9-U1n.parquet": "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313",
    "data/regen/harj_struct/W8/U/W8-U1.parquet": "2a37fcb4e6af0bc1c0292cfc78fa6f65949a9deeb8e72750d2ffb83726e2497b",
    "data/regen/harj_struct/W1/A/W1-A1.parquet": "6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65",
    "data/regen/harj_struct/W6/Q/W6-Q2.parquet": "7f744becc09cf13ddad4e85908d4d66dab24bfd72fa8b2bf35fdfe112eb19e87",
    "data/regen/harj_struct/W3/K/store/wk_store.npz": "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3",
    "data/regen/harj_struct/W15/DR/store/wdr_store.npz": "808ed3874bf299585824b4cf155909dea44346f5c21c59421c0b0d1be04dc734",
    "data/regen/harj_struct/W15/DR/W15-DRe.parquet": "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48",
    "data/regen/harj_struct/DRE/RG/RG-e.parquet": "f841590be69677387fb20ed69c07baa554f4568366299ea8537fd782802de79e",
    "docs/otchety/harj_struct/DRE/RG/RG_SERIES.json": "4be4a1a8d84c7380bc41b1096b2c0b48a7f5dd806cf8dd01de030df9f91bf972",
    "docs/otchety/harj_struct/DRE/RG/RG_MAIN.csv": "9e1470901b2facd1b75177851bfd9f4f4226549e30f5d0355e4c9db11449982f",
    "docs/otchety/harj_struct/DRE/DRE_HIST_T1.csv": "b021b1d7735ac10cfe4e86d4222bf6a0c4c2c1ff9073a5721b8319d5fd9eb29a",
    "docs/otchety/harj_struct/DRE/UE/UE_REPORT.md": "8c504aa45ed4cc049becc15a9108084147746aaf5104453305042fb7cbb01b4c",
    "models_v2/s18/wx_walk.py": "342e7bdcb13fd6e7d023bcba4b3db043c06a73dfd9fa4be5acf45fc31606cd49",
    "models_v2/s18/wu_walk.py": "8d045642c0c3122773e7eb924bebf7ee65237ce07fdd043d480016f918ed290a",
    "models_v2/s18/wk_walk.py": "21a66757d634e8b7050aeb23171fe3516e42cc4578b4f0ac40123be890d18daf",
    "models_v2/s18/wk_data.py": "6eccd01a56102e3609e561b617ece3bd79c6f4a4b031f2bed56d1e3c58181c2a",
    "models_v2/s18/wk_model.py": "568de5f771317094570021f5a0091c5e348022a277622b6bbc5e8b9322689d7c",
    "models_v2/s18/wp_walk.py": "4a4e4136da1e3d8049861bf9e731b307b7169969edcb0c1f13932a8fcb5a55d5",
    "models_v2/s18/ws_model.py": "b27faa9e88155e3012f7a04f53154fd26f8f25875e96090b578a3160a3d53982",
    "models_v2/s18/wq_model.py": "52ab52836d9e509c313a284035daab5fa16908d1c07df06e43c92b33d3cc15af",
    "models_v2/s18/wdr_walk.py": "5f7c4007988ddd16e25b3831d9ac47273a34f3c7f32e4b524e32d83ee315badb",
    "models_v2/s18/wdr_data.py": "287ddbe821ac62dfb564cafaa2db70159a5b4bde7fef5ec7a98d2af3665e2d45",
    "models_v2/s18/drg_rule.py": "84490c28ac74687951d8bdb4f370c9531a9da6a2adc76586f115e30d975f4759",
    "models_v2/s18/drg_syn.py": "f24356b6b2e5cdb2415d3bc3775ba67c33209f9ea08d1fc9284d26839752f8cc",
    "models_v2/s18/b10_model.py": "bd8d84eb04df82270612372603e68407030a63116fbcf915e5b2f0ed650194be",
    "models_v2/s18/l_model.py": "6d878847aa775bce92e58ce3610215e3b5e37b7767e47172e8fd4a989cec978c",
    "models_v2/s18/r_loss.py": "3ae5c9b1af7e38e4025619db5a423c1724ba3b4b31bf50191e678da6b5bd783c",
    "models_v2/s18/r_walk.py": "9021113db1d3a0bbba1ac5e3d6526063db23bef23d45b651ab0a57cf07c362f6",
    "models_v2/s16/x1_ya_walk.py": "3d9f87b51272d7120610f198264f57e643dcbd77dd1076476fbe7b4422807447",
    "models_v2/s18/wk_syn.py": "4f1a6ea85f57deb4224e1df81cbca0b7b08c04beaf258357d252109d10cfff8f",
    "models_v2/s18/w15_eval.py": "ecd5ed38728c8ff9a91a187f8b675934689ab6c9ca169d47dc5c3f896bba3c3a",
    "models_v2/s18/w15_bound.py": "dafba06677639d42fd52320b905e78ce862863c97fff70872c0a05b24c92db66",
    "models_v2/s18/a_eval_stat.py": "74fb64773aafeb271784dfafd127176e665f1e8c605b6fed3b18f818413f6f5f",
    "models_v2/s18/a_eval_yr.py": "ab886f396bbe080075f0726ecd1dd3a76c08982cd16e6cc747a19b451600f471",
    "models_v2/s18/due_eval_t.py": "e3da8e8a8481a686729dfad7103baaacbfb938ad6123fc87c6525848d2df8769",
}
FILES_FIX = ["models_v2/s18/dab_%s.py" % f for f in ("core", "rule", "syn", "syn_pre", "syn_chk")] + ["docs/otchety/harj_struct/DRE/AB/%s" % f for f in ("CARD.md", "SEEDS.md", "STAT_PLAN.md", "REG.json")]
TOL, N_GRAD, H = 1e-7, 50, 1e-6
_C = {}


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _same(a, b) -> bool:
    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()


def _cfg_bad(cfg: dict, lo: int, hi: int, nm: str) -> list:
    return ["%s: seed %d вне %d…%d" % (nm, s, lo, hi) for v in cfg.values() for s in v if not lo <= s <= hi]


def _warm() -> dict:
    """Семь миров разработки (PRE) в процессах: имя -> (rec, keep)."""
    if "W" not in _C:
        names = ["w0", "wab", "wa", "wb", "wc", "wabm", "pit"]
        tasks = [(("wab" if n == "pit" else n), PRE[n], False, True) for n in names]
        _C["W"] = dict(zip(names, SY.evaluate_many(tasks, PROCS)))
    return _C["W"]


def _W(name: str) -> tuple:
    r, k = _warm()[name]
    if "error" in r:
        raise SystemExit("мир разработки %s (seed %d) отказал: %s" % (name, PRE[name], r["error"][:300]))
    return r, k


def _rge() -> pd.DataFrame:
    if "rge" not in _C:
        _C["rge"] = pd.read_parquet(ROOT / DR.INPUTS["RGe"][0], columns=["d", "t_plus", "F", "src"])
    return _C["rge"]


def k_inputs() -> list:
    bad = ["sha %s ≠ CARD разд. 5" % f for f, w in SHA_IN.items() if _sha(ROOT / f) != w]
    got = WDD.store_sha(WDD.get())
    print("inputs: sha входов разд. 5 (%d) = CARD: %s; склад wdr %s… = зафиксированному: %s" % (len(SHA_IN), not bad, got[:12], got == DW.STORE_SHA))
    bad += [] if got == DW.STORE_SHA else ["sha склада wdr ≠ зафиксированному"]
    rk = pd.read_parquet(ROOT / DR.INPUTS["rck"][0], columns=["d", "t_plus"])
    ok, F = True, {}
    for k in ("W9", "DRe", "RGe"):
        a = pd.read_parquet(ROOT / DR.INPUTS[k][0], columns=["d", "t_plus", "F"])
        F[k] = a["F"].to_numpy(float)
        ok = ok and all(DR._beq(DR._ns(a[c]), DR._ns(rk[c])) for c in ("d", "t_plus"))
    rg = _rge()
    pick = _same(F["RGe"], np.where(rg["src"].to_numpy(object) == "DRe", F["DRe"], F["W9"]))
    print("inputs: d, t⁺ рядов W9-U1n, W15-DRe, RG-e = rck побитно: %s; F RG-e = switch(src, DRe, W9) побитно: %s" % (ok, pick))
    return bad + ([] if ok and pick else ["d, t⁺ ≠ rck или F RG-e ≠ switch(src, DRe, W9)"])


def k_frame() -> list:
    D, bad = SY._D(), []
    top = _rge()["src"].to_numpy(object) == "DRe"
    p = lambda ok, msg: bad.append(msg) if not ok else None  # noqa: E731
    p(D["rv_nan"], "rv кадра не NaN")
    p(D["n"] == SY.N_D and D["tp_incr"], "не 2198 дат или t⁺ не возрастает строго")
    p(D["n_w"] == 75 and str(pd.Timestamp(D["first_w"]).date()) == "2020-08-03", "активных месяцев W9 / DR ≠ 75 или начало ≠ 2020-08-03")
    p(D["n_ab"] == 44 and str(pd.Timestamp(D["first_ab"]).date()) == "2023-04-03", "месяцев AB ≠ 44 или первый ≠ 2023-04-03")
    p(int(D["S"].sum()) == SY.N_S and int(D["inf"].sum()) == SY.N_INF and bool((D["inf"] == D["inf_core"]).all()), "S ≠ 918 или информативных ≠ 1548 или inf ядра ≠ собственному")
    p(int((D["S"] & top).sum()) == 143, "из S «верх» ≠ 143")
    p([str(pd.Timestamp(x).date()) for x in D["mask_w"]] == ["2022-04-29"] and len(D["mask_d"]) == 0, "маска W9 ≠ [2022-04-29] или маска DR не пуста")
    print("frame: дат %d; rv кадра NaN; месяцев W9 / DR %d с %s; месяцев AB %d с %s; S %d; информативных %d; из S «верх» %d; маска W9 %s, DR %d; t⁺ строго возрастает: %s"
          % (D["n"], D["n_w"], pd.Timestamp(D["first_w"]).date(), D["n_ab"], pd.Timestamp(D["first_ab"]).date(), int(D["S"].sum()), int(D["inf"].sum()), int((D["S"] & top).sum()), [str(pd.Timestamp(x).date()) for x in D["mask_w"]], len(D["mask_d"]), D["tp_incr"]))
    return bad


def _lme(h) -> float:
    m = float(np.max(h))
    return m + math.log(float(np.mean(np.exp(np.asarray(h) - m))))


def _ind(hT, hR, bT=None) -> np.ndarray:
    """Независимая формула N: clip(h_R; min, max по T) − ln mean_T e^{h_T}; bT — другой набор для границ и нормировки (мутант «от нейтральной точки»)."""
    b = hT if bT is None else bT
    return np.clip(hR, np.min(b), np.max(b)) - _lme(b)


def k_nest() -> list:
    D, bad = SY._D(), []
    Ms, top_r, rg = D["Ms"], _rge()["src"].to_numpy(object) == "DRe", _rge()
    p = C.path(Ms, top_r)
    ok = all(_same(p[k], pd.read_parquet(ROOT / DR.INPUTS[f][0], columns=["F"])["F"].to_numpy(float)) for k, f in (("W", "W9"), ("DRe", "DRe"), ("F", "RGe")))
    print("nest: W(0) = W9-U1n, DRe(0, 0) = W15-DRe, F(0, 0) = RG-e побитно на %d строках: %s" % (D["n"], ok))
    bad += [] if ok else ["вложение (0, 0): W / DRe / F ≠ архивным побитно"]
    r, kp = _W("wab")
    Y, RG = kp["Y"], kp["P"]["RG"]
    zero = lambda kind, pr: np.zeros(2 if kind == "j" else 1)  # noqa: E731
    for nm, kw in (("оценка ≡ 0", dict(x_of=zero)), ("пустой пул", dict(pool=lambda k: np.array([], int)))):
        fr = DR.build(D["d"], D["tp"], Y, Ms, **kw)
        e = all(_same(fr[i]["F"].to_numpy(float), RG) for i in SY.IDS)
        print("nest: %s → AB-j / AB-a / AB-b / AB-c = RG^syn побитно на всех %d строках: %s" % (nm, len(RG), e))
        bad += [] if e else ["вложение %s ≠ RG побитно" % nm]
    act = [m for m in Ms if m["act"]]
    d1 = d2 = 0.0
    for mo in (act[0], act[len(act) // 2], act[-1]):
        w, e = mo["W"], mo["D"]
        c = [j for j in range(7) if j not in SY.Z1_COLS]
        ind = _ind(w["QT"][:, c] @ w["th"][c], w["QR"][:, c] @ w["th"][c])
        d1 = max(d1, float(np.abs(C.ln_w(mo, -1.0)[0][w["okR"]] - ind).max()))
        d2 = max(d2, float(np.abs(C.ln_m(mo, -1.0)[0]).max()))
    print("nest: a = −1 → h_z1 выключен (ln W по независимой формуле без столбцов 1, 4): max |Δ| %.2e; b = −1 → M ≡ 1: max |ln M| %.2e" % (d1, d2))
    bad += [] if d1 <= 1e-12 and d2 == 0.0 else ["a = −1 / b = −1: выключение вклада не сошлось"]
    mo, Ym = act[3], Y
    pr = C.problem(Ms, mo["k"], Ym, kp["P"]["top"])
    pr["om"] = (0.0, 0.0, 0.0)
    x = C.fit("j", pr)["x"]
    print("nest: ω := 0 → параметры закреплены в 0: %s" % (not np.any(x)))
    return bad + ([] if not np.any(x) else ["ω = 0 не закрепил параметр в 0"])


def k_grad() -> list:
    D, bad = SY._D(), []
    r, kp = _W("wab")
    Ms, top, Y = D["Ms"], kp["P"]["top"], kp["Y"]
    act, rng, worst, kinks, nn = [m for m in Ms if m["act"]], np.random.default_rng(PRE["wab"]), 0.0, 0, 0
    for kind, npt, bd in (("j", N_GRAD, (-1, 1)), ("a", 5, (-1, 1)), ("b", 5, (-1, 1)), ("c", 5, (-0.5, 0.5))):
        pr = C.problem(Ms, act[len(act) // 2]["k"], Y, top)
        dim = 2 if kind == "j" else 1
        for _ in range(npt):
            x = rng.uniform(bd[0], bd[1], dim)
            g = C.objective(kind, x, pr)[1]
            num = np.array([(C.objective(kind, x + H * e, pr)[0] - C.objective(kind, x - H * e, pr)[0]) / (2 * H) for e in np.eye(dim)])
            err = np.abs(g - num) / np.maximum(np.maximum(np.abs(g), np.abs(num)), 1e-6)
            nn += 1
            if err.max() <= 1e-6:
                worst = max(worst, float(err.max()))
                continue
            i = int(np.argmax(err))
            e = np.eye(dim)[i]
            fw, bw = (C.objective(kind, x + 1e-7 * e, pr)[0] - C.objective(kind, x, pr)[0]) / 1e-7, (C.objective(kind, x, pr)[0] - C.objective(kind, x - 1e-7 * e, pr)[0]) / 1e-7
            ar, al = C.objective(kind, x + 1e-9 * e, pr)[1][i], C.objective(kind, x - 1e-9 * e, pr)[1][i]
            kinks += 1
            if not (abs(fw - ar) <= 2e-8 + 1e-6 * abs(ar) and abs(bw - al) <= 2e-8 + 1e-6 * abs(al)):
                bad.append("градиент %s: излом, односторонние производные ≠ ветвям (%.3e, %.3e)" % (kind, fw - ar, bw - al))
    print("grad: аналитический градиент против центрального численного (h = 1e-6) в %d случайных точках пределов (j — %d, a, b, c — по 5): max относительное расхождение вне изломов %.2e (≤ 1e-6); изломов: %d" % (nn, N_GRAD, worst, kinks))
    return bad + ([] if worst <= 1e-6 else ["градиент: расхождение %.2e > 1e-6" % worst])


def _viol(kind: str, x, pr: dict) -> float:
    """Независимая сверка условия оптимальности: односторонние и центральная производные по значению цели (не по коду оптимизатора). 0 — условие выполнено точно."""
    om, lim = pr["om"], {"j": (1.0, 1.0), "a": (1.0,), "b": (1.0,), "c": (0.5,)}[kind]
    w = {"j": om[:2], "a": om[:1], "b": om[1:2], "c": om[2:]}[kind]
    v = 0.0
    for i, (xi, wi, L) in enumerate(zip(np.atleast_1d(x), w, lim)):
        if wi == 0.0:
            continue
        e = np.eye(len(np.atleast_1d(x)))[i]
        f = lambda s: C.objective(kind, np.atleast_1d(x) + s * e, pr)[0]  # noqa: E731
        f0 = f(0.0)
        gf, gb = (f(H) - f0) / H, (f0 - f(-H)) / H
        v = max(v, max(0.0, -gf) if xi <= -L + 1e-12 else max(0.0, gb) if xi >= L - 1e-12 else min(abs((gf + gb) / 2), max(gb, -gf, 0.0)))
    return v


def k_kkt() -> list:
    D, bad = SY._D(), []
    for name in ("w0", "wab"):
        r, kp = _W(name)
        top, Y, fr, worst, nm = kp["P"]["top"], kp["Y"], kp["P"]["fr"], 0.0, 0
        for kind, i_, cols in (("j", "AB-j", ("a_hat", "b_hat")), ("a", "AB-a", ("a_hat",)), ("b", "AB-b", ("b_hat",)), ("c", "AB-c", ("c_hat",))):
            m = fr[i_][fr[i_]["active"]].drop_duplicates("refit")
            for ref, row in zip(m["refit"], m[list(cols)].to_numpy(float)):
                k = int(D["Ms"][0]["ctx"]["mon"][int(np.flatnonzero(D["d"] == pd.Timestamp(ref).to_datetime64())[0])])
                worst, nm = max(worst, _viol(kind, row, C.problem(D["Ms"], k, Y, top))), nm + 1
        print("kkt [%s %d]: четыре ряда, месяцев-оценок %d; наибольшее нарушение условия оптимальности (своя формула, односторонние производные) %.2e (допуск %.0e)" % (name, PRE[name], nm, worst, TOL))
        bad += [] if worst <= TOL else ["KKT %s: нарушение %.2e > %.0e" % (name, worst, TOL)]
    r, kp = _W("wab")
    act = [m for m in D["Ms"] if m["act"]]
    sp = []
    for mo in (act[0], act[len(act) // 2], act[-1]):
        f = C.fit("j", C.problem(D["Ms"], mo["k"], kp["Y"], kp["P"]["top"]))
        fs = [v for v, okk in zip(f["f_starts"], f["ok_starts"]) if okk]
        sp.append(max(fs) - min(fs))
    print("kkt: перезапуски (j, три месяца, wab): max |Δf| между стартами %s" % ["%.2e" % v for v in sp])
    return bad


def k_norm() -> list:
    D, bad, dm = SY._D(), [], 0.0
    r, kp = _W("wab")
    act, worst, mut = [m for m in D["Ms"] if m["act"]], 0.0, 1.0
    for mo in (act[0], act[len(act) // 2], act[-1]):
        w, e, c = mo["W"], mo["D"], mo["ctx"]
        th = np.array(w["th"], float, copy=True)
        th0 = th.copy()
        th[[1, 4]] *= 1.6
        ref = _ind(w["QT"] @ th, w["QR"] @ th)
        worst = max(worst, float(np.abs(C.ln_w(mo, 0.6)[0][w["okR"]] - ref).max()), float(np.abs(C.ln_m(mo, 0.6)[0][e["okR"]] - _ind(e["XT"] @ (1.6 * e["th"]), e["XR"] @ (1.6 * e["th"]))).max()))
        mw = _ind(w["QT"] @ th, w["QR"] @ th, w["QT"] @ th0)
        me = _ind(e["XT"] @ (1.6 * e["th"]), e["XR"] @ (1.6 * e["th"]), e["XT"] @ e["th"])
        mut = min(mut, max(float(np.abs(mw - ref).max()), float(np.abs(me - _ind(e["XT"] @ (1.6 * e["th"]), e["XR"] @ (1.6 * e["th"]))).max())))
        dm = max(dm, float(c["tp"][mo["P"]].max() > c["d"][mo["a0"]]))
    print("norm: при a = b = 0,6 границы min_T, max_T и m_T по T месяца = независимый пересчёт (max |Δ| %.2e ≤ 1e-12); мутант «нормировка от (0, 0)» отличается (min по месяцам max |Δ| %.2e > 1e-6); пул t⁺ ≤ D: %s" % (worst, mut, dm == 0))
    return bad + ([] if worst <= 1e-12 and mut > 1e-6 and dm == 0 else ["нормировка при (a, b) ≠ независимому пересчёту или мутант не отличается"])


def _toy() -> tuple:
    """3 месяца × 2 строки: состояния и коэффициенты — фиксированные числа (default_rng(7))."""
    rng = np.random.default_rng(7)
    n, ctx = 6, dict(mon=np.repeat([0, 1, 2], 2), inf=np.ones(6, bool), FA=np.array([1.0, 1.5, 0.8, 2.0, 1.2, 0.9]), n=6, z0=None, tp=None, d=None)
    ctx["lnFA"] = np.log(ctx["FA"])
    Ms = []
    for k in range(3):
        QT, QR, th, XT, XR, td = rng.normal(0, 1, (5, 7)), rng.normal(0, 1.4, (2, 7)), rng.normal(0, 0.3, 7), rng.normal(0, 1, (5, 2)), rng.normal(0, 1.4, (2, 2)), rng.normal(0, 0.3, 2)
        Ms.append(dict(k=k, a0=2 * k, b0=2 * k + 2, P=np.arange(2 * k), ctx=ctx, n_inf=2 * k, act=True,
                       W=dict(okR=np.ones(2, bool), QT=QT, QR=QR, th=th, gT=QT[:, [1, 4]] @ th[[1, 4]], gR=QR[:, [1, 4]] @ th[[1, 4]]),
                       D=dict(okR=np.ones(2, bool), XT=XT, XR=XR, th=td, kT=XT @ td, kR=XR @ td)))
    return Ms, np.array([False, True, True, False, True, False])


def _hand(Ms: list, top, a: float, b: float) -> np.ndarray:
    """Ручной расчёт F строки на чистом Python: θ(a), h = Q θ, обрезка по T, m_T, ветки."""
    out = []
    for mo in Ms:
        th = [float(v) for v in mo["W"]["th"]]
        th[1], th[4] = th[1] * (1 + a), th[4] * (1 + a)
        hT = [sum(q * t for q, t in zip(r, th)) for r in mo["W"]["QT"]]
        hR = [sum(q * t for q, t in zip(r, th)) for r in mo["W"]["QR"]]
        t2 = [(1 + b) * float(v) for v in mo["D"]["th"]]
        kT = [sum(q * t for q, t in zip(r, t2)) for r in mo["D"]["XT"]]
        kR = [sum(q * t for q, t in zip(r, t2)) for r in mo["D"]["XR"]]
        for j in range(2):
            lw = min(max(hR[j], min(hT)), max(hT)) - math.log(sum(math.exp(v) for v in hT) / len(hT))
            lm = min(max(kR[j], min(kT)), max(kT)) - math.log(sum(math.exp(v) for v in kT) / len(kT))
            i = mo["a0"] + j
            out.append(mo["ctx"]["FA"][i] * math.exp(lw) * (math.exp(lm) if top[i] else 1.0))
    return np.array(out)


def k_fix() -> list:
    D, bad = SY._D(), []
    for name in ("w0", "wab", "wa", "wb", "wc", "wabm"):
        try:
            r = _W(name)[0]
        except SystemExit as e:
            bad.append(str(e))
            continue
        ok = all(r["fp"].values()) and r["fin"] and (not r["rg"] or name not in ("w0", "wab"))
        print("fix [%s %d]: неподвижная точка (метки пути = ℓ %s; RG^syn = RG^gen %s; F(a*, b*) пути = μ %s) на %d строках; A-RG: %s; F конечен: %s" % (name, PRE[name], r["fp"]["lab"], r["fp"]["RG"], r["fp"]["mu"], D["n"], not r["rg"], r["fin"]))
        bad += [] if ok else ["неподвижная точка / A-RG / A-F нарушены (%s): %s %s" % (name, r["fp"], r["rg"][:2])]
    Ms, top = _toy()
    ok = True
    for a, b in ((0.0, 0.0), (0.75, 0.75), (-0.5, 0.3), (0.2, -0.9)):
        hand = _hand(Ms, top, a, b)
        got = C.path(Ms, top, {mo["k"]: (a, b) for mo in Ms})["F"]
        lw, lm = SY.gen_ln(Ms, a, b)
        own = Ms[0]["ctx"]["FA"] * np.exp(lw) * np.where(top, np.exp(lm), 1.0)
        bit = all(_same(SY.gen_ln(Ms, a, b)[0][mo["a0"]:mo["b0"]], C.ln_w(mo, a)[0]) and _same(SY.gen_ln(Ms, a, b)[1][mo["a0"]:mo["b0"]], C.ln_m(mo, b)[0]) for mo in Ms)
        ok = ok and bool(np.allclose(hand, got, rtol=1e-12, atol=0) and np.allclose(hand, own, rtol=1e-12, atol=0) and bit)
    print("fix: известный ответ на 3 месяцах вручную (θ(a), обрезка по T, m_T, ветки) = путь `dab_core` = генератор (4 точки (a, b)); генератор побитно = ядру: %s" % ok)
    return bad + ([] if ok else ["известный ответ на коротком ряду не сошёлся"])


def _cols(fr: dict, i: int) -> list:
    return [np.ascontiguousarray(fr[k][c].to_numpy(np.float64)[: i + 1]).tobytes() for k in fr for c in ("F", "a_hat", "b_hat", "c_hat")]


def _corrupt(D: dict, i: int, rng) -> tuple:
    ds, Ms = D["d"][i], D["Ms"]
    c0 = Ms[0]["ctx"]
    fd, FA2 = D["d"] > ds, c0["FA"].copy()
    FA2[fd] *= np.exp(rng.normal(0, 1.0, int(fd.sum())))
    ctx, kst, out = dict(c0, FA=FA2, lnFA=np.log(FA2), z0=None), int(c0["mon"][i]), []
    for mo in Ms:
        m2 = dict(mo, ctx=ctx)
        if mo["k"] > kst and mo["W"] is not None:
            w, e = mo["W"], mo["D"]
            QT, QR, th = w["QT"] * np.exp(rng.normal(0, 0.3, w["QT"].shape)), w["QR"] * np.exp(rng.normal(0, 0.3, w["QR"].shape)), w["th"] + rng.normal(0, 0.05, 7)
            XT, XR, td = e["XT"] * np.exp(rng.normal(0, 0.3, e["XT"].shape)), e["XR"] * np.exp(rng.normal(0, 0.3, e["XR"].shape)), e["th"] + rng.normal(0, 0.05, 2)
            m2["W"] = dict(w, QT=QT, QR=QR, th=th, gT=QT[:, [1, 4]] @ th[[1, 4]], gR=QR[:, [1, 4]] @ th[[1, 4]])
            m2["D"] = dict(e, XT=XT, XR=XR, th=td, kT=XT @ td, kR=XR @ td)
        out.append(m2)
    return out, fd


def k_pit() -> list:
    D, bad = SY._D(), []
    r, kp = _W("pit")
    Y0, fr0, top = kp["Y"], kp["P"]["fr"], kp["P"]["top"]
    rng, act = np.random.default_rng(PRE["pit"]), [m["a0"] for m in D["Ms"] if m["act"]]
    sub = ("AB-j", "AB-c")
    base = {k: fr0[k] for k in sub}
    for i in (act[10] + 5, act[35] + 3):
        ds = D["d"][i]
        Ms2, _ = _corrupt(D, i, rng)
        Yc = Y0.copy()
        ft = D["tp"] > ds
        Yc[ft] *= np.exp(rng.normal(0, 1.5, int(ft.sum())))
        fc = DR.build(D["d"], D["tp"], Yc, Ms2, kinds=sub)
        ok = _cols(fc, i) == _cols(base, i)
        k = np.flatnonzero(D["tp"] == ds)
        Y2 = Y0.copy()
        Y2[k[0]] *= 0.01 if top[i] else 100.0
        f2 = DR.build(D["d"], D["tp"], Y2, D["Ms"], kinds=("AB-j",))["AB-j"]
        earlier = _cols({"AB-j": f2.iloc[:i]}, i - 1) == _cols({"AB-j": base["AB-j"].iloc[:i]}, i - 1)
        chg = bool(f2["top"].to_numpy(bool)[i] != top[i] and not _same(f2["F"].to_numpy(float)[i: i + 1], base["AB-j"]["F"].to_numpy(float)[i: i + 1]))
        print("pit: d* = %s — F, â, b̂, ĉ строк ≤ d* побитно при порче Y (t⁺ > d*), F_A, коэффициентов и состояний (d > d*, месяцы > месяца d*): %s; порча RV_d* не меняет более ранние строки: %s; метку и F строки d* меняет: %s"
              % (pd.Timestamp(ds).date(), ok, earlier, chg))
        bad += [] if ok and earlier and chg else ["PIT пути нарушен при d* = %s" % pd.Timestamp(ds).date()]
    xi, m = SY.xi_of(PRE["pit"]), 1000
    xi2 = xi.copy()
    xi2[m:] = rng.standard_normal(len(xi) - m)
    a, b = SY.gen(D, xi, 0.75, 0.75), SY.gen(D, xi2, 0.75, 0.75)
    ok = all(_same(a[k][:m], b[k][:m]) for k in ("Y", "mu", "RG")) and np.array_equal(a["lab"][:m], b["lab"][:m]) and not _same(a["Y"][m:], b["Y"][m:])
    print("pit: изменение ξ_j при j ≥ %d не меняет Y, μ, RG^gen, ℓ строк < %d побитно (генератор треугольный): %s" % (m, m, ok))
    bad += [] if ok else ["генератор: ξ_j (j ≥ m) меняет строки < m"]
    try:
        DR.build(D["d"], D["tp"], Y0, D["Ms"], pool=lambda k: np.append(D["Ms"][k]["P"], D["Ms"][k]["a0"]))
        bad.append("мутант «закрыто + 1» не отказан")
    except SystemExit:
        print("pit: мутант пула «закрыто + 1» отказан сторожем: True")
    return bad


def k_seeds() -> list:
    D, bad = SY._D(), []
    for kind in SY.KINDS:
        for s in (50100, 50150, 50199):
            try:
                SY.world(D, kind, s)
                bad.append("world(%s, seed %d) без admit не отказан" % (kind, s))
            except SystemExit:
                pass
    ok = bool(np.isfinite(SY.world(D, "w0", 50100, admit=True)[0]).all())
    bad += _cfg_bad(CFG["smoke"], *DEV, "smoke") + _cfg_bad(CFG["lock"], *DEV, "lock") + _cfg_bad(CFG["admit"], *ADM, "admit") + _cfg_bad({"pre": tuple(PRE.values())}, *DEV, "pre")
    allx = [s for nm in ("smoke", "lock") for v in CFG[nm].values() for s in v] + list(PRE.values())
    bad += [] if len(set(allx)) == len(allx) and not set(allx) & {s for v in CFG["admit"].values() for s in v} else ["seeds pre/smoke/lock/admit пересекаются"]
    print("seeds: миры отказывают для 50100…50199 без admit=True; с admit=True w0 считается: %s; pre/smoke/lock ⊂ 49800…49899, admit 50100…50189, без пересечений: %s" % (ok, not bad))
    return bad + ([] if ok else ["admit=True не пропускает seed допуска"])


def _tree(name: str):
    return ast.parse((ROOT / "models_v2/s18" / name).read_text(encoding="utf-8"))


def k_scan() -> list:
    bad, banned = [], ("dab_syn", "dab_eval", "dab_doc", "due_", "drg_syn", "drg_eval", "dre_dx", "dre_orc")
    for nm in ("dab_core.py", "dab_rule.py"):
        for n in ast.walk(_tree(nm)):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                bad += ["%s импортирует %s" % (nm, x) for x in [a.name for a in n.names] + [getattr(n, "module", None) or ""] if any(s in x for s in banned)]
            if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("__import__", "import_module"):
                bad.append("%s: динамический импорт" % nm)
    for nm in ("dab_syn.py", "dab_syn_pre.py", "dab_syn_chk.py"):
        t = _tree(nm)
        bad += ["%s: np.roll / ffill / bfill" % nm for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr in ("roll", "ffill", "bfill")]
        bad += ["%s: обращение к D[\"x\"][\"rv\"]" % nm for n in ast.walk(t) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == "rv" and isinstance(n.value, ast.Subscript)
                and isinstance(n.value.slice, ast.Constant) and n.value.slice.value == "x"]
    t = _tree("dab_syn.py")
    docs = {id(f.body[0].value) for f in ast.walk(t) if isinstance(f, (ast.Module, ast.FunctionDef)) and f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant)}
    for n in ast.walk(t):
        if isinstance(n, ast.Attribute) and n.attr in ("read_parquet", "read_csv", "read_text", "open", "load"):
            bad.append("dab_syn: чтение файла (значения W9-U1n, W15-DRe, RG-e не читаются)")
        if isinstance(n, ast.Constant) and id(n) not in docs and isinstance(n.value, str) and any(s in n.value for s in ("W15-DRe", "RG-e", "W9-U1n")):
            bad.append("dab_syn: ссылка на %r" % n.value[:30])
        if isinstance(n, ast.FunctionDef) and n.name in ("gen_ln", "gen", "xi_of"):
            bad += ["dab_syn.%s: генератор зовёт dab_core / dab_rule / drg_rule (слепота, № 196)" % n.name for x in ast.walk(n) if isinstance(x, ast.Name) and x.id in ("C", "DR", "GR")]
    print("scan: dab_core, dab_rule не импортируют dab_syn*, dab_eval*, dab_doc, due_*, drg_syn*, drg_eval*, dre_dx*, dre_orc*; dab_syn* не обращаются к D[\"x\"][\"rv\"], не читают файлов и значений W9-U1n / W15-DRe / RG-e; генератор не зовёт dab_core / dab_rule / drg_rule: %s" % (not bad))
    return bad


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
        rows, roles, sha = RGS.load_reg(DR.Paths(ROOT))
        parse = ""
    except (OSError, ValueError, SystemExit) as e:
        return ["REG.json: %s" % e]
    got = {x.get("id"): x.get("role") for x in r.get("rows", [])}
    ok = r.get("v") == "dab-reg-1" and r.get("team") == "AB" and got == ROLES and r.get("card_sha256") == _sha(OUTD / "CARD.md") and roles == ROLES
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор `dab_reg.load_reg`: ok" % (r.get("team"), len(got), got, r.get("card_sha256") == _sha(OUTD / "CARD.md")))
    return [] if ok else ["REG.json: v / команда / роли %s ≠ %s или card_sha256 ≠ CARD.md (%s)" % (got, ROLES, parse)]


CHECKS = dict(inputs=k_inputs, frame=k_frame, nest=k_nest, grad=k_grad, kkt=k_kkt, norm=k_norm, fix=k_fix, pit=k_pit, seeds=k_seeds, scan=k_scan, reg=k_reg)


def pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        try:
            out[k] = f()
        except SystemExit as e:
            out[k] = ["отказ: %s" % str(e)[:300]]
        print("%s: %s" % (k, "ok" if not out[k] else "FAIL " + "; ".join(out[k])), flush=True)
    return out
