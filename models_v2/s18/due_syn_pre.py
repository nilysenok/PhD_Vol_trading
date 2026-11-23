"""UE: проверки до фиксации `--pre` (карточка `docs/otchety/harj_struct/DRE/UE/CARD.md` разд. 8–9; гейты `UE/GATES_KB.md`), общие константы и CFG (seeds — `UE/SEEDS.md`).
Выделен из `due_syn_chk` (лимит 500 строк); `due_syn_chk` реэкспортирует `CFG`, `PRE`. Реальная RV t⁺ не считается: единственное чтение реального ряда — `inputs` (сверка сохранённых копий rv и F, потерь нет).
Проверки: inputs, frame, nest, kkt, fix, pit, seeds, scan, reg (seeds разработки 49300…49305)."""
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

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import due_rule as DU  # noqa: E402
from models_v2.s18 import due_syn as SY  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402

ROOT = WFD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/DRE/UE"
DEV, ADM = (49300, 49399), (49600, 49699)
PRE = dict(null=49300, ue=49301, pit=49302, rev=49303, c=49304, w0w=49305)
CFG = {
    "admit": dict(null=tuple(range(49600, 49650)), ue=tuple(range(49650, 49670)), rev=tuple(range(49670, 49680)), c=tuple(range(49680, 49690)), w0w=tuple(range(49690, 49695))),
    "smoke": dict(null=tuple(range(49310, 49360)), ue=tuple(range(49360, 49380)), rev=tuple(range(49380, 49385)), c=tuple(range(49385, 49390)), w0w=tuple(range(49390, 49395))),
    "lock": dict(null=(49395,), ue=(49396,), rev=(49397,), c=(), w0w=()),
}
ROLES = {"UE-x": "main", "UE-c": "ctrl", "UE-k": "ctrl"}
SHA_IN = {      # входы CARD разд. 4
    "data/regen/harj_struct/R/rck.parquet": "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81",
    "data/regen/harj_struct/W9/X/W9-U1n.parquet": "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313",
    "data/regen/harj_struct/W15/DR/W15-DRe.parquet": "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48",
    "data/regen/harj_struct/DRE/RG/RG-e.parquet": "f841590be69677387fb20ed69c07baa554f4568366299ea8537fd782802de79e",
    "docs/otchety/harj_struct/DRE/RG/RG_SERIES.json": "4be4a1a8d84c7380bc41b1096b2c0b48a7f5dd806cf8dd01de030df9f91bf972",
    "docs/otchety/harj_struct/DRE/RG/RG_MAIN.csv": "9e1470901b2facd1b75177851bfd9f4f4226549e30f5d0355e4c9db11449982f",
    "docs/otchety/harj_struct/DRE/DRE_HIST_T1.csv": "b021b1d7735ac10cfe4e86d4222bf6a0c4c2c1ff9073a5721b8319d5fd9eb29a",
    "docs/otchety/harj_struct/DRE/OR/OR_DAYS.csv": "4237d695c3c7e727afd5bb6fc49da5cf2f52a83e7311ecd374f07bb49c193168",
    "data/regen/harj_struct/W3/K/store/wk_store.npz": "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3",
    "docs/otchety/harj_x1/W5_DIAG.csv": "14765ed738972f3285f52ad6511791a8c6110e2d0c5ae4355f47233c09bbb459",
    "models_v2/s18/wdr_walk.py": "5f7c4007988ddd16e25b3831d9ac47273a34f3c7f32e4b524e32d83ee315badb",
    "models_v2/s18/wq_model.py": "52ab52836d9e509c313a284035daab5fa16908d1c07df06e43c92b33d3cc15af",
    "models_v2/s18/wk_model.py": "568de5f771317094570021f5a0091c5e348022a277622b6bbc5e8b9322689d7c",
    "models_v2/s18/ws_model.py": "b27faa9e88155e3012f7a04f53154fd26f8f25875e96090b578a3160a3d53982",
    "models_v2/s18/r_loss.py": "3ae5c9b1af7e38e4025619db5a423c1724ba3b4b31bf50191e678da6b5bd783c",
    "models_v2/s18/r_walk.py": "9021113db1d3a0bbba1ac5e3d6526063db23bef23d45b651ab0a57cf07c362f6",
    "models_v2/s16/x1_ya_walk.py": "3d9f87b51272d7120610f198264f57e643dcbd77dd1076476fbe7b4422807447",
    "models_v2/s18/wk_syn.py": "4f1a6ea85f57deb4224e1df81cbca0b7b08c04beaf258357d252109d10cfff8f",
    "models_v2/s18/drg_rule.py": "84490c28ac74687951d8bdb4f370c9531a9da6a2adc76586f115e30d975f4759",
    "models_v2/s18/drg_syn.py": "f24356b6b2e5cdb2415d3bc3775ba67c33209f9ea08d1fc9284d26839752f8cc",
    "models_v2/s18/w15_eval.py": "ecd5ed38728c8ff9a91a187f8b675934689ab6c9ca169d47dc5c3f896bba3c3a",
    "models_v2/s18/w15_bound.py": "dafba06677639d42fd52320b905e78ce862863c97fff70872c0a05b24c92db66",
    "models_v2/s18/a_eval_stat.py": "74fb64773aafeb271784dfafd127176e665f1e8c605b6fed3b18f818413f6f5f",
    "models_v2/s18/a_eval_yr.py": "ab886f396bbe080075f0726ecd1dd3a76c08982cd16e6cc747a19b451600f471",
    "models_v2/s18/dre_hist_t.py": "2e83d4d0286724d22647d07fb9eba7a9274be5bb9aa6ce70231e74c5f261fc71",
    "models_v2/s18/drg_eval_t.py": "684a79c52eaa391920befa225ab356809c685ed3445351130ddd7e0acac73a55",
}
FILES_FIX = ["models_v2/s18/due_rule.py", "models_v2/s18/due_syn.py", "models_v2/s18/due_syn_pre.py", "models_v2/s18/due_syn_chk.py"] + ["docs/otchety/harj_struct/DRE/UE/%s" % f for f in ("CARD.md", "SEEDS.md", "STAT_PLAN.md", "REG.json")]
TOL = 1e-12       # допуск KKT своей формулой (карточка разд. 9; `--pre` детерминирован — seeds 49300…49305, наибольшее нарушение 5,0e-13)
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = SY.frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _same(a, b) -> bool:
    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()


def _W(kind: str) -> dict:
    """Один мир на seeds разработки `PRE` с кэшем: Y, μ, g, P, rec."""
    if kind not in _C:
        keep = {}
        keep["rec"] = SY.evaluate(_D(), kind, PRE[kind], keep=keep)
        _C[kind] = keep
    return _C[kind]


def k_inputs() -> list:
    bad = []
    for f, w in SHA_IN.items():
        bad += [] if _sha(ROOT / f) == w else ["sha %s ≠ CARD разд. 4" % f]
    got = WDD.store_sha(WDD.get())
    print("inputs: sha входов разд. 4 (%d) = CARD: %s; склад wdr %s… = зафиксированному: %s" % (len(SHA_IN), not bad, got[:12], got == DW.STORE_SHA))
    bad += [] if got == DW.STORE_SHA else ["sha склада ≠ зафиксированному"]
    rk = pd.read_parquet(ROOT / "data/regen/harj_struct/R/rck.parquet", columns=["d", "t_plus", "rv"])     # две сохранённые копии одного входа, потерь нет
    rg = pd.read_parquet(ROOT / "data/regen/harj_struct/DRE/RG/RG-e.parquet", columns=["d", "t_plus", "rv", "F", "src"])
    w9 = pd.read_parquet(ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet", columns=["F"])["F"].to_numpy(float)
    de = pd.read_parquet(ROOT / "data/regen/harj_struct/W15/DR/W15-DRe.parquet", columns=["F"])["F"].to_numpy(float)
    same = all(DU._beq(DU._ns(rk[c]), DU._ns(rg[c])) for c in ("d", "t_plus")) and DU._beq(rk["rv"].to_numpy(float), rg["rv"].to_numpy(float))     # t_plus rck хранится в мс — сравнение в нс
    pick = _same(rg["F"].to_numpy(float), np.where(rg["src"].to_numpy(object) == "DRe", de, w9))
    print("inputs: d, t⁺, rv RG-e = rck побитно: %s; F RG-e = W9 или DRe по колонке src побитно: %s" % (same, pick))
    return bad + ([] if same and pick else ["RG-e: d, t⁺, rv ≠ rck или F ≠ копии W9 / DRe по src"])


def k_frame() -> list:
    D, bad = _D(), []
    p = lambda ok, msg: bad.append(msg) if not ok else None  # noqa: E731
    np_ = [str(pd.Timestamp(D["d"][i]).date()) for i in D["nopair"]]
    p(bool(np.isnan(D["rv"]).all()), "rv кадра не NaN")
    p(len(D["F0"]) == SY.N_D and D["tp_incr"], "не 2198 дат или t⁺ не возрастает строго")
    p(int(D["S"].sum()) == SY.N_S and D["n_act"] == SY.N_ACT and pd.Timestamp(D["first_act"]) == pd.Timestamp("2020-08-03"), "S ≠ 1548 или активных месяцев ≠ 75 или начало ≠ 2020-08-03")
    p(np_ == ["2018-01-03", "2022-04-29"] and D["multipair"] == 0, "даты без пары t⁺ = d ≠ [2018-01-03, 2022-04-29] или есть дубли пар")
    print("frame: дат %d; rv кадра NaN; S %d строк; активных месяцев %d с %s; t⁺ строго возрастает: %s; без пары сессии: %s" % (len(D["F0"]), int(D["S"].sum()), D["n_act"], pd.Timestamp(D["first_act"]).date(), D["tp_incr"], np_))
    return bad


def _eqRG(fr: dict, ids, RG) -> bool:
    return all(_same(fr[i]["F"].to_numpy(np.float64), RG) for i in ids)


def k_nest() -> list:
    D, bad, w = _D(), [], _W("ue")
    P, Y = w["P"], w["Y"]
    args, RG = (D["d"], D["tp"], Y, D["F0"], P["DRe"], P["RG"]), P["RG"]
    X = DU.xd(*args[:5])
    parts = DU.walk(pd.DataFrame({"d": D["d"], "t_plus": D["tp"]}), D["tp"], X["x"], Y / RG)
    low = sum(1 for _, _, r in parts if r["active"] and r["low"])
    print("nest: месяцев, где нижняя граница была бы действующей (m_T − 4 s_T > 0 или min z > 0): %d из %d активных" % (low, sum(1 for _, _, r in parts if r["active"])))
    cases = (("β̂ = 0", DU.build(*args, beta_of=lambda z, u, a: 0.0), ("UE-x", "UE-k")), ("ĉ = 0", DU.build(*args, c_of=lambda u, a: 0.0), ("UE-c",)),
             ("x ≡ 0", DU._core(*args, dict(X, x=np.zeros(len(D["d"])))), ("UE-x", "UE-k")), ("пустой пул", DU.build(*args, pool=lambda a: np.array([], int)), DU.IDS))
    for nm, fr, ids in cases:
        ok = _eqRG(fr, ids, RG)
        print("nest: %s → %s = RG^syn побитно на всех %d строках: %s" % (nm, "/".join(ids), len(RG), ok))
        bad += [] if ok else ["вложение %s: %s ≠ RG побитно" % (nm, ids)]
    return bad


def _kkt(kind: str) -> tuple:
    """Независимая сверка оптимума своей формулой f′(b) = mean[z(1 − U e^{−bz})] + 2·0,25·b (не `fit_point`). Возвращает (нарушение, β̂ > 0, ĉ > 0, месяцев)."""
    D, w = _D(), _W(kind)
    P, Y = w["P"], w["Y"]
    x, c, RG = P["UE"]["UE-x"], P["UE"]["UE-c"], P["RG"]
    X, worst, nb, nc, nm = x["x"].to_numpy(np.float64), 0.0, 0, 0, 0
    for a in YA.month_starts(D["x"]["d"]):
        Pl = RL.pool_of("CK", None, D["x"], a)
        if len(Pl) < 630:
            continue
        T = Pl[np.isfinite(X[Pl])]
        m, s = float(X[T].mean()), float(X[T].std(ddof=1))
        U = Y[T] / RG[T]
        b, ch = float(x["coef"].iloc[a]), float(c["coef"].iloc[a])
        nm += 1
        if s > 0:
            z = np.minimum(X[T], m + 4.0 * s) / s
            g = lambda t: float(np.mean(z * (1.0 - U * np.exp(-t * z))) + 0.5 * t)  # noqa: E731
            worst = max(worst, abs(g(b)) if b > 0 else max(0.0, -g(0.0)))
            nb += b > 0
        g1 = lambda t: float(np.mean(1.0 - U * np.exp(-t)) + 0.5 * t)  # noqa: E731
        worst = max(worst, abs(g1(ch)) if ch > 0 else max(0.0, -g1(0.0)))
        nc += ch > 0
    return worst, nb, nc, nm


def k_kkt() -> list:
    bad = []
    for kind in ("null", "ue", "rev", "c"):
        worst, nb, nc, nm = _kkt(kind)
        print("kkt [%s %d]: месяцев %d; β̂ > 0 в %d, ĉ > 0 в %d; наибольшее нарушение KKT %.2e (допуск %.0e)" % (kind, PRE[kind], nm, nb, nc, worst, TOL))
        bad += [] if worst <= TOL else ["KKT %s: нарушение %.2e > %.0e" % (kind, worst, TOL)]
    return bad


def _toy() -> tuple:
    """75 дат: t⁺_i = i + 1 (i < 40), t⁺_40 = 42, t⁺_i = i + 2 (i ≥ 41) — у дат 0 и 41 нет пары сессии; Y = 1 всюду, кроме заданных пар; W9 = 1, DRe = 1 всюду, кроме заданных пар."""
    base, n = np.datetime64("2020-01-01", "ns"), 75
    d = base + np.arange(n) * np.timedelta64(1, "D")
    tp = base + np.array([i + 1 if i < 40 else (42 if i == 40 else i + 2) for i in range(n)]) * np.timedelta64(1, "D")
    Y, W9, DRe = np.ones(n), np.ones(n), np.ones(n)
    Y[9], Y[19] = 0.5, 2.0                        # пары k = 9, 19 → даты 10, 20: RV_d < den → 0; RV_d > den
    DRe[19], Y[29], DRe[29] = 1.5, 2.0, 0.8       # k = 19: den = DRe = 1,5 → ln(2/1,5); k = 29 (дата 30): den = W9 = 1 → ln 2
    Y[72] = np.nan                                # k = 72 → дата 74: NaN (в конце: пропуск в истории метки отказал бы `labels`)
    return d, tp, Y, W9, DRe


def k_fix() -> list:
    bad = []
    for kind in ("null", "ue", "rev", "c"):
        r = _W(kind)["rec"]
        ok = all(r["fp"].values()) and not r["rg"] and r["fin"]
        print("fix [%s %d]: неподвижная точка (DRe^syn = DRe^gen %s; метка пути = ℓ %s; x пути = x^gen %s; RG^syn = RG^gen %s); A-RG: %s; F конечен: %s"
              % (kind, PRE[kind], r["fp"]["DRe"], r["fp"]["lab"], r["fp"]["x"], r["fp"]["RG"], not r["rg"], r["fin"]))
        bad += [] if ok else ["неподвижная точка / A-RG / A-F нарушены (%s): %s %s" % (kind, r["fp"], r["rg"][:2])]
    d, tp, Y, W9, DRe = _toy()
    n, X = len(d), DU.xd(d, tp, Y, W9, DRe)
    pair = {i: next((k for k in range(i) if tp[k] == d[i]), -1) for i in range(n)}      # независимо: пара по равенству t⁺ = d, k < i
    exp = np.full(n, np.nan)
    for i, k in pair.items():
        if k >= 0 and math.isfinite(Y[k]):
            exp[i] = max(0.0, math.log(Y[k] / max(W9[k], DRe[k])))
    gx = np.array([SY._x_i(d, tp, Y, W9, DRe, i) for i in range(n)])
    ok = bool(np.array_equal(np.isnan(exp), np.isnan(X["x"])) and np.allclose(exp[~np.isnan(exp)], X["x"][~np.isnan(exp)], rtol=0, atol=1e-15) and _same(gx, X["x"]))
    ok = ok and np.isnan(X["x"][[0, 41, 74]]).all() and X["x"][10] == 0.0 and X["x"][11] == 0.0 and abs(X["x"][20] - math.log(2 / 1.5)) < 1e-15 and abs(X["x"][30] - math.log(2.0)) < 1e-15
    ok = ok and X["den"][20] == 1.5 and X["den"][30] == 1.0 and int(X["k"][20]) == 19
    print("fix: известный ответ x на коротком ряду (75 дат; RV_d = den, RV_d < den, DRe > W9, DRe < W9, нет пары, NaN) = ручной расчёт = путь = генератор: %s (конечных %d, нулей %d)" % (ok, int(np.isfinite(X["x"]).sum()), int((X["x"] == 0).sum())))
    bad += [] if ok else ["известный ответ x на коротком ряду не сошёлся"]
    z = DU.zx([1.0, 2.0, 3.0], [0.0, 9.0])      # m = 2, s = 1, cap = 6: без обрезки; R выше max_T z = 3 → 3; без центрирования
    xt = [1.0] * 40 + [100.0]
    m = sum(xt) / len(xt)
    s = math.sqrt(sum((v - m) ** 2 for v in xt) / (len(xt) - 1))       # выброс (100 − m)/s ≈ 6 > 4: обрезка сверху, z = (m + 4 s)/s
    zc = DU.zx(xt, [0.0, 500.0])
    ok = bool(np.allclose(z["zT"], [1, 2, 3]) and np.allclose(z["zR"], [0, 3]) and z["m"] == 2.0 and z["s"] == 1.0 and abs(zc["zT"][-1] - (m + 4 * s) / s) < 1e-12 and abs(zc["zT"][0] - 1 / s) < 1e-12
              and zc["zR"][1] == zc["zmax"] and DU.zx([5.0, 5.0], [1.0])["s"] == 0.0 and (zc["zT"] >= 0).all())
    print("fix: z без центрирования, обрезка сверху (m + 4 s) и по диапазону пула (R ≤ max_T z), s = 0 → месяц без входа: %s" % ok)
    return bad + ([] if ok else ["z / обрезка не сошлись с ручным расчётом"])


def _rows(fr: dict, i: int) -> list:
    return [np.ascontiguousarray(fr[k][c].to_numpy(np.float64)[: i + 1]).tobytes() for k in DU.IDS for c in ("F", "x", "coef", "z", "s_T")]


def k_pit() -> list:
    D, bad = _D(), []
    w = _W("ue")
    Y0, W9, DRe, RG = w["Y"], D["F0"], w["P"]["DRe"], w["P"]["RG"]
    base = DU.build(D["d"], D["tp"], Y0, W9, DRe, RG)
    act = [a for a in YA.month_starts(D["x"]["d"]) if len(RL.pool_of("CK", None, D["x"], a)) >= 630]
    rng = np.random.default_rng(PRE["pit"])
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        ft, fd = D["tp"] > ds, D["d"] > ds
        Yc, Wc, Dc = Y0.copy(), W9.copy(), DRe.copy()
        Yc[ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        Wc[fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        Dc[fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        Rc = np.where(fd, np.where(rng.random(len(Yc)) < 0.5, Wc, Dc), RG)
        ok = _rows(DU.build(D["d"], D["tp"], Yc, Wc, Dc, Rc), i) == _rows(base, i)
        k = np.flatnonzero(D["tp"] == ds)
        Y2 = Y0.copy()
        if len(k):
            Y2[k[0]] *= 50.0
        f2 = DU.build(D["d"], D["tp"], Y2, W9, DRe, RG)
        earlier = all(_same(f2[j]["x"].to_numpy(np.float64)[:i], base[j]["x"].to_numpy(np.float64)[:i]) and _same(f2[j]["F"].to_numpy(np.float64)[:i], base[j]["F"].to_numpy(np.float64)[:i]) for j in DU.IDS)
        chg = bool(len(k)) and not _same(f2["UE-x"]["x"].to_numpy(np.float64)[i: i + 1], base["UE-x"]["x"].to_numpy(np.float64)[i: i + 1])
        print("pit: d* = %s — F, x, coef, z, s_T трёх рядов на строках ≤ d* побитно при порче Y (t⁺ > d*), W9, DRe, RG (d > d*): %s; порча RV_d* не меняет строки до d*: %s (x строки d* изменился: %s)"
              % (pd.Timestamp(ds).date(), ok, earlier, chg))
        bad += [] if ok and earlier and chg else ["PIT пути нарушен при d* = %s" % pd.Timestamp(ds).date()]
    xi, m = SY.xi_of(PRE["pit"]), 1000
    xi2 = xi.copy()
    xi2[m:] = rng.standard_normal(len(xi) - m)
    a, b = SY.gen(D, xi, SY.BETA_UE), SY.gen(D, xi2, SY.BETA_UE)
    ok = all(_same(a[k][:m], b[k][:m]) for k in ("Y", "mu", "DRe", "RG", "x")) and np.array_equal(a["lab"][:m], b["lab"][:m]) and not _same(a["Y"][m:], b["Y"][m:])
    print("pit: изменение ξ_j при j ≥ %d не меняет Y, μ, DRe^gen, RG^gen, x^gen, ℓ строк < %d побитно (генератор треугольный): %s" % (m, m, ok))
    bad += [] if ok else ["генератор: ξ_j (j ≥ m) меняет строки < m"]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a)  # noqa: E731  «закрыто + 1»: пара дня D
    try:
        DU.build(D["d"], D["tp"], Y0, W9, DRe, RG, pool=mut)
        bad.append("мутант «закрыто + 1» не отказан")
    except SystemExit:
        print("pit: мутант пула «закрыто + 1» отказан сторожем: True")
    return bad


def _cfg_bad(cfg: dict, lo: int, hi: int, nm: str) -> list:
    return ["%s: seed %d вне %d…%d" % (nm, s, lo, hi) for v in cfg.values() for s in v if not lo <= s <= hi]


def k_seeds() -> list:
    D, bad = _D(), []
    for kind in ("null", "ue", "rev", "c", "w0w"):
        for s in (49600, 49650, 49699):
            try:
                SY.world(D, kind, s)
                bad.append("world(%s, seed %d) без admit не отказан" % (kind, s))
            except SystemExit:
                pass
    ok = _same(SY.world(D, "w0w", 49690, admit=True)[0], KS.null(D, 49690))
    bad += _cfg_bad(CFG["smoke"], *DEV, "smoke") + _cfg_bad(CFG["lock"], *DEV, "lock") + _cfg_bad(CFG["admit"], *ADM, "admit") + _cfg_bad({"pre": tuple(PRE.values())}, *DEV, "pre")
    allx = [s for nm in ("smoke", "lock") for v in CFG[nm].values() for s in v] + list(PRE.values())
    bad += [] if len(set(allx)) == len(allx) and not set(allx) & {s for v in CFG["admit"].values() for s in v} else ["seeds pre/smoke/lock/admit пересекаются"]
    print("seeds: миры отказывают для 49600…49699 без admit=True; с admit=True w0w считается: %s; pre/smoke/lock ⊂ 49300…49399, admit 49600…49694, без пересечений: %s" % (ok, not bad))
    return bad + ([] if ok else ["admit=True не пропускает seed допуска"])


def _tree(name: str):
    return ast.parse((ROOT / "models_v2/s18" / name).read_text(encoding="utf-8"))


def _is_sub(n, key: str) -> bool:
    return isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == key


def k_scan() -> list:
    bad = []
    for n in ast.walk(_tree("due_rule.py")):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
            bad += ["due_rule импортирует %s" % x for x in names if any(s in x for s in ("due_syn", "due_eval", "due_doc", "dre_dx", "dre_orc", "drg_syn", "drg_eval"))]
        if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("__import__", "import_module"):
            bad.append("due_rule: динамический импорт")
    for nm in ("due_syn.py", "due_syn_pre.py", "due_syn_chk.py"):
        t = _tree(nm)
        bad += ["%s: обращение к D[\"x\"][\"rv\"]" % nm for n in ast.walk(t) if _is_sub(n, "rv") and _is_sub(n.value, "x")]
        bad += ["%s: np.roll / ffill" % nm for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr in ("roll", "ffill", "bfill")]
    gen, t = ("_x_i", "gen", "xi_of", "world"), _tree("due_syn.py")
    docs = {id(f.body[0].value) for f in ast.walk(t) if isinstance(f, (ast.Module, ast.FunctionDef)) and f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant)}
    for n in ast.walk(t):
        if isinstance(n, ast.Attribute) and n.attr in ("read_parquet", "read_csv"):
            bad.append("due_syn: чтение файла (значения W15-DRe, RG-e не читаются)")
        if isinstance(n, ast.Constant) and id(n) not in docs and isinstance(n.value, str) and any(s in n.value for s in ("W15-DRe", "RG-e")):
            bad.append("due_syn: ссылка на %r" % n.value[:30])
        if isinstance(n, ast.FunctionDef) and n.name in gen:
            bad += ["due_syn.%s: генератор зовёт drg_rule / due_rule (слепота к ошибке правила, № 196)" % n.name for x in ast.walk(n) if isinstance(x, ast.Name) and x.id in ("GR", "DU")]
    print("scan: due_rule не импортирует due_syn*, due_eval*, due_doc, dre_dx*, dre_orc*, drg_syn*, drg_eval*; due_syn* не обращаются к D[\"x\"][\"rv\"]; due_syn не читает файлов и значений DRe / RG-e; генератор не зовёт drg_rule / due_rule: %s" % (not bad))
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
        RW2.rows_roles(r, _sha(p), "UE")
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "UE" and got == ROLES and card and not parse
    print("reg: команда %s, строк %d; роли %s; card_sha256 = sha CARD.md: %s; разбор регистратора: %s" % (r.get("team"), len(got), got, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, ROLES, parse)]


CHECKS = dict(inputs=k_inputs, frame=k_frame, nest=k_nest, kkt=k_kkt, fix=k_fix, pit=k_pit, seeds=k_seeds, scan=k_scan, reg=k_reg)


def pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        out[k] = f()
        print("%s: %s" % (k, "ok" if not out[k] else "FAIL " + "; ".join(out[k])), flush=True)
    return out
