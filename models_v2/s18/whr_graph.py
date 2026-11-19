"""W15-HR (вариант 05, Ж-300): предусловие координатора — побитная сверка ОБЫЧНОГО прохода графа W9 по СОХРАНЁННЫМ параметрам, без переобучения.
Статус: DEVELOPMENT / сверка архива. Новых рядов нет, ничего не пишет. Реальная RV читается только как вход слоёв X1/W5 и пула прежних рядов (сверка архива — разрешена пакетом HR).
Звенья (граф — `docs/otchety/harj_struct/W12/KONTEKST.md`, разд. 5; карта — `W15/KARTA_01_05.md`, 05.4):
  Z1  C-K вперёд: C = exp(r_loss.predict_lnc([θ_сохр], view(дни месяца), "CK")) на активных месяцах с λ* > 0, иначе C = cfg8 (ветка `r_walk.fit_month`);
      сборка `r_walk.assemble("rck")` (слои X1, W5 над C — `cm_layers.layers`) = `data/regen/harj_struct/R/rck.parquet` побитно по каждой колонке.
  Z2  W1-A вперёд: ỹ = clip((y − μ_P)/σ_P, ±3) по пулу P месяца (маска ok, год Y = год даты переоценки), θ = (θ_CK сохр, θ_A сохр),
      C^A = exp(wa_model.predict_lnc(θ, view(дни), ỹ)) там, где y_ok, иначе C_S-RCK; при λ* = 0 C^A = cfg8; сборка `wa_walk.assemble` = `W1/A/W1-A1.parquet` побитно.
  Z3  W9-U1n по сохранённым p0…p6 над F_A (`wx_walk.walk(·, src=params_saved)` + `assemble`) = `W9/X/W9-U1n.parquet` побитно (повтор `wx_walk.check`, реальный путь).
  Z4  роутер cfg8 (5 из 9 входов Z зависят от K1): весов нет — НЕ восстанавливается (решение координатора Ж-300 16:3x). Звено фиксируется как недостающее, не проверяется.
  Z5  рабочий путь копии `copy(A, "K1")` (карточка `W15/HR/CARD.md` разд. 2) = архиву по каждому звену побитно: cfg8′, C, C^A, X1, F_A, ln A, F.
Копия (вариант 05): опора `RV` (RV сессии d) вместо K1 на путях w·ℓ и z1 склада K; C-K, W1-A, X1/W5 (π, β заморожены) и W9 — по сохранённым параметрам; Δ = ln F_копия − ln W9.
Публичное API: `ck_parts`, `wa_parts`, `diff_cols(new, old)`, `recon() -> dict`, `recon_copy()`, `arch()`, `anchor(A, name)`, `copy(A, name, over=None) -> dict`, `delta(A, name, over)`, `stats()`.
Запуск: `python3 -W ignore -m models_v2.s18.whr_graph --recon | --stats` (только чтение; `--recon` rc 0 — Z1, Z2, Z3, Z5 побитно)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s11.v4_ntp_state import combine
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CMM
from models_v2.s18 import cm_walk as CW  # noqa: F401  (`r_walk_ctx.make_ctx` импортирует лениво — в замыкании фиксации с самого начала)
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import r_walk_ctx as RC
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_model as WM
from models_v2.s18 import wa_walk as WW
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wu_walk as UW
from models_v2.s18 import wx_walk as WX

torch.set_num_threads(1)
ROOT = WD.ROOT
FILES = {"rck": RW.R_DIR / "rck.parquet", "w1a": WW.OUT_DIR / "W1-A1.parquet", "w9": ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"}
SHA = {"rck": "97d6fff21834", "w1a": "6dc5a72b6c9a", "w9": "4e62699af63a"}     # 12 знаков — `W12/KONTEKST.md`, разд. 7
CK = list(RW.names("CK"))


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _month_rows(df: pd.DataFrame, a: int, b: int) -> dict:
    """Параметры месяца из сохранённого ряда; отказ, если они не постоянны внутри месяца."""
    blk = df.iloc[a:b]
    cols = ["active", "lam", "c", "m", "n_train"] + CK + ["w_" + k for k in RW.LK] + [c for c in df.columns if c.startswith("G_")]
    num = blk[cols].to_numpy(float)
    if not all(np.array_equal(num[i], num[0], equal_nan=True) for i in range(len(num))):
        raise SystemExit("месяц с позиции %d: параметры не постоянны внутри месяца — отказ" % a)
    r = blk.iloc[0]
    G = np.array([[r["G_%s_b%d" % (k, j + 1)] for j in range(RW.NB)] for k in RW.LK], float)
    return dict(active=bool(r["active"]), lam=float(r["lam"]), c=float(r["c"]), m=float(r["m"]), n_train=int(r["n_train"]),
                w=tuple(float(r["w_" + k]) for k in RW.LK), G=G, theta=r[CK].to_numpy(float))


def ck_parts(ctx, rck: pd.DataFrame) -> list:
    """Z1: части `r_walk.assemble` по сохранённым θ, C пересчитан тем же путём, что `fit_month` (без подгонки)."""
    out, c8 = [], ctx.x["C"].to_numpy(float)
    for a, b in RW.month_bounds(ctx):
        r = _month_rows(rck, a, b)
        days = ctx.dp[a:b]
        if r["active"] and r["lam"] > 0.0:
            C = np.exp(RL.predict_lnc([r["theta"]], ctx.view(days), "CK"))
        else:
            if np.any(r["theta"] != 0.0):
                raise SystemExit("месяц %d: θ ≠ 0 при λ* = 0 или неактивном месяце — отказ" % a)
            C = c8[a:b].copy()
        out.append((a, b, dict(r, C=C)))
    return out


def wa_parts(ctx, F: dict, w1a: pd.DataFrame, ref: np.ndarray) -> list:
    """Z2: части `wa_walk.assemble` по сохранённым θ_CK, θ_A; ỹ — по пулу месяца (без RV), C^A — тем же путём, что `wa_walk.fit_month`."""
    out, c8 = [], ctx.x["C"].to_numpy(float)
    for a, b in RW.month_bounds(ctx):
        r = _month_rows(w1a, a, b)
        blk = w1a.iloc[a:b]
        th_a, ncl, nex = float(blk["th_a"].iloc[0]), float(blk["n_clip"].iloc[0]), int(blk["n_excl"].iloc[0])
        Y, days = pd.Timestamp(ctx.x["d"].iloc[a]).year, ctx.dp[a:b]
        y, ok = F[Y]["dyn"], F[Y]["ok"]
        P0 = RL.pool_of("CK", ctx.D, ctx.x, a)
        P = P0[ok[P0]]
        res = dict(r, th_a=th_a, n_clip=ncl, n_excl=nex, y_ok=np.ones(b - a, bool), C=c8[a:b].copy())
        if r["n_train"] != len(P) or nex != len(P0) - len(P) or r["active"] != (len(P) >= RW.MIN_POOL):
            raise SystemExit("W1-A месяц %s: пул / исключения / активность ≠ сохранённым — отказ" % pd.Timestamp(ctx.x["d"].iloc[a]).date())
        if r["active"] and r["lam"] > 0.0:
            zt = WM.ztil(y, *WM.std_stats(y, P))
            okd = ok[days]
            th = np.concatenate([r["theta"], [th_a]])
            lnc = WM.predict_lnc(th, ctx.view(days), np.where(okd, zt[days], 0.0))
            clip = float((np.abs(WM.ztil_raw(y[P], *WM.std_stats(y, P))) > WM.ZM.CLIP).mean())
            if np.float64(clip).tobytes() != np.float64(ncl).tobytes():
                raise SystemExit("W1-A месяц %d: доля обрезки ỹ ≠ сохранённой n_clip — отказ" % a)
            res.update(y_ok=okd, C=np.where(okd, np.exp(lnc), ref[a:b]))
        elif th_a != 0.0 or np.any(r["theta"] != 0.0):
            raise SystemExit("W1-A месяц %d: θ ≠ 0 при λ* = 0 или неактивном месяце — отказ" % a)
        out.append((a, b, res))
    return out


def diff_cols(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Колонка → число строк, не равных побитно (NaN = NaN; даты — по int64). Колонка отсутствует в одной из таблиц — -1."""
    out = {}
    for c in old.columns:
        if c not in new.columns:
            out[c] = -1
            continue
        a, b = new[c].to_numpy(), old[c].to_numpy()
        if a.dtype.kind == "M" or b.dtype.kind == "M":
            a, b = a.astype("datetime64[ns]").view("i8"), b.astype("datetime64[ns]").view("i8")
        else:
            a, b = np.asarray(a, float), np.asarray(b, float)
            a, b = a.view("i8"), b.view("i8")
        out[c] = int(np.sum(a != b)) if len(a) == len(b) else -1
    out.update({c: -1 for c in new.columns if c not in old.columns})
    return out


CFG8 = {"a": (ROOT / "data/fwd/models/cfg8.parquet", "9b7062774189ad89f32805318a210ae8e28a762095e6bb21836c9f976978053b"),
        "n": (ROOT / "data/fwd/models/new/cfg8.parquet", "c3a658bb8fdc7ad23707fa0f1c940ad181287bd4bdd1501edeacb40c47be8c02")}
ARCH_END = pd.Timestamp("2026-02-27")
ANCHORS = ("K1", "RV")      # K1 — исходный граф (тождество с W9); RV — опора копии: RV предыдущей сессии (наивный уровень, прецедент W3-K1c)
_A = {}


def load_cfg8(x: pd.DataFrame) -> dict:
    """H, G, w, ℓ, F архива cfg8 (t⁺ ≤ 2026-02-27) + продолжения на датах окна M по (d, t⁺); отказ при чужом sha, пропуске, F ≠ H·e^G или H ≠ K1 побитно."""
    parts = []
    for k, (p, s) in CFG8.items():
        if sha_file(p) != s:
            raise SystemExit("%s: sha256 ≠ зафиксированному — отказ" % p.name)
        f = pd.read_parquet(p, columns=["d", "t_plus", "H", "ell", "w", "G", "F"])
        f["d"], f["t_plus"] = pd.to_datetime(f["d"]), pd.to_datetime(f["t_plus"])
        parts.append(f[f["t_plus"] <= ARCH_END] if k == "a" else f)
    m = pd.DataFrame({"d": pd.to_datetime(x["d"])}).merge(pd.concat(parts, ignore_index=True), on="d", how="left")
    if m["F"].isna().any() or not np.array_equal(m["t_plus"].to_numpy("datetime64[ns]"), x["t_plus"].to_numpy("datetime64[ns]")):
        raise SystemExit("cfg8: пропуск или t⁺ ≠ окну M — отказ")
    out = {k: m[k].to_numpy(float) for k in ("H", "ell", "w", "G", "F")}
    if out["F"].tobytes() != x["C"].to_numpy(float).tobytes() or out["F"].tobytes() != (out["H"] * np.exp(out["G"])).tobytes():
        raise SystemExit("cfg8: F ≠ колонке C окна M или F ≠ H·e^G побитно — отказ")
    if out["H"].tobytes() != x["K1"].to_numpy(float).tobytes():
        raise SystemExit("cfg8: H ≠ K1 побитно — отказ")
    return out


def arch() -> dict:
    """Все архивные входы копии (кэш процесса): контекст C-K, признаки C-K, сохранённые S-RCK и W1-A1, состояния W1-A, cfg8, склад K, кадр W9 (`wu_walk.load`)."""
    if not _A:
        for k in ("rck", "w1a"):
            if not sha_file(FILES[k]).startswith(SHA[k]):
                raise SystemExit("sha %s ≠ зафиксированному — отказ" % k)
        ctx = RC.make_ctx("CK")
        x = ctx.x
        st, _ = WD.load()
        sk = WKD.load(WKD.OUT)
        pos = pd.DatetimeIndex(sk["dates"]).get_indexer(pd.DatetimeIndex(x["d"]))
        if (pos < 0).any():
            raise SystemExit("склад K: нет сессии d для %d пар — отказ" % int((pos < 0).sum()))
        D9 = UW.load()
        _A.update(ctx=ctx, x=x, gap=np.asarray(ctx.gap, int), feat=CF.load_feat(), rck=pd.read_parquet(FILES["rck"]), w1a=pd.read_parquet(FILES["w1a"]), F=WW.feats(st, x),
                  c8=load_cfg8(x), rvd=np.asarray(sk["rv"], float)[pos], D9=D9)
    return _A


def anchor(A: dict, name: str) -> tuple:
    """(опора a_d прогноза t⁺ на пути ℓ, z1 строки d склада K). K1: a = H = K1, z1 = ln(RV_d/K1→d) (W9). RV: a = RV_d, z1 = ln(RV_d/RV_{d−1}) (= z1n склада, W3-K1c)."""
    if name == "K1":
        return A["c8"]["H"], A["D9"]["Z"]["main"][:, 0]
    if name == "RV":
        return A["rvd"], A["D9"]["Z"]["har"][:, 0]
    raise SystemExit("опора %r ∉ %s" % (name, ANCHORS))


def pool_wa(ctx, a: int) -> np.ndarray:
    """Пул W1-A месяца с позиции a: закрытые пары t⁺ ≤ D (`r_loss.pool_of("CK")`, как `wa_walk.walk`). Точка подмены для мутанта «закрыто + 1» в проверках."""
    return RL.pool_of("CK", ctx.D, ctx.x, a)


def _data(A: dict, c8p: np.ndarray, feat=None):
    """Данные C-K на парах окна M с cfg8 := cfg8′; rv := 1 (выпуск C-K от RV не зависит — rv в данные не попадает)."""
    return CMM.build_data(A["x"].assign(C=c8p, rv=1.0), A["feat"] if feat is None else feat)


def copy(A: dict, name: str, over: dict | None = None) -> dict:
    """Копия внутреннего графа W9 с опорой `name` на вторичных путях; параметры архива заморожены, подгонки нет, реальная RV t⁺ не читается.
    over — подмена входов (только проверки PIT): a, z1, H, G, w, ell, K2, K3, M (B), pi, beta, gap, y (год → массив), Z (np.ndarray (n, 3) склада K), feat (признаки C-K).
    1) ℓ′ = ln(√(K2K3)/a); cfg8′ = H·exp(G + w·(ℓ′ − ℓ)) — роутер m = G − w·ℓ архивный (недостающее звено).
    2) C-K: C′ = exp(predict_lnc([θ_R], ·)) над cfg8′ (активные месяцы с λ* > 0), иначе cfg8′.
    3) W1-A: C^A′ — голова с θ_CK, θ_A и ỹ месяца над cfg8′; y_ok = 0 ⇒ C′; λ* = 0 / неактивен ⇒ cfg8′.
    4) X1, W5 с ЗАМОРОЖЕННЫМИ π, β, refit_date выпущенного W1-A1: F_A′ = combine(B, C^A′, π)·[e^{β} в днях gap = 1].
    5) W9: F_A′, z1 := z1 опоры, z̃ и оператор S заново по T, b̂ = сохранённые p0…p6 (`wx_walk.params_saved`)."""
    o = over or {}
    x, c8, n = A["x"], A["c8"], len(A["x"])
    a0, z0 = anchor(A, name)
    a, z1 = o.get("a", a0), o.get("z1", z0)
    H, G, w, ell = (o.get(k, c8[k]) for k in ("H", "G", "w", "ell"))
    K2, K3 = o.get("K2", x["K2"].to_numpy(float)), o.get("K3", x["K3"].to_numpy(float))
    if not (np.isfinite(a).all() and (a > 0).all()):
        raise SystemExit("опора %s не конечна или ≤ 0 на датах окна M — отказ (подстановок нет, Д4)" % name)
    c8p = H * np.exp(G + w * (np.log(np.sqrt(K2 * K3) / a) - ell))
    Dc, ctx = _data(A, c8p, o.get("feat")), A["ctx"]
    ck, ca = c8p.copy(), c8p.copy()
    for a_, b_ in RW.month_bounds(ctx):
        r, q = _month_rows(A["rck"], a_, b_), _month_rows(A["w1a"], a_, b_)
        days = ctx.dp[a_:b_]
        V = Dc.view(days)
        if r["active"] and r["lam"] > 0.0:
            ck[a_:b_] = np.exp(RL.predict_lnc([r["theta"]], V, "CK"))
        if q["active"] and q["lam"] > 0.0:
            Y = pd.Timestamp(x["d"].iloc[a_]).year
            y, ok = o.get("y", {}).get(Y, A["F"][Y]["dyn"]), A["F"][Y]["ok"]
            P0 = pool_wa(ctx, a_)
            P = P0[ok[P0]]
            zt = WM.ztil(y, *WM.std_stats(y, P))
            okd = ok[days]
            th = np.concatenate([q["theta"], [float(A["w1a"]["th_a"].iloc[a_])]])
            lnc = WM.predict_lnc(th, V, np.where(okd, zt[days], 0.0))
            ca[a_:b_] = np.where(okd, np.exp(lnc), ck[a_:b_])
    w1 = A["w1a"]
    gap = o.get("gap", A["gap"])
    X1 = combine(o.get("M", x["M"].to_numpy(float)), ca, o.get("pi", w1["pi"].to_numpy(float)))
    on = (gap == 1) & ~np.isnat(w1["refit_date"].to_numpy("datetime64[ns]"))
    FA = np.where(on, X1 * np.exp(o.get("beta", w1["beta_gap"].to_numpy(float))), X1)
    D9 = A["D9"]
    Z = o.get("Z", D9["Z"]["main"]).copy()
    Z[:, 0] = z1
    nm = ~D9["masks"]["main"]
    if not np.isfinite(Z[nm]).all():
        raise SystemExit("z опоры %s не конечен на %d строках вне маски W9 — отказ (подстановок нет, Д4)" % (name, int((~np.isfinite(Z[nm]).all(1)).sum())))
    nan = np.full(n, np.nan)
    Dq = dict(D9, F0=FA, Z=dict(D9["Z"], main=Z), rv=nan, x=D9["x"].assign(rv=nan))
    w9 = WX.assemble(Dq, "wx1n", WX.walk(Dq, "wx1n", src=WX.params_saved(Dq, "wx1n")))
    return dict(cfg8=c8p, C=ck, CA=ca, X1=X1, FA=FA, F=w9["F"].to_numpy(float), lnA=w9["lnA"].to_numpy(float))


def delta(A: dict, name: str = "RV", over: dict | None = None) -> np.ndarray:
    """Δ = ln F_копия(name) − ln F_копия(K1); на реальном архиве F_копия(K1) = W9 побитно (`recon_copy`)."""
    return np.log(copy(A, name, over)["F"]) - np.log(copy(A, "K1", over)["F"])


def _rep(name: str, d: dict) -> list:
    bad = {k: v for k, v in d.items() if v != 0}
    print("%s: колонок %d, побитно %d; расходятся: %s" % (name, len(d), len(d) - len(bad), bad if bad else "нет"))
    return ["%s: %s" % (name, bad)] if bad else []


def recon() -> dict:
    t0, bad = time.time(), []
    for k, p in FILES.items():
        s = sha_file(p)
        print("вход %s: %s sha256 %s… (ожидается %s…)" % (k, p.relative_to(ROOT), s[:12], SHA[k]))
        bad += [] if s.startswith(SHA[k]) else ["sha %s ≠ зафиксированному" % k]
    rck, w1a = pd.read_parquet(FILES["rck"]), pd.read_parquet(FILES["w1a"])
    ctx = RC.make_ctx("CK")
    ck = RW.assemble("rck", ctx, ck_parts(ctx, rck))
    d1 = diff_cols(ck, rck)
    bad += _rep("Z1 C-K вперёд (S-RCK)", d1)
    st, _ = WD.load()
    F = WW.feats(st, ctx.x)
    wa = WW.assemble(ctx, wa_parts(ctx, F, w1a, ck["C"].to_numpy(float)))
    d2 = diff_cols(wa, w1a)
    bad += _rep("Z2 W1-A вперёд (W1-A1)", d2)
    D = UW.load()
    fa_same = np.asarray(D["F0"], float).tobytes() == wa["F"].to_numpy(float).tobytes()
    print("Z3 опора F_A прохода W9 = F пересчитанного W1-A1 побитно: %s" % fa_same)
    bad += [] if fa_same else ["Z3: F_A ≠ пересчитанному W1-A1"]
    w9 = WX.assemble(D, "wx1n", WX.walk(D, "wx1n", src=WX.params_saved(D, "wx1n")))
    d3 = diff_cols(w9, pd.read_parquet(FILES["w9"]))
    bad += _rep("Z3 W9-U1n по сохранённым p0…p6", d3)
    act = int(ck["active"].sum()), int((ck["active"] & (ck["lam"] > 0)).sum()), int((wa["active"] & (wa["lam"] > 0)).sum())
    print("строк: активных R %d; C-K с λ* > 0 — %d; W1-A с λ* > 0 — %d; Z4 роутер cfg8 — не восстанавливается (весов нет)" % act)
    d5 = recon_copy()
    bad += [] if all(v == 0 for v in d5.values()) else ["Z5 копия при опоре K1 ≠ архиву: %s" % {k: v for k, v in d5.items() if v}]
    print("время %.0f с" % (time.time() - t0))
    return dict(bad=bad, Z1=d1, Z2=d2, Z3=d3, Z5=d5, active=act)


def recon_copy() -> dict:
    """Z5: рабочий путь копии `copy(·, "K1")` (cfg8′ формулой, rv := 1 в C-K, π, β заморожены, rv = NaN в ступени W9) = архиву по каждому звену побитно (строк ≠)."""
    A = arch()
    c = copy(A, "K1")
    w9 = pd.read_parquet(FILES["w9"], columns=["F", "lnA"])
    pairs = {"cfg8′ = cfg8": (c["cfg8"], A["x"]["C"]), "C = S-RCK.C": (c["C"], A["rck"]["C"]), "C^A = W1-A1.C": (c["CA"], A["w1a"]["C"]),
             "X1 = W1-A1.X1_R": (c["X1"], A["w1a"]["X1_R"]), "F_A = W1-A1.F": (c["FA"], A["w1a"]["F"]), "ln A = W9.lnA": (c["lnA"], w9["lnA"]), "F = W9-U1n.F": (c["F"], w9["F"])}
    out = {k: int(np.sum(np.asarray(u, float).view("i8") != np.asarray(v, float).view("i8"))) for k, (u, v) in pairs.items()}
    print("Z5 копия при опоре K1 (рабочий путь): %s" % out)
    return out


def stats() -> pd.DataFrame:
    """Распределение входов копии без RV t⁺: ℓ, ℓ′, w·(ℓ′ − ℓ), z1, z1′ и Δ = ln F_копия(RV) − ln W9 по годам t⁺ (среднее, sd, квантили |·|)."""
    A = arch()
    c0, c1 = copy(A, "K1"), copy(A, "RV")
    a1, z1r = anchor(A, "RV")
    l1 = np.log(np.sqrt(A["x"]["K2"].to_numpy(float) * A["x"]["K3"].to_numpy(float)) / a1)
    ser = {"ell": A["c8"]["ell"], "ell_RV": l1, "w_dl": A["c8"]["w"] * (l1 - A["c8"]["ell"]), "z1": A["D9"]["Z"]["main"][:, 0], "z1_RV": z1r,
           "dln_cfg8": np.log(c1["cfg8"] / c0["cfg8"]), "dln_C": np.log(c1["C"] / c0["C"]), "dln_CA": np.log(c1["CA"] / c0["CA"]), "dln_FA": np.log(c1["FA"] / c0["FA"]), "Delta": np.log(c1["F"] / c0["F"])}
    y = pd.DatetimeIndex(A["x"]["t_plus"]).year.astype(str).to_numpy(object)
    rows = []
    for g in sorted(set(y)) + ["все"]:
        m = np.ones(len(y), bool) if g == "все" else y == g
        for k, v in ser.items():
            s = v[m & np.isfinite(v)]
            rows.append(dict(period=g, series=k, n=len(s), mean=s.mean(), sd=s.std(ddof=1), q50_abs=np.median(np.abs(s)), q90_abs=np.quantile(np.abs(s), 0.9), max_abs=np.abs(s).max()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if "--stats" in sys.argv:
        s = stats()
        print("stats: входы копии без RV t⁺ (rv t⁺ не читается; опора RV — RV сессии d, известна на d 18:40)")
        print(s.to_string(index=False, float_format=lambda v: "%.4f" % v))
        sys.exit(0)
    if "--recon" not in sys.argv:
        raise SystemExit("укажите --recon или --stats")
    r = recon()
    print("--recon: %s" % ("ok — Z1, Z2, Z3 побитно" if not r["bad"] else "FAIL " + "; ".join(r["bad"])))
    sys.exit(1 if r["bad"] else 0)
