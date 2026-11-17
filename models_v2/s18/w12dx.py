"""W12-DX: диагностика остаточной прогнозной информации сильных баз (Ж-291 разд. 5; план `docs/otchety/harj_struct/W12/DX/PLAN.md`). Пишет только `docs/otchety/harj_struct/W12/DX/`.
Статус: DEVELOPMENT / разведка на известной истории; не регистрация, не кандидат, не независимое подтверждение. Ряды W9-U1n, S-RCK, W1-A только читаются (`w1_eval_cfg.frame`); ничего не переобучается.
u = ln(Y/F); на первый d месяца — гребень (λ = 0,1) по PIT-стандартизованным признакам пула T (t⁺ ≤ D, |T| ≥ 250); выпуск m̂ = exp(clip(h, ±0,5)) / mean_T exp(clip(h)); L0 — уровень mean_T(Y/F).
Контроль разрушения — признаки сессии s − 252 (`w12dx_feat.shift`, без переноса). Таблицы — `w12dx_doc.tables`, REPORT.md — `w12dx_doc.render` только из таблиц.
Запуск: OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.s18.w12dx --preview | --write | --check (только чтение: пересчёт, самопроверки D1…D7 и сверка с файлами)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import datetime  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import w12dx_doc as DOC  # noqa: E402
from models_v2.s18 import w12dx_feat as FT  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w6dx_out as IO  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402

ROOT = C.ROOT
OUT = ROOT / "docs/otchety/harj_struct/W12/DX"
H = ROOT / "data/regen/harj_struct"
BASES = {"W9-U1n": "W9/X/W9-U1n.parquet", "S-RCK": "R/rck.parquet", "W1-A": "W1/A/W1-A1.parquet"}
LAM, CLIP_Z, CLIP_H, MIN_POOL, LAG = 0.1, 4.0, 0.5, 250, 252
ALL = tuple(c for g in ("G1", "G2", "G3", "G4") for c in FT.COLS[g])
MODELS = {g: (FT.COLS[g], ()) for g in ("G1", "G2", "G3", "G4")} | {"ALL": (ALL, ()), "I1": (("b1", "c_rq"), ((0, 1),)), "I2": (("b1", "a_close"), ((0, 1),)),
                                                                    "I3": (("b1", "m_brd"), ((0, 1),)), "L0": ((), ())}
VERS = ("real", "shift252")
CUT_PIT = pd.Timestamp("2022-06-01")
CODE = ("models_v2/s18/w12dx.py", "models_v2/s18/w12dx_feat.py", "models_v2/s18/w12dx_doc.py")
DEPS = ("models_v2/s18/w1_eval_cfg.py", "models_v2/s18/wa_data.py", "models_v2/s18/wk_data.py", "models_v2/s18/w6dx_out.py", "models_v2/s18/rr_data.py", "models_v2/daily.py",
        "models_v2/s17/fwd_src.py", "models_v2/s16/x1_ya_walk.py", "models_v2/s16/x1_w1_stat.py", "models_v2/s16/x1_yb_feat.py", "models_v2/s13/v6_0_q.py", "models_v2/s4/prov4.py")
STATUS = "DEVELOPMENT / разведка на известной истории"
REPORT = OUT / "REPORT.md"


def load(cut=None, f=None) -> dict:
    rk = pd.read_parquet(H / BASES["S-RCK"])
    if len(rk) != C.N_D or C.dates_sha(rk["d"], rk["t_plus"]) != (C.T_SHA, C.P_SHA):
        raise SystemExit("rck.parquet: не 2198 пар или sha дат ≠ T_SHA/P_SHA — отказ")
    F = {b: C.frame(b, H / p, rk)["F"].to_numpy(float) for b, p in BASES.items()}
    f = f or FT.build()
    st = WKD.load()
    days = f["days"].to_numpy("datetime64[ns]")
    if not (np.array_equal(days, st["dates"].to_numpy("datetime64[ns]")) and np.array_equal(f["rv"], st["rv"]) and all(np.array_equal(f[z], st[z], equal_nan=True) for z in ("z2", "z3"))):
        raise SystemExit("D1: сессии, RV, z2 или z3 пересчёта ≠ складу K побитно — отказ")
    d = rk["d"].to_numpy("datetime64[ns]")
    s = f["days"].get_indexer(pd.DatetimeIndex(d))
    if (s < 0).any():
        raise SystemExit("D1: день d пары вне сессий склада — отказ")
    return dict(d=d, tp=rk["t_plus"].to_numpy("datetime64[ns]"), y=rk["rv"].to_numpy(float), F=F, f=f, s=s, n_sess=len(days), wk=st["path"])


def sess_cols(L: dict, base: str) -> dict:
    """Сессионные ряды признаков; G2 — с F пары, чей d — эта сессия (нет пары — NaN)."""
    f, Fs = L["f"], np.full(L["n_sess"], np.nan)
    Fs[L["s"]] = L["F"][base]
    g = {c: f[c] for c in ALL if c in f}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, c in zip(("b1", "b5", "b22", "b66"), ("rv1", "rv5", "rv22", "rv66")):
            g[k] = np.log(f[c] / Fs)
    return g


def rows_of(L: dict, ver: str) -> np.ndarray:
    return L["s"] if ver == "real" else FT.shift(L["n_sess"], LAG)[L["s"]]


def design(L: dict, g: dict, cols, ver: str) -> np.ndarray:
    idx = rows_of(L, ver)
    return np.column_stack([np.where(idx >= 0, g[c][idx], np.nan) for c in cols]) if cols else np.zeros((len(idx), 0))


def zs(A: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """x̃ = clip((x − μ)/σ, ±4) по ref (σ ddof = 1; σ = 0 — столбец 0)."""
    mu, sd = np.nanmean(ref, 0), np.nanstd(ref, 0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(sd > 0, (A - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    return np.clip(Z, -CLIP_Z, CLIP_Z)


def walk(u, X, prods, d, tp, pool_fn=None, whole=False) -> dict:
    """Помесячный выпуск m̂; `pool_fn`, `whole` — только для мутантов самопроверки (закрыто + 1, стандартизация по всей выборке)."""
    n = len(u)
    m, act, hraw, last = np.ones(n), np.zeros(n, bool), np.full(n, np.nan), None
    ok = np.isfinite(X).all(1)
    pool_fn = pool_fn or (lambda a: YA.closed_pool(tp, d, d[a]))
    pos = YA.month_starts(d)
    for a, b in zip(pos, pos[1:] + [n]):
        P = pool_fn(a)
        P = P[np.isfinite(u[P]) & ok[P]]
        if len(P) < MIN_POOL:
            continue
        r = np.arange(a, b)[ok[a:b]]
        if X.shape[1] == 0:
            m[r], act[r] = np.clip(np.exp(u[P]).mean(), np.exp(-CLIP_H), np.exp(CLIP_H)), True
            continue
        Z = zs(X, X if whole else X[P])
        for i, j in prods:
            p = (Z[:, i] * Z[:, j])[:, None]
            Z = np.column_stack([Z, zs(p, p if whole else p[P])])
        ZP, uc = Z[P], u[P] - u[P].mean()
        beta = np.linalg.solve(ZP.T @ ZP + LAM * len(P) * np.eye(Z.shape[1]), ZP.T @ uc)
        norm = np.exp(np.clip(ZP @ beta, -CLIP_H, CLIP_H)).mean()
        h = Z[r] @ beta
        hraw[r], m[r], act[r] = h, np.exp(np.clip(h, -CLIP_H, CLIP_H)) / norm, True
        last = (pd.Timestamp(d[a]), len(P), beta)
    return dict(m=m, act=act, h=hraw, last=last)


def run(L: dict, bases=tuple(BASES), **kw) -> dict:
    res = {}
    for b in bases:
        u, g = np.log(L["y"] / L["F"][b]), sess_cols(L, b)
        for k, (cols, prods) in MODELS.items():
            for v in (VERS if cols else VERS[:1]):
                res[(b, k, v)] = walk(u, design(L, g, cols, v), prods, L["d"], L["tp"], **kw)
    return res


def feat_table(L: dict) -> pd.DataFrame:
    """Покрытие признаков на парах D_M (реальная версия и сдвиг 252; G2 — с F W9-U1n, покрытие G2 у баз одинаково: F > 0 везде)."""
    g = sess_cols(L, "W9-U1n")
    return pd.DataFrame([dict(group=gr, feature=c, n_finite_real=int(np.isfinite(design(L, g, (c,), "real")).sum()), n_finite_shift252=int(np.isfinite(design(L, g, (c,), "shift252")).sum()))
                         for gr in ("G1", "G2", "G3", "G4") for c in FT.COLS[gr]])


def pit(L: dict, res: dict) -> str:
    """D2 — признаки по барам ≤ CUT_PIT = полным на сессиях ≤ CUT_PIT; D3 — весь путь (признаки обрезанного склада, Y с t⁺ > c испорчены) даёт те же m̂ на d ≤ c; мутанты ловятся."""
    fc = FT.build(CUT_PIT)
    k = len(fc["days"])
    keys = [c for c in ALL if c in fc] + list(FT.SESS) + ["rv", "z2", "z3"]
    if not (np.array_equal(fc["days"].to_numpy("datetime64[ns]"), L["f"]["days"].to_numpy("datetime64[ns]")[:k]) and all(np.array_equal(fc[c], L["f"][c][:k], equal_nan=True) for c in keys)):
        raise SystemExit("D2: признаки обрезанного построения ≠ полному на сессиях ≤ %s" % CUT_PIT.date())
    x = L["f"]["rv"].copy()
    x2, fwd = x.copy(), (lambda v, w: FT.roll(v[::-1], w)[::-1])
    x2[k:] = x2[k:] * 5 + 1
    if not (np.array_equal(FT.roll(x, 22)[:k], FT.roll(x2, 22)[:k], equal_nan=True) and not np.array_equal(fwd(x, 22)[:k], fwd(x2, 22)[:k], equal_nan=True)):
        raise SystemExit("D2: мутант окна с будущими сессиями не пойман")
    c = np.datetime64(CUT_PIT)
    a = int(np.flatnonzero(L["d"] >= c)[0])
    c, n = L["d"][a], a + 1
    y2 = np.where(L["tp"] > c, L["y"] * 3 + 1, L["y"])[:n]
    Lc = dict(L, d=L["d"][:n], tp=L["tp"][:n], y=y2, F={b: v[:n] for b, v in L["F"].items()}, f=fc, s=fc["days"].get_indexer(pd.DatetimeIndex(L["d"][:n])), n_sess=k)
    rc = run(Lc, bases=("W9-U1n",))
    bad = [key for key, v in rc.items() if v["m"].tobytes() != res[key]["m"][:n].tobytes()]
    if bad:
        raise SystemExit("D3: m̂ на d ≤ %s меняется от будущего: %s" % (pd.Timestamp(c).date(), bad))
    caught = []
    for nm, kw, kw_c in (("закрыто + 1", dict(pool_fn=lambda i: np.flatnonzero(L["tp"] <= L["tp"][i])), dict(pool_fn=lambda i: np.flatnonzero(Lc["tp"] <= Lc["tp"][i]))),
                         ("стандартизация по всей выборке", dict(whole=True), dict(whole=True))):
        full, cutr = run(L, bases=("W9-U1n",), **kw), run(Lc, bases=("W9-U1n",), **kw_c)
        if all(full[key]["m"][:n].tobytes() == cutr[key]["m"].tobytes() for key in full if key[1] in ("ALL", "I1")):
            raise SystemExit("D3: мутант «%s» не пойман" % nm)
        caught.append(nm)
    return ("D2 ok: %d признаков и сессионных рядов по барам ≤ %s = полному построению на %d сессиях побитно; мутант окна с будущим пойман\n"
            "D3 ok: весь путь (обрезанный склад, Y с t⁺ > %s испорчены) — m̂ %d рядов W9-U1n на %d датах d ≤ c побитно; пойманы мутанты: %s"
            % (len(keys), CUT_PIT.date(), k, pd.Timestamp(c).date(), len(rc), n, ", ".join(caught)))


def shift_check(L: dict) -> str:
    """D4: сдвиг на 252 сессии склада без переноса; мутанты «по строкам D_M» и `np.roll` (на сессиях) ловятся."""
    x, s, n = L["f"]["a_close"], L["s"], L["n_sess"]
    X = design(L, {"a_close": x}, ("a_close",), "shift252")[:, 0]
    want = np.where(s >= LAG, x[np.maximum(s - LAG, 0)], np.nan)
    rows = np.where(np.arange(len(s)) >= LAG, x[s[np.maximum(np.arange(len(s)) - LAG, 0)]], np.nan)
    sh = FT.shift(n, LAG)
    if not (np.array_equal(X, want, equal_nan=True) and (sh[:LAG] == -1).all() and (sh[LAG:] == np.arange(n - LAG)).all()):
        raise SystemExit("D4: сдвиг не равен сессии s − 252 без переноса")
    if np.array_equal(X, rows, equal_nan=True) or np.array_equal(np.where(sh >= 0, x[sh], np.nan), np.roll(x, LAG), equal_nan=True):
        raise SystemExit("D4: мутант «по строкам D_M» или `np.roll` не пойман")
    return "D4 ok: признак строки = сессия s − 252 склада, первые 252 сессии без значения (без переноса); мутанты «по строкам D_M» и `np.roll` (на сессиях) пойманы"


def header(kind: str, L: dict) -> str:
    h = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in CODE)).hexdigest()
    hd = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in DEPS)).hexdigest()
    ins = {"data/regen/harj_struct/" + p: IO.sha(H / p) for p in BASES.values()} | {"wk_store": IO.sha(WKD.OUT), "bars_SBER_IMOEX_16": L["f"]["bars_sha"]}
    return ("# w12dx-1 · %s · %s; не независимое подтверждение\n# записано %s по часам машины; код sha256 %s (%s); зависимости sha256 %s (%s)\n# входы sha256: %s\n" % (
        kind, STATUS, datetime.datetime.now().isoformat(timespec="seconds"), h, ", ".join(CODE), hd, ", ".join(DEPS), "; ".join("%s=%s" % kv for kv in ins.items())))


def dir_sha() -> dict:
    return {p.name: IO.sha(p) for p in sorted(OUT.glob("*")) if p.is_file()} if OUT.exists() else {}


def main(argv) -> int:
    if not set(argv) & {"--preview", "--write", "--check"}:
        print(__doc__)
        return 2
    paths = [OUT / (k + ".csv") for k in DOC.TABS] + [REPORT]
    if "--write" in argv and any(p.exists() for p in paths):
        raise SystemExit("выходы уже есть — повторная запись отказана")
    before = dir_sha()
    L = load()
    res = run(L)
    out = DOC.tables(L, res, MODELS, BASES) | {"DX_FEAT": feat_table(L)}
    notes = ["D1 ok: 2198 пар, sha дат = T_SHA/P_SHA; W9-U1n, S-RCK, W1-A прошли frame; сессии, RV, z2, z3 пересчёта = склад K побитно (%s); Σ 1e4·r² = RV — wa_data" % L["wk"],
             pit(L, res), shift_check(L), DOC.check_sum(L, out, res), DOC.check_sign(out)]
    rep = DOC.render(out, STATUS)
    if "--preview" in argv:
        print("\n".join(notes))
        print(rep)
        return 0
    if "--check" in argv:
        bad = [k for k, df in out.items() if not (OUT / (k + ".csv")).exists() or IO.file_body(OUT / (k + ".csv")) != IO.body(df)]
        bad += [] if REPORT.exists() and IO.file_body(REPORT) == rep else ["REPORT"]
        ro = dir_sha() == before
        print("\n".join(notes))
        print("D7 %s: sha256 файлов каталога выходов до и после проверки %s" % ("ok" if ro else "FAIL", "совпадают" if ro else "РАЗЛИЧАЮТСЯ"))
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad else "FAIL: " + ", ".join(bad)))
        return 0 if ro and not bad else 1
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        IO.write(OUT / (k + ".csv"), header(k, L) + IO.body(df))
    IO.write(REPORT, "".join("<!-- %s -->\n" % ln[2:] for ln in header("REPORT", L).splitlines()) + rep)
    print("\n".join(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
