"""W3-K, помесячный проход (карточка `docs/otchety/harj_struct/W3/K/CARD.md`, разд. «Формула», «Ряды»): слой над S-RCK, ln F = ln F⁰ + ln A(x).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
F⁰ — сохранённый прогноз S-RCK (`R/rck.parquet`, вне выборки для каждой пары), U = RV/F⁰, ε = ln U; x — состояние дня d (`wk_data`, 3 признака).
Переоценка — первый торговый день месяца D; пул P — пары D_M с t⁺ ≤ D (`r_loss.pool_of("CK")`), включение |P| ≥ 630 (`r_walk.MIN_POOL`; с 2020-08-03); T = P без строк маски.
Отбора λ, блоков и правила «2 из 3» нет (одна точка, без сетки). До включения и в строках маски F = F⁰ копией.
Маска ряда — строки без своего z или без основного z (у W3-K1, K1a, K1b, K1c, K1d — 1 строка 2022-04-29, нет K1; у K1e ещё 21 строка 2023-04, источник которых — сессии без K1).
Ряды (`VARS`): wk1 — W3-K1 (форма dist), wk1a — W3-K1a (point, те же x), wk1b — W3-K1b (loc: параметры b подгонки W3-K1, масштаб постоянен), wk1c — W3-K1c (dist, z1 → z1n),
wk1d — W3-K1d (const: ln A = ln mean_T U), wk1e — W3-K1e (dist, x — состояние сессии на 252 сессии склада раньше, без переноса).
Публичное API: `VARS`, `OUT`; `load(check=True) -> dict`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации (`w1_reg.require`), отказ при существующем выходе.
Запуск: python3 -W ignore -m models_v2.s18.wk_walk --run wk1|wk1a|wk1b|wk1c|wk1d|wk1e"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W3/K"
SHIFT, NP = 252, 8
VARS = {
    "wk1": dict(id="W3-K1", z="main", fit="dist", shape="dist"),
    "wk1a": dict(id="W3-K1a", z="main", fit="point", shape="point"),
    "wk1b": dict(id="W3-K1b", z="main", fit="dist", shape="loc"),
    "wk1c": dict(id="W3-K1c", z="har", fit="dist", shape="dist"),
    "wk1d": dict(id="W3-K1d", z="main", fit=None, shape="const"),
    "wk1e": dict(id="W3-K1e", z="shift", fit="dist", shape="dist"),
}


def build(x: pd.DataFrame, st: dict) -> dict:
    x = x[["d", "t_plus", "rv", "F"]].reset_index(drop=True)
    d, tp = pd.DatetimeIndex(x["d"]), pd.DatetimeIndex(x["t_plus"])
    if len(x) != WFD.N_D or not (tp.is_monotonic_increasing and tp.is_unique and (d < tp).all()):
        raise SystemExit("rck: не 2198 пар, t⁺ не возрастает или d ≥ t⁺ — отказ")
    pos = st["dates"].get_indexer(d)
    if (pos < 0).any():
        raise SystemExit("склад wk: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    zs = np.column_stack([st[c] for c in WKD.ZCOLS])
    src = pos - SHIFT
    sh = np.full((len(x), 3), np.nan)
    sh[src >= 0] = zs[src[src >= 0]]
    Z = dict(main=zs[pos], har=np.column_stack([st["z1n"], st["z2"], st["z3"]])[pos], shift=sh)
    mask = ~np.isfinite(Z["main"]).all(1)
    masks = {k: mask | ~np.isfinite(z).all(1) for k, z in Z.items()}       # у ряда — строки без своего z или без основного z
    F0 = x["F"].to_numpy(float)
    if not (np.isfinite(F0).all() and (F0 > 0).all() and (x["rv"].to_numpy(float) > 0).all()):
        raise SystemExit("F⁰ или RV не конечны / ≤ 0 (ε = ln RV/F⁰ не определено) — отказ")
    return dict(x=x, d=d.to_numpy("datetime64[ns]"), tp=tp.to_numpy("datetime64[ns]"), rv=x["rv"].to_numpy(float), F0=F0, Z=Z, mask=mask, masks=masks,
                pos=pos.astype(int), src=src.astype(int), sdates=st["dates"].to_numpy("datetime64[ns]"))


def load(check: bool = True, st: dict | None = None) -> dict:
    if check and WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    if check and WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("sha256 списка t⁺ или пар (d, t⁺) ≠ пакету — отказ")
    return build(x, st if st is not None else WKD.load())


def _sha(*a) -> str:
    h = hashlib.sha256()
    for v in a:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()[:16]


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = VARS[var]
    x, U = D["x"], D["rv"] / D["F0"]
    e, Z, mask = np.log(U), D["Z"][v["z"]], D["masks"][v["z"]]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        R = np.arange(a, b)
        okR = ~mask[R]
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="")
        if res["active"]:
            T = P[~mask[P]]
            XT, XR = M.std(Z[T], Z[R[okR]])
            p = None if v["fit"] is None else (M.fit_dist(XT, e[T]) if v["fit"] == "dist" else M.fit_point(XT, U[T]))
            hT, hR = M.shape(v["shape"], p, XT), M.shape(v["shape"], p, XR)
            lnA = np.zeros(len(R))
            lnA[okR], k, nclip = M.calibrate(hT, U[T], hR)
            flat = np.full(NP, np.nan) if p is None else np.concatenate(p if isinstance(p, tuple) else [p])
            res.update(nT=len(T), k=k, p=np.pad(flat, (0, NP - len(flat)), constant_values=np.nan), nclip=nclip,
                       nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=_sha(T, XT, XR))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    x, n, mk = D["x"], parts[-1][1], D["masks"][VARS[var]["z"]]
    lnA, done = np.zeros(n), np.zeros(n, bool)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "k", "nclip", "nzclip"] + ["p%d" % i for i in range(NP)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        cols["n_pool"][a:b], cols["n_train"][a:b], cols["k"][a:b], cols["nclip"][a:b], cols["nzclip"][a:b] = r["n"], r["nT"], r["k"], r["nclip"], r["nzclip"]
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnA"] is not None:
            lnA[a:b], done[a:b] = r["lnA"], ~mk[a:b]
    F0 = D["F0"][:n]
    F = np.where(done, F0 * np.exp(lnA), F0)       # до включения и в маске — копия F⁰ (ветка, не пересчёт)
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F,
                       "lnA": np.where(done, lnA, 0.0), "active": act, "masked": mk[:n], "refit": ref})
    for k, v in cols.items():
        df[k] = v
    return df


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    REG.require("K", VARS[var]["id"])
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s — сначала `wk_data --write` (после регистрации)" % WKD.OUT)
    D = load(st=WKD.load(WKD.OUT))
    df = assemble(D, var, walk(D, var))
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой формы %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                          int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def main(argv) -> int:
    if "--run" in argv:
        run(argv[argv.index("--run") + 1] if argv.index("--run") + 1 < len(argv) else "")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
