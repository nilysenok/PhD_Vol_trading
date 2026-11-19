"""W15-HW, склад энергий групп Хаара (карточка `docs/otchety/harj_struct/W15/HW/CARD.md` разд. 2, 3, 5; `DIFF.md` разд. 1, 6; Ж-300, пункт 4).
Статус: DEVELOPMENT. Из тех же баровых доходностей, что и цель Y (`models_v2/daily.py`; сетка слотов и проверка Σ 1e4·r² = RV побитно — `wa_data.bars_table`):
по каждой сессии `daily.build_daily` вектор x (53 слота, 0 в отсутствующем слоте, нули до `N` = 64) -> ортонормированный Хаар J = 6;
энергии e1…e6 (детали уровней), e0 (коэффициент среднего); es = e1 + e2 (короткие), el = e3 + … + e6 + e0 (медленные); rv40 = 1e4·Σ (сумма 4 слотов)²
(независимо от Хаара; тождество el = ¼·rv40); phi = el/rv — вход дня; контроль W15-HWp: esp, elp — r присутствующих слотов переставлены между ними
(ключ `[PERM_SEED, ГГГГММДД]`), то же разложение.
Версия склада `VERSION` — в метаданных parquet; читатель отказывает при другой. До регистрации склад — только scratchpad (`SCR_STORE`);
`--write` (боевой путь `STORE`) — только после регистрации (`w1_reg.require`), иное содержимое при существующем файле — отказ.
Публичное API: `VERSION`, `STORE`, `SCR_STORE`, `COLS`, `TOL_ID`, `PERM_SEED`, `N`, `SHORT`; `haar(G) -> (details, mean)`; `energies(G) -> dict`; `grid(bars, index_days) -> dict`;
`from_bars(bars, index_days) -> DataFrame`; `build(cut)`; `write(path, built=None)`; `load(path=None)`; `identity_bad(df)`; `check()`, `check_perm()`, `check_pit()`, `check_overlap()` (только чтение).
Запуск: python3 -W ignore -m models_v2.s18.whw_data --write-scratch | --write | --check | --check-perm | --check-pit | --check-overlap"""
from __future__ import annotations

import datetime
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2 import daily as DY
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import w12dx_feat as DX          # только диагностика пересечения (c_20); импорт наверху — модуль в замыкании эталона
from models_v2.s18 import wa_data as WA

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/regen/harj_struct/W15/HW/store/whw_days.parquet"       # подкаталог: оценщик берёт *.parquet верхнего уровня
SCR_STORE = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/hw/store/whw_days.parquet")
VERSION = "whw-days-1"
N, J, SHORT = 64, 6, (1, 2)          # длина вектора, уровни, детали короткой группы; остальное и коэффициент среднего — медленная
COLS = ["date", "rv", "es", "el", "e0", "e1", "e2", "e3", "e4", "e5", "e6", "rv40", "n_bars", "phi", "esp", "elp"]
TOL_ID = 1e-12
PERM_SEED = 84498
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
RCK_SHA = "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"
WA_STATE = ROOT / "data/regen/harj_struct/W1/A/state/wa_state.parquet"
AG1 = ROOT / "data/regen/harj_struct/W12/AG/W12-AG1.parquet"
PIT_DATES = ["2019-03-12", "2022-02-24", "2023-05-17", "2026-05-20"]


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bars_sha(b: pd.DataFrame) -> str:
    b = b.sort_values("begin")
    h = hashlib.sha256(b["begin"].to_numpy("datetime64[ms]").astype("int64").tobytes())
    for c in ("open", "close"):
        h.update(b[c].to_numpy(float).tobytes())
    return h.hexdigest()


def haar(G: np.ndarray) -> tuple:
    """G (n, N) -> ([d⁽¹⁾…d⁽ᴶ⁾], a⁽ᴶ⁾): ортонормированный Хаар по строкам; a⁽ʲ⁾_p = (a_{2p} + a_{2p+1})/√2, d⁽ʲ⁾_p = (a_{2p} − a_{2p+1})/√2."""
    a, ds = np.asarray(G, float), []
    for _ in range(J):
        ev, od = a[:, 0::2], a[:, 1::2]
        ds.append((ev - od) / np.sqrt(2.0))
        a = (ev + od) / np.sqrt(2.0)
    return ds, a[:, 0]


def energies(G: np.ndarray) -> dict:
    """Энергии с масштабом 1e4: e1…e6 — детали уровней, e0 — коэффициент среднего; es, el — группы (из коэффициентов, независимо от rv)."""
    ds, a = haar(G)
    e = {"e%d" % (j + 1): (ds[j] ** 2).sum(1) * DY.SCALE for j in range(J)}
    e["e0"] = a ** 2 * DY.SCALE
    e["es"] = sum(e["e%d" % j] for j in SHORT)
    e["el"] = sum(e["e%d" % j] for j in range(1, J + 1) if j not in SHORT) + e["e0"]
    return e


def grid(bars: pd.DataFrame, index_days="auto") -> dict:
    """Бары -> дни `build_daily`, сетка (n, N): r в слоте бара, 0 в отсутствующем слоте и в дополнении; маска присутствия."""
    dd, _ = DY.build_daily(bars, index_days)
    t = WA.bars_table(bars, dd)          # слот = (минуты − 600)/10; вне сетки, два бара в слоте, Σ 1e4·r² ≠ RV — отказ
    days = pd.DatetimeIndex(dd.index)
    i = days.get_indexer(pd.DatetimeIndex(t["date"]))
    G, pr = np.zeros((len(days), N)), np.zeros((len(days), N), bool)
    G[i, t["slot"].to_numpy()], pr[i, t["slot"].to_numpy()] = t["r"].to_numpy(float), True
    if pr.sum() != len(t) or (i < 0).any():
        raise SystemExit("whw: два бара в одном слоте или бар вне дней build_daily")
    return dict(days=days, dd=dd, G=G, pr=pr)


def perm_grid(G: np.ndarray, pr: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """r присутствующих слотов переставлены между присутствующими слотами (ключ [PERM_SEED, ГГГГММДД]); отсутствующие слоты и дополнение — 0."""
    out = np.zeros_like(G)
    for s, day in enumerate(days):
        k = np.flatnonzero(pr[s])
        out[s, k] = G[s, k][np.random.default_rng([PERM_SEED, int(day.strftime("%Y%m%d"))]).permutation(len(k))]
    return out


def from_bars(bars: pd.DataFrame, index_days="auto") -> pd.DataFrame:
    g = grid(bars, index_days)
    G, days, dd = g["G"], g["days"], g["dd"]
    e, ep = energies(G), energies(perm_grid(G, g["pr"], days))
    b40 = G.reshape(len(days), N // 4, 4).sum(2)
    out = pd.DataFrame({"date": days.to_numpy("datetime64[ns]"), "rv": dd["rv"].to_numpy(float)})
    for k in ("es", "el", "e0", "e1", "e2", "e3", "e4", "e5", "e6"):
        out[k] = e[k]
    out["rv40"] = (b40 ** 2).sum(1) * DY.SCALE
    out["n_bars"] = dd["n_bars"].to_numpy(int)
    out["phi"] = out["el"] / out["rv"]
    out["esp"], out["elp"] = ep["es"], ep["el"]
    return out[COLS].reset_index(drop=True)


def build(cut=LAST_SESSION) -> tuple:
    src = Src()
    b = src.bars("SBER", cut)
    return from_bars(b, src.index_days(cut)), bars_sha(b)


def _rel(x, rv) -> np.ndarray:
    return np.abs(np.asarray(x, float) - rv) / rv


def identity_bad(df: pd.DataFrame) -> list:
    """На каждой сессии: es + el = rv, Σ e0…e6 = rv, el = ¼·rv40, esp + elp = rv (≤ TOL_ID отн.); всё конечно, энергии ≥ 0, phi ∈ [0; 1]."""
    rv = df["rv"].to_numpy(float)
    tests = {"E_S + E_L ≠ RV": df["es"] + df["el"], "Σ энергий уровней ≠ RV": df[["e%d" % j for j in range(J + 1)]].sum(1),
             "E_L ≠ ¼·RV₄₀": 4.0 * df["el"] - df["rv40"] + rv, "перестановка баров меняет RV": df["esp"] + df["elp"]}
    bad = ["%s сверх %.0e на %d сессиях (max %.2e)" % (k, TOL_ID, int((_rel(v, rv) > TOL_ID).sum()), _rel(v, rv).max()) for k, v in tests.items() if not (_rel(v, rv) <= TOL_ID).all()]
    num = df[COLS[1:]].to_numpy(float)
    ok = np.isfinite(num).all() and (df[["es", "el", "esp", "elp", "e0", "e1", "e2", "e3", "e4", "e5", "e6"]].to_numpy() >= 0).all() and df["phi"].between(0, 1).all()
    return bad + ([] if ok else ["нечисловые или отрицательные энергии, или phi ∉ [0; 1]"])


def _meta(bsha: str) -> dict:
    return {"v": VERSION, "code_sha256": sha_file(__file__), "bars_sha256": bsha, "built_at": datetime.datetime.now().isoformat(timespec="seconds")}


def read_meta(path) -> dict:
    return {k.decode(): v.decode() for k, v in (pq.read_metadata(path).metadata or {}).items() if k != b"pandas"}


def load(path=None) -> pd.DataFrame:
    path = Path(path or (STORE if STORE.exists() else SCR_STORE))
    if not path.exists():
        raise SystemExit("нет склада %s — `whw_data --write-scratch` (до регистрации) или `--write` (после)" % path)
    if read_meta(path).get("v") != VERSION:
        raise SystemExit("склад HW: версия %r ≠ %r — отказ" % (read_meta(path).get("v"), VERSION))
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df[COLS]


def write(path, built=None) -> bool:
    """True — записано; False — то же содержимое, файл не тронут; иное содержимое при существующем файле — отказ. Отказ при нарушении тождеств — до записи."""
    days, bsha = built or build()
    bad = identity_bad(days)
    if bad:
        raise SystemExit("склад HW: %s — запись отказана" % "; ".join(bad))
    path = Path(path)
    if path.exists():
        same = read_meta(path).get("bars_sha256") == bsha and read_meta(path).get("code_sha256") == sha_file(__file__)
        try:
            pd.testing.assert_frame_equal(load(path), days, check_exact=True)
        except AssertionError:
            same = False
        if not same:
            raise SystemExit("склад HW существует с иным содержимым — перезапись запрещена")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(days, preserve_index=False)
    tmp = path.parent / (path.name + ".tmp")
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), **{k.encode(): v.encode() for k, v in _meta(bsha).items()}}), tmp)
    tmp.replace(path)
    return True


def _rck_pairs(rv: bool) -> pd.DataFrame:
    if sha_file(RCK) != RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    return pd.read_parquet(RCK, columns=["d", "t_plus"] + (["rv"] if rv else []))


def check() -> list:
    """Только чтение. Тождества на каждой сессии; склад scratchpad = пересборке побитно; rv склада = rv rck на 2198 t⁺ побитно; все d окна в складе. QLIKE не считается."""
    days, bsha = build()
    bad = identity_bad(days)
    rv = days["rv"].to_numpy(float)
    nb = days["n_bars"].to_numpy(int)
    print("склад HW: сессий %d (%s…%s), баров %d; max отн.: E_S + E_L − RV %.2e, Σ уровней − RV %.2e, E_L − ¼RV₄₀ %.2e, перестановка %.2e (допуск %.0e); "
          "E_S + E_L = RV побитно на %d; длины сессий: %s" % (len(days), days["date"].min().date(), days["date"].max().date(), int(nb.sum()),
                                                            _rel(days["es"] + days["el"], rv).max(), _rel(days[["e%d" % j for j in range(J + 1)]].sum(1), rv).max(),
                                                            _rel(4.0 * days["el"] - days["rv40"] + rv, rv).max(), _rel(days["esp"] + days["elp"], rv).max(), TOL_ID,
                                                            int(((days["es"] + days["el"]).to_numpy() == rv).sum()), dict(zip(*np.unique(nb, return_counts=True)))))
    for p in (SCR_STORE, STORE):
        if p.exists():
            same = load(p).equals(days) and read_meta(p).get("bars_sha256") == bsha
            print("склад %s = пересборке побитно: %s" % (p.name if p == STORE else "scratchpad", same))
            bad += [] if same else ["записанный склад %s ≠ пересборке" % p]
    x = _rck_pairs(True)
    s = days.set_index("date")
    tp, d = pd.DatetimeIndex(x["t_plus"]), pd.DatetimeIndex(x["d"])
    miss = int((~tp.isin(s.index)).sum() + (~d.isin(s.index)).sum())
    eq = miss == 0 and np.array_equal(s["rv"].reindex(tp).to_numpy(float), x["rv"].to_numpy(float))
    print("rck: пар %d; дат t⁺ и d вне склада %d; rv склада на t⁺ = rv rck побитно: %s" % (len(x), miss, eq))
    return bad + ([] if eq else ["rv склада на t⁺ ≠ rv rck побитно или нет дат"])


def check_perm() -> list:
    """Только чтение. Перестановка HWp: набор r дня побитно (отсортированные строки), присутствие слотов, RV (≤ TOL_ID); не слепа — меняет E_L на большинстве сессий."""
    src = Src()
    g = grid(src.bars("SBER", LAST_SESSION), src.index_days(LAST_SESSION))
    P = perm_grid(g["G"], g["pr"], g["days"])
    same_set = np.array_equal(np.sort(np.where(g["pr"], g["G"], np.inf), 1), np.sort(np.where(g["pr"], P, np.inf), 1))
    zero = not np.any(P[~g["pr"]])
    rv = g["dd"]["rv"].to_numpy(float)
    e, ep = energies(g["G"]), energies(P)
    er = _rel(ep["es"] + ep["el"], rv).max()
    moved = float(np.mean(ep["el"] != e["el"]))
    phi, phip = e["el"] / rv, ep["el"] / rv
    print("перестановка баров: набор r каждой сессии побитно: %s; отсутствующие слоты и дополнение = 0: %s; E_S,π + E_L,π = RV: max отн. %.2e; E_L изменена на %.3f сессий; "
          "среднее φ = %.4f, φ_π = %.4f (без автокорреляции ¼)" % (same_set, zero, er, moved, float(phi.mean()), float(phip.mean())))
    return [] if same_set and zero and er <= TOL_ID and moved > 0.9 else ["перестановка нарушает набор r, нули или RV, либо слепа"]


def _corrupt(bars: pd.DataFrame, s) -> pd.DataFrame:
    """Бары сессий > s: каждый второй бар целиком ×7, остальные — перестановка O, H, L, C между барами (каждый бар валиден)."""
    b = bars.copy()
    idx = np.flatnonzero((b["begin"].dt.normalize() > pd.Timestamp(s)).to_numpy())
    cols = ["open", "high", "low", "close"]
    v = b[cols].to_numpy(float)
    v[idx[::2]] *= 7.0
    odd = idx[1::2]
    v[odd] = v[odd][np.random.default_rng(84402).permutation(len(odd))]
    b[cols] = v
    return b


def check_pit() -> list:
    """Порча баров после сессии s* не меняет строк склада ≤ s* (все колонки), а строку s* + 1 меняет (проверка не слепа). Только чтение."""
    src = Src()
    bars, idays = src.bars("SBER", LAST_SESSION), src.index_days(LAST_SESSION)
    base = from_bars(bars, idays).set_index("date")
    bad = []
    for s in PIT_DATES:
        c = from_bars(_corrupt(bars, s), idays).set_index("date")
        up = base.index <= pd.Timestamp(s)
        same = all(np.array_equal(base[k][up].to_numpy(), c[k].reindex(base.index[up]).to_numpy()) for k in COLS[1:])
        nxt = base.index[~up][0]
        moved = not np.array_equal(base.loc[nxt, ["phi", "el", "rv"]].to_numpy(float), c.loc[nxt, ["phi", "el", "rv"]].to_numpy(float))
        print("pit склада: s* = %s — строки ≤ s* побитно: %s; строка %s изменилась (порча действенна): %s" % (s, same, nxt.date(), moved))
        bad += [] if same and moved else ["PIT склада нарушен или проверка слепа при s* = %s" % s]
    return bad


def _r2(y: np.ndarray, Xs: list) -> float:
    X = np.column_stack([np.ones(len(y))] + Xs)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1.0 - np.var(y - X @ b) / np.var(y))


def check_overlap() -> list:
    """Только входы дня d (цели t⁺ не читаются). Сверка: RV − E₁ = ½·RV₂₀ кода W12-DX (`w12dx_feat.sber`, c_20) на всех сессиях; печать R² входа φ_d на 2198 датах d:
    на c_20; на c_20 + ỹ W1-A (dyn года d − LG, `wa_state`); на c_20 + ỹ + ΔH AG (`W12-AG1.dH`, активные строки)."""
    days = build()[0].set_index("date")
    f, _ = DX.sber(Src(), LAST_SESSION)
    c20 = pd.Series(f["c_20"], index=f["days"]).reindex(days.index).to_numpy(float)
    mine = np.log(2.0 * (days["rv"] - days["e1"]) / days["rv"]).to_numpy(float)
    dc = np.abs(mine - c20)
    bad = [] if np.isfinite(c20).all() and (dc <= TOL_ID).all() else ["RV − E₁ ≠ ½·RV₂₀ DX сверх %.0e на %d сессиях" % (TOL_ID, int((~(dc <= TOL_ID)).sum()))]
    print("c_20 DX против ln(2(RV − E₁)/RV): сессий %d, max |Δ| %.2e (допуск %.0e)" % (len(dc), float(np.nanmax(dc)), TOL_ID))
    x = _rck_pairs(False)
    d = pd.DatetimeIndex(x["d"])
    phi = days["phi"].reindex(d).to_numpy(float)
    cz = pd.Series(c20, index=days.index).reindex(d).to_numpy(float)
    wa = pd.read_parquet(WA_STATE, columns=["date", "LG"] + ["dyn_%d" % y for y in range(2018, 2027)]).set_index("date").reindex(d)
    yd = np.array([wa.iloc[i]["dyn_%d" % t.year] - wa.iloc[i]["LG"] for i, t in enumerate(d)])
    ag = pd.read_parquet(AG1, columns=["d", "dH", "active"])
    dh = np.where(ag["active"].to_numpy(bool), ag["dH"].to_numpy(float), np.nan)
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)  # noqa: E731
    ok3 = np.isfinite(phi) & np.isfinite(cz) & np.isfinite(yd)
    ok4 = ok3 & np.isfinite(dh)
    r = {"c_20": _r2(z(phi)[ok3], [cz[ok3]]), "c_20 + ỹ W1-A": _r2(z(phi)[ok3], [cz[ok3], yd[ok3]]),
         "c_20 + ỹ W1-A + ΔH AG": _r2(z(phi)[ok4], [cz[ok4], yd[ok4], dh[ok4]]), "только ΔH AG": _r2(z(phi)[ok4], [dh[ok4]]), "только ỹ W1-A": _r2(z(phi)[ok3], [yd[ok3]])}
    print("входы: sha wa_state %s…, W12-AG1 %s…; дат d %d (с ỹ %d, с активным ΔH %d); corr(φ, c_20) = %.3f" % (sha_file(WA_STATE)[:12], sha_file(AG1)[:12], len(d), int(ok3.sum()),
                                                                                                      int(ok4.sum()), float(np.corrcoef(phi[ok3], cz[ok3])[0, 1])))
    for k, v in r.items():
        print("R² φ_d на %s: %.3f; остаётся нового (1 − R²): %.3f" % (k, v, 1.0 - v))
    return bad + ([] if len(d) == 2198 and np.isfinite(phi).all() else ["φ_d не на всех 2198 датах d"])


def main(argv) -> int:
    if "--write-scratch" in argv or "--write" in argv:
        if "--write" in argv:
            from models_v2.s18 import w1_reg as REG
            REG.require("HW", "W15-HW1")        # боевой склад — только после регистрации
        p = STORE if "--write" in argv else SCR_STORE
        print("записано" if write(p) else "без изменений", p)
        return 0
    for k, f in {"--check": check, "--check-perm": check_perm, "--check-pit": check_pit, "--check-overlap": check_overlap}.items():
        if k in argv:
            bad = f()
            print("OK" if not bad else "FAIL: " + "; ".join(bad))
            return 0 if not bad else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
