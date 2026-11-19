"""W15-SV, склад полудисперсий (карточка `docs/otchety/harj_struct/W15/SV/CARD.md` разд. 3, 5; `DIFF.md` разд. 5; Ж-300, пункт 3).
Статус: DEVELOPMENT. Из тех же баровых доходностей, что и цель Y (`models_v2/daily.py`: основная сессия 10:00–18:40, r₁ = ln(close₁/open₁), далее close-к-close):
по каждой сессии индекса `daily.build_daily` (все исключения цели; календарь IMOEX — `Src().index_days`) —
rv (= `build_daily` побитно), yp = 1e4·Σ r²·1[r > 0], ym = 1e4·Σ r²·1[r < 0] (считаются независимо; Y⁺ + Y⁻ = Y с допуском `TOL_ID` относительно Y),
n_pos, n_neg, n_zero, n_bars; входы дня: a = (yp − ym)/rv, rho = Σ r / √Σ r²; контроль W15-SV1p: ypp, ymp — знаки баров с r ≠ 0 переставлены между ними
внутри сессии (ключ `[PERM_SEED, ГГГГММДД]`), модули и числа +, −, 0 сохранены.
Версия склада `VERSION` — в метаданных parquet; читатель отказывает при другой. До регистрации склад — только scratchpad (`SCR_STORE`);
`--write` (боевой путь `STORE`) — только после регистрации (`w1_reg.require`), иное содержимое при существующем файле — отказ.
Публичное API: `VERSION`, `STORE`, `SCR_STORE`, `COLS`, `TOL_ID`, `PERM_SEED`; `from_bars(bars, index_days) -> DataFrame`; `build(cut) -> (DataFrame, bars_sha)`;
`write(path, built=None) -> bool`; `load(path=None) -> DataFrame`; `identity_bad(df) -> list`; `check() / check_v2() / check_pit() -> list` (только чтение).
Запуск: python3 -W ignore -m models_v2.s18.wsv_data --write-scratch | --write | --check | --check-v2 | --check-pit"""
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

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/regen/harj_struct/W15/SV/store/wsv_days.parquet"       # подкаталог: оценщик берёт *.parquet верхнего уровня
SCR_STORE = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/sv/store/wsv_days.parquet")
VERSION = "wsv-days-1"
COLS = ["date", "rv", "yp", "ym", "n_pos", "n_neg", "n_zero", "n_bars", "a", "rho", "ypp", "ymp"]
TOL_ID = 1e-12
PERM_SEED = 84398
V2 = ROOT / "data/regen/harj_hybrid_v2/m10_daily.parquet"
V2_SHA = "3373172e162ffeb62bd383ba6db04927daf851ec8bcc71242ae6e2ad84107522"
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
RCK_SHA = "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"
PIT_DATES = ["2019-03-12", "2022-02-24", "2023-05-17", "2026-05-20"]


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bars_sha(b: pd.DataFrame) -> str:
    b = b.sort_values("begin")
    h = hashlib.sha256(b["begin"].to_numpy("datetime64[ms]").astype("int64").tobytes())
    for c in ("open", "close"):
        h.update(b[c].to_numpy(float).tobytes())
    return h.hexdigest()


def _perm(x: np.ndarray, q: np.ndarray, day) -> tuple:
    """Знаки баров с r ≠ 0 переставлены между ними (бар с r = 0 знака не получает и не отдаёт: его q = 0): бар i получает знак бара perm[i]; модули q сохранены.
    -> (Σ q·1[+], Σ q·1[−]) без масштаба; числа +, −, 0 и Σ q сохраняются."""
    nz = np.flatnonzero(x != 0)
    sg = np.sign(x)
    sg[nz] = sg[nz][np.random.default_rng([PERM_SEED, int(pd.Timestamp(day).strftime("%Y%m%d"))]).permutation(len(nz))]
    return float(np.sum(np.where(sg > 0, q, 0.0))), float(np.sum(np.where(sg < 0, q, 0.0)))


def from_bars(bars: pd.DataFrame, index_days="auto") -> pd.DataFrame:
    """Бары SBER -> склад по сессиям индекса `daily.build_daily` (те же даты и тот же rv)."""
    dd, _ = DY.build_daily(bars, index_days)
    r = DY.intraday_returns(DY.main_session(bars))
    r = r[r["date"].isin(dd.index)].reset_index(drop=True)
    x = r["r"].to_numpy(float)
    q = x * x
    f = pd.DataFrame({"date": r["date"], "yp": np.where(x > 0, q, 0.0), "ym": np.where(x < 0, q, 0.0), "qs": q, "rs": x,
                      "n_pos": (x > 0).astype(int), "n_neg": (x < 0).astype(int), "n_zero": (x == 0).astype(int)})
    g = f.groupby("date").sum().reindex(dd.index)
    g[["yp", "ym"]] *= DY.SCALE         # сумма, затем масштаб — тот же порядок, что у rv (`daily.py:86`, `:90`)
    pp = {day: _perm(gx["r"].to_numpy(float), gx["r"].to_numpy(float) ** 2, day) for day, gx in r.groupby("date")}
    rv = dd["rv"].to_numpy(float)
    out = pd.DataFrame({"date": dd.index.astype("datetime64[ns]"), "rv": rv, "yp": g["yp"].to_numpy(float), "ym": g["ym"].to_numpy(float),
                        "n_pos": g["n_pos"].to_numpy(int), "n_neg": g["n_neg"].to_numpy(int), "n_zero": g["n_zero"].to_numpy(int), "n_bars": dd["n_bars"].to_numpy(int)})
    out["a"] = (out["yp"] - out["ym"]) / out["rv"]
    out["rho"] = g["rs"].to_numpy(float) / np.sqrt(g["qs"].to_numpy(float))
    out["ypp"] = np.array([pp[d][0] for d in dd.index]) * DY.SCALE
    out["ymp"] = np.array([pp[d][1] for d in dd.index]) * DY.SCALE
    return out[COLS].reset_index(drop=True)


def build(cut=LAST_SESSION) -> tuple:
    src = Src()
    b = src.bars("SBER", cut)
    return from_bars(b, src.index_days(cut)), bars_sha(b)


def identity_bad(df: pd.DataFrame) -> list:
    """Тождества на каждой дате: |yp + ym − rv| ≤ TOL_ID·rv, |ypp + ymp − rv| ≤ TOL_ID·rv, n_pos + n_neg + n_zero = n_bars, части ≥ 0, a ∈ [−1; 1], всё конечно."""
    rv = df["rv"].to_numpy(float)
    e1 = np.abs(df["yp"] + df["ym"] - rv) / rv
    e2 = np.abs(df["ypp"] + df["ymp"] - rv) / rv
    bad = [] if (e1 <= TOL_ID).all() else ["Y⁺ + Y⁻ ≠ Y сверх %.0e на %d датах (max %.2e)" % (TOL_ID, int((e1 > TOL_ID).sum()), e1.max())]
    bad += [] if (e2 <= TOL_ID).all() else ["перестановка знаков меняет Y сверх допуска на %d датах" % int((e2 > TOL_ID).sum())]
    bad += [] if (df["n_pos"] + df["n_neg"] + df["n_zero"] == df["n_bars"]).all() else ["n_pos + n_neg + n_zero ≠ n_bars"]
    num = df[["rv", "yp", "ym", "a", "rho", "ypp", "ymp"]].to_numpy(float)
    bad += [] if np.isfinite(num).all() and (num[:, [1, 2, 5, 6]] >= 0).all() and (np.abs(df["a"]) <= 1).all() else ["нечисловые, отрицательные части или |a| > 1"]
    return bad


def _meta(bsha: str) -> dict:
    return {"v": VERSION, "code_sha256": sha_file(__file__), "bars_sha256": bsha, "built_at": datetime.datetime.now().isoformat(timespec="seconds")}


def read_meta(path) -> dict:
    return {k.decode(): v.decode() for k, v in (pq.read_metadata(path).metadata or {}).items() if k != b"pandas"}


def load(path=None) -> pd.DataFrame:
    path = Path(path or (STORE if STORE.exists() else SCR_STORE))
    if not path.exists():
        raise SystemExit("нет склада %s — `wsv_data --write-scratch` (до регистрации) или `--write` (после)" % path)
    if read_meta(path).get("v") != VERSION:
        raise SystemExit("склад SV: версия %r ≠ %r — отказ" % (read_meta(path).get("v"), VERSION))
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df[COLS]


def write(path, built=None) -> bool:
    """True — записано; False — то же содержимое, файл не тронут; иное содержимое при существующем файле — отказ. Отказ при нарушении тождеств — до записи."""
    days, bsha = built or build()
    bad = identity_bad(days)
    if bad:
        raise SystemExit("склад SV: %s — запись отказана" % "; ".join(bad))
    path = Path(path)
    if path.exists():
        same = read_meta(path).get("bars_sha256") == bsha and read_meta(path).get("code_sha256") == sha_file(__file__)
        try:
            pd.testing.assert_frame_equal(load(path), days, check_exact=True)
        except AssertionError:
            same = False
        if not same:
            raise SystemExit("склад SV существует с иным содержимым — перезапись запрещена")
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
    """Только чтение. Тождества на каждой дате; склад scratchpad = пересборке побитно; rv склада = rv rck на 2198 t⁺ побитно; все d окна в складе. QLIKE не считается."""
    days, bsha = build()
    bad = identity_bad(days)
    rv = days["rv"].to_numpy(float)
    e1, e2 = np.abs(days["yp"] + days["ym"] - rv) / rv, np.abs(days["ypp"] + days["ymp"] - rv) / rv
    nbit = int(((days["yp"] + days["ym"]).to_numpy() == rv).sum())
    print("склад SV: сессий %d (%s…%s), баров %d; Y⁺ + Y⁻ = Y: max отн. %.2e (допуск %.0e), побитно на %d из %d; перестановка: max отн. %.2e; баров r = 0: %d"
          % (len(days), days["date"].min().date(), days["date"].max().date(), int(days["n_bars"].sum()), e1.max(), TOL_ID, nbit, len(days), e2.max(), int(days["n_zero"].sum())))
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


def check_v2() -> list:
    """Сверка с V2 `m10_daily` (`hv2_m10.aggregate`: rs_pos, rs_neg, rv) на общих датах (V2 кончается 2026-02-27). Только чтение."""
    if sha_file(V2) != V2_SHA:
        return ["sha256 m10_daily.parquet ≠ зафиксированному"]
    v = pd.read_parquet(V2, columns=["rv", "rs_pos", "rs_neg"])        # дата — индекс файла
    v.index = pd.DatetimeIndex(v.index).astype("datetime64[ns]")
    s = build()[0].set_index("date")
    com = s.index.intersection(v.index)
    only_s, only_v = s.index[s.index <= v.index.max()].difference(v.index), v.index.difference(s.index)
    bad = []
    for a, b in (("rv", "rv"), ("yp", "rs_pos"), ("ym", "rs_neg")):
        x, y = s[a].reindex(com).to_numpy(float), v[b].reindex(com).to_numpy(float)
        e = np.abs(x - y) / s["rv"].reindex(com).to_numpy(float)
        print("V2: %s ↔ %s на %d общих датах: побитно %d, max отн. к Y %.2e" % (a, b, len(com), int((x == y).sum()), float(e.max())))
        bad += [] if (e <= TOL_ID).all() else ["%s ≠ V2 %s сверх %.0e на %d датах" % (a, b, TOL_ID, int((e > TOL_ID).sum()))]
    print("V2: дат склада SV ≤ %s нет в V2: %d %s; дат V2 нет в складе SV: %d %s; дат SV после конца V2: %d"
          % (v.index.max().date(), len(only_s), [str(t.date()) for t in only_s[:5]], len(only_v), [str(t.date()) for t in only_v[:5]], int((s.index > v.index.max()).sum())))
    return bad + ([] if len(only_s) == 0 and len(only_v) == 0 else ["календари склада SV и V2 на общем отрезке расходятся"])


def _corrupt(bars: pd.DataFrame, s) -> pd.DataFrame:
    """Бары сессий > s: каждый второй бар целиком ×7, остальные — перестановка O, H, L, C между барами (каждый бар валиден)."""
    b = bars.copy()
    idx = np.flatnonzero((b["begin"].dt.normalize() > pd.Timestamp(s)).to_numpy())
    cols = ["open", "high", "low", "close"]
    v = b[cols].to_numpy(float)
    v[idx[::2]] *= 7.0
    odd = idx[1::2]
    v[odd] = v[odd][np.random.default_rng(84302).permutation(len(odd))]
    b[cols] = v
    return b


def check_pit() -> list:
    """Порча баров после сессии s* не меняет строк склада ≤ s* (a, rho, yp, ym, rv, перестановку), а строку s* + 1 меняет (проверка не слепа). Только чтение."""
    src = Src()
    bars, idays = src.bars("SBER", LAST_SESSION), src.index_days(LAST_SESSION)
    base = from_bars(bars, idays).set_index("date")
    bad = []
    for s in PIT_DATES:
        c = from_bars(_corrupt(bars, s), idays).set_index("date")
        up = base.index <= pd.Timestamp(s)
        same = all(np.array_equal(base[k][up].to_numpy(), c[k].reindex(base.index[up]).to_numpy()) for k in COLS[1:])
        nxt = base.index[~up][0]
        moved = not np.array_equal(base.loc[nxt, ["a", "rho", "rv"]].to_numpy(float), c.loc[nxt, ["a", "rho", "rv"]].to_numpy(float))
        print("pit склада: s* = %s — строки ≤ s* побитно: %s; строка %s изменилась (порча действенна): %s" % (s, same, nxt.date(), moved))
        bad += [] if same and moved else ["PIT склада нарушен или проверка слепа при s* = %s" % s]
    return bad


def main(argv) -> int:
    if "--write-scratch" in argv or "--write" in argv:
        if "--write" in argv:
            from models_v2.s18 import w1_reg as REG
            REG.require("SV", "W15-SV1")        # боевой склад — только после регистрации
        p = STORE if "--write" in argv else SCR_STORE
        print("записано" if write(p) else "без изменений", p)
        return 0
    for k, f in {"--check": check, "--check-v2": check_v2, "--check-pit": check_pit}.items():
        if k in argv:
            bad = f()
            print("OK" if not bad else "FAIL: " + "; ".join(bad))
            return 0 if not bad else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
