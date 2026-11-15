"""S-RR, лист RR-DATA: склад цели — реализованный диапазон баров M10 SBER (`docs/otchety/harj_struct/S_RR_SPEC.md` разд. 2, 9).

RR_s = 1e4·(Σ_k p_k + Σ_{k≥2} g_k), p_k = (ln H − ln L)²/(4 ln 2), g_k = (ln O_k − ln C_{k−1})² (%²). ĉ_s — по 250 сессиям строго раньше s.
Склад `RR/rr_days.parquet` с версией "rr-1"; читатель отказывает при другой версии. Проверки — `rr_data_chk`, `rr_data_pit`.
Запуск: python3 -W ignore -m models_v2.s18.rr_data --write | --check | --check-def | --check-pit
"""
from __future__ import annotations

import datetime
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2 import daily as D
from models_v2.s17.fwd_src import LAST_SESSION, Src

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "data/regen/harj_struct/RR/rr_days.parquet"
VERSION = "rr-1"
RULE_SHA = "726aed54a0bbe8fdd5d1fdebed26968105f450acf5cd0a35710bdf75474fcb7b"
W = 250
COLS = ["date", "rv", "P", "G", "rr", "c_hat", "rv_star", "s_slow", "e_daily", "n_bars", "zero_share"]


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bars_sha(b: pd.DataFrame) -> str:
    b = b.sort_values("begin")
    h = hashlib.sha256(b["begin"].to_numpy("datetime64[ms]").astype("int64").tobytes())
    for c in ("open", "high", "low", "close"):
        h.update(b[c].to_numpy(float).tobytes())
    return h.hexdigest()


def _ohlc(bars: pd.DataFrame, dd: pd.DataFrame):
    m = D.main_session(bars).sort_values("begin").reset_index(drop=True)
    m = m[m["begin"].dt.normalize().isin(dd.index)].reset_index(drop=True)
    day = m["begin"].dt.normalize().to_numpy()
    o, h, l, c = (m[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    bad = (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (l <= 0)
    if bad.any():   # Д4: не исправлять — отказ с перечнем
        raise SystemExit("RR: нарушение OHLC в днях: %s" % ", ".join(str(x)[:10] for x in sorted(set(day[bad]))))
    return day, o, h, l, c


def _day_sums(day, o, h, l, c, dd):
    p = np.log(h / l) ** 2 / (4.0 * math.log(2.0))
    prev = pd.Series(c).groupby(day).shift(1).to_numpy()
    g = np.where(np.isnan(prev), 0.0, np.log(o / np.where(np.isnan(prev), 1.0, prev)) ** 2)
    out = [pd.Series(a).groupby(day).sum().reindex(dd.index).to_numpy() * 1e4 for a in (p, g)]
    return out[0], out[1], pd.Series(h == l).groupby(day).mean().reindex(dd.index).to_numpy()


def chat_of(rv: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """ĉ_i = Σ RV / Σ RR по W позициям строго раньше i; NaN при меньшем числе."""
    out = np.full(len(rv), np.nan)
    for i in range(W, len(rv)):
        out[i] = rv[i - W:i].sum() / rr[i - W:i].sum()
    return out


def slow_mean(lr: np.ndarray) -> np.ndarray:
    """mean ln(RR/RV) по W сессиям строго раньше i."""
    out = np.full(len(lr), np.nan)
    for i in range(W, len(lr)):
        out[i] = lr[i - W:i].mean()
    return out


def from_bars(bars: pd.DataFrame, index_days="auto") -> pd.DataFrame:
    """Бары SBER -> склад по сессиям индекса `daily.build_daily` (все исключения RV цели; index_days — даты сессий IMOEX, как в окне M)."""
    dd, _ = D.build_daily(bars, index_days)
    P, G, zs = _day_sums(*_ohlc(bars, dd), dd)
    rr, rv = P + G, dd["rv"].to_numpy(float)
    if not (rr > 0).all():
        raise SystemExit("RR: rr <= 0 в днях: %s" % ", ".join(str(x)[:10] for x in dd.index[~(rr > 0)]))
    ch, lr = chat_of(rv, rr), np.log(rr / rv)
    sm = slow_mean(lr)
    df = pd.DataFrame({"date": dd.index.astype("datetime64[ns]"), "rv": rv, "P": P, "G": G, "rr": rr, "c_hat": ch, "rv_star": ch * rr,
                       "s_slow": np.log(ch) + sm, "e_daily": lr - sm, "n_bars": dd["n_bars"].to_numpy(int), "zero_share": zs})
    return df[COLS].reset_index(drop=True)


def build(cut=LAST_SESSION):
    src = Src()
    b = src.bars("SBER", cut)
    return from_bars(b, src.index_days(cut)), bars_sha(b)


def rr_days(cut=LAST_SESSION) -> pd.DataFrame:
    return build(cut)[0]


def targets(x: pd.DataFrame, days: pd.DataFrame) -> dict:
    """Цели на парах окна M: rv (= x.rv, сверка побитно), rv_star = ĉ·RR, rv_l = RV·e^s, delta = ln(rv_star/rv) дня t⁺."""
    d, tp = days.set_index("date"), pd.DatetimeIndex(x["t_plus"])
    rv = x["rv"].to_numpy(float)
    if not np.array_equal(rv, d["rv"].reindex(tp).to_numpy(float)):
        raise SystemExit("RR: rv пар окна ≠ rv склада (побитно)")
    ys, ss = d["rv_star"].reindex(tp).to_numpy(float), d["s_slow"].reindex(tp).to_numpy(float)
    if not (np.isfinite(ys).all() and np.isfinite(ss).all()):
        raise SystemExit("RR: ĉ не определён на t⁺ пар")
    return dict(rv=rv, rv_star=ys, rv_l=rv * np.exp(ss), delta=np.log(ys / rv))


def perm_target(x: pd.DataFrame, days: pd.DataFrame, D_) -> np.ndarray:
    """S-RRKp на переоценке D: δ перестановкой внутри календарного года среди сессий t ≤ D (закрытых), без переноса между годами.
    Пары, у которых t⁺ > D (не закрыты), остаются RV — в обучении на дате D не участвуют."""
    D_ = pd.Timestamp(D_)
    d = days.set_index("date")
    delta = np.log(d["rv_star"] / d["rv"])
    tp, out = pd.DatetimeIndex(x["t_plus"]), x["rv"].to_numpy(float).copy()
    for y in sorted(set(tp.year)):
        k = d.index[(d.index.year == y) & (d.index <= D_) & np.isfinite(delta.to_numpy())]
        if len(k) == 0:
            continue
        perm = np.random.default_rng([y, int(D_.strftime("%Y%m%d"))]).permutation(len(k))
        new = delta.reindex(k).to_numpy()[perm]
        sel = np.flatnonzero((tp.year == y) & (tp <= D_))
        out[sel] = out[sel] * np.exp(new[k.get_indexer(tp[sel])])
    return out


def _meta(bsha: str) -> dict:
    return {"v": VERSION, "code_sha256": sha_file(__file__), "bars_sha256": bsha, "rule_sha256": RULE_SHA,
            "built_at": datetime.datetime.now().isoformat(timespec="seconds")}


def read_meta(path=PATH) -> dict:
    return {k.decode(): v.decode() for k, v in (pq.read_metadata(path).metadata or {}).items() if k != b"pandas"}


def load(path=PATH) -> pd.DataFrame:
    if read_meta(path).get("v") != VERSION:
        raise SystemExit("RR: версия склада %r ≠ %r" % (read_meta(path).get("v"), VERSION))
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df[COLS]


def write(path=PATH, built=None) -> bool:
    """True — записано; False — то же содержимое, файл не тронут; иное содержимое при существующем файле — отказ."""
    days, bsha = built or build()
    path = Path(path)
    if path.exists():
        old = load(path)
        same = read_meta(path).get("bars_sha256") == bsha and read_meta(path).get("rule_sha256") == RULE_SHA
        try:
            pd.testing.assert_frame_equal(old, days, check_exact=True)
        except AssertionError:
            same = False
        if not same:
            raise SystemExit("RR: склад существует с иным содержимым — перезапись запрещена")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(days, preserve_index=False)
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), **{k.encode(): v.encode() for k, v in _meta(bsha).items()}}), path)
    return True


def main(argv) -> int:
    from models_v2.s18 import rr_data_chk as CK
    from models_v2.s18 import rr_data_pit as PT
    if "--write" in argv:
        print("записано" if write() else "без изменений", PATH)
        return 0
    cmds = {"--check": CK.check, "--check-def": CK.check_def, "--check-pit": PT.check_pit}
    for k, f in cmds.items():
        if k in argv:
            bad = f()
            print("OK" if not bad else "FAIL: " + "; ".join(bad))
            return 0 if not bad else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
