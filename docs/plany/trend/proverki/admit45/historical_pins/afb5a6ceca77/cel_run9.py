"""Т-005, Л30: счёт точек круга 9 — CA, CB, CC (состояние точки кругов 4–8 на рынке с дивидендами: `cel_div`), CD (внутридневные правила: `cel_intra`); веса — доли 1/N (scale = 17/N; без отбора — 1),
показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке семейства, столбцы календарной шкалы `ret_k`, `tpy_k`, `mera_k`, `K_k` (как `--kal`), реестр (только дозапись).
Дивиденды и скорректированный ряд — только внутри рынка `Bundle`: точки кругов 1–8 счёту круга 9 не подвержены (их Bars без полей дивидендов, результаты побайтно прежние)."""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_div as DIV  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_intra as INT  # noqa: E402
import cel_kal as KAL  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402

COLS9 = R6.COLS6 + ["ret_k", "tpy_k", "mera_k", "K_k"]
N_BEFORE = 1050                                   # строки реестра кругов 1–8 (не меняются)
KINDS = {"CA": "dv", "CB": "dvs"}


class Bundle:
    """Рынки круга 9 из одного рынка `mk` (дневные бары из часовых) и свода дивидендов режима: dv (сырые цены + дивиденд), dvs (скорректированный сигнал + дивиденд), exd, runA, runB, cd; кэши состояний —
    отдельно для сырых и скорректированных цен."""

    def __init__(self, mk, mode="razrabotka", svod=None):
        self.mk, self.mode = mk, mode
        self.svod = DIV.read_svod(mode) if svod is None else svod
        self.ev = DIV.events_by_ticker(self.svod, mk.cal["D"])
        mk.ev = self.ev                                                                  # Л61: правило `da` берёт даты объявления из рынка (все рынки пучка — `replace(mk, …)` — их наследуют)
        DIV.check_events(mk, self.ev)                                                  # Л31а: правдоподобие размера дивиденда к цене — при загрузке, явная ошибка
        self._m, self.caches = {}, {"raw": {}, "adj": {}}

    def market(self, kind):
        if kind not in self._m:
            if kind in ("dv", "dvs"):
                self._m[kind] = DIV.with_dividends(self.mk, self.ev, kind == "dvs")
            elif kind in ("exd", "runA", "runB"):
                self._m[kind] = DIV.event_masks(self.market("dvs"), self.ev, kind)
            else:
                self._m[kind] = INT.intraday_market(self.mk)
        return self._m[kind]

    def cache(self, kind):
        return self.caches["raw" if kind in ("dv", "cd") else "adj"]

    def cd_states(self, pt, cache):
        key = ("cd", pt.r9, pt.a, pt.b, pt.cnd, pt.mode)
        if key not in cache:
            cache[key] = INT.states_cd(self.market("cd"), pt)
        return cache[key]


def kind_of(pt):
    return KINDS.get(pt.fam) or pt.r9


def wides9(bundle, pt, gchoice=None, cache=None):
    """Пара Wide (close, next) точки любого круга: круг 9 — здесь (состояние точки src на рынке с дивидендами либо внутридневное состояние); точки кругов 1–8 — `cel_run8.wides8` на рынке без дивидендов."""
    if not isinstance(pt, G9.P9):
        return R8.wides8(bundle.mk, pt, gchoice, cache)
    kind = kind_of(pt)
    if pt.fam != "CD":
        return R8.wides8(bundle.market(kind), G9.all_by_name9()[pt.src], None, bundle.cache(kind))
    mk = bundle.market("cd")
    st = bundle.cd_states(pt, bundle.cache("cd"))
    pos = SEL4.selected4(mk, pt, st)[0] if pt.o("top") else st
    ser = {t: M.bar_series(mk.bars["H1"][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, "H1", ser, "close"), M.to_wide(mk, "H1", ser, "next")
    wc.scale = wn.scale = R2.weight_k(pt.o("top"), pt.wts)
    return wc, wn


def day_share(wc, win=R.WIN["full"]):
    """Доля дней с позицией: среднее по бумагам доли дней бумаги окна, в которые позиция ≠ 0 (справочно, CD)."""
    rows, out = M.rows_of(wc, *win), []
    for j in range(M.NT):
        m = rows & wc.M[:, j]
        if m.any():
            out.append(float((np.abs(wc.P[m, j]) > 0).mean()))
    return float(np.mean(out))


def add_k9(df9):
    """K (по mera) и K_t (по mera_t) и допуск точек круга 9: соседи — по решётке семейства (все соседи — точки круга 9); без соседей K = мера точки."""
    out = df9.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = dict(zip(df9["name"], df9[key]))
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G9.neighbours_names(n)])) for n in df9["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def add_kal9(df9, df_prev):
    """Столбцы ret_k, tpy_k, mera_k, K_k новых строк — по тем же формулам, что `--kal` (`cel_kal.kal_values`), от значений, какими они лягут в файл (10 значащих цифр)."""
    back = pd.read_csv(io.StringIO(df9[R6.COLS6].to_csv(index=False, float_format="%.10g")), float_precision="round_trip", keep_default_na=False, na_values=R.NA_TOKENS)     # Л48: «NA» — семейство круга 19
    allr = pd.concat([df_prev[R6.COLS6], back], ignore_index=True)
    vals = KAL.kal_values(allr, KAL.dev_factor())
    out = back.copy()
    for c, v in vals.items():
        out[c] = out["name"].map(v)
    return out[COLS9]


def run_krug9(bundle, kr, df_prev, log=print):
    """104 точки круга 9 на разработке: (таблица в порядке номеров со столбцами календарной шкалы, {имя: доля дней с позицией}); номера — после последней строки реестра."""
    rows, shares, t0, n0, cache = [], {}, time.time(), len(df_prev), {}
    pts = G9.krug9()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides9(bundle, pt, None, cache)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 9, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        shares[pt.name] = day_share(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return add_kal9(add_k9(pd.DataFrame(rows))[R6.COLS6], df_prev), shares


def append_reestr9(df9, path=R.REESTR):
    """Дозапись круга 9 в конец файла (строки 1–1050 не читаются и не переписываются); повтор имени и номера не подряд — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num", "dd_port", "wr_t", "ret_k"])
    dup = set(old["name"]) & set(df9["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df9["num"]) != list(range(len(old) + 1, len(old) + len(df9) + 1)):
        raise SystemExit("реестр: номера круга 9 должны идти подряд после последней строки")
    if not path.read_bytes().endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df9[COLS9].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split9(df):
    """(круги 1–8, круг 9)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 8], df[k == 9]
