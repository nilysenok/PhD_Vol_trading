"""Т-008, Л39: чистые функции для CEL_ITOG3.md — экспозиция по годам (определение показателя «экспозиция» карточки: `cel_kal.stats_kal`, по сессиям периода), «тот же вариант на разработке»
(строка реестра точки + сохранённый ряд разработки `cel/<имя>/daily.parquet`) и DSR при разбросе Шарпов по РАЗНЫМ точкам. Бары, индекс, дивиденды не читаются; ворота не открываются."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

DEV_YEARS = [(str(y), f"{y}-01-01", f"{y}-12-31") for y in range(2015, 2022)]
DEV_WIN = (D.EVAL_START, D.LAST["razrabotka"])
SHOW = ("sharpe", "ret_k", "expo", "tpy_k", "dd", "wr_t")


def expo_by_period(w, periods):
    """Экспозиция по периодам (%, как показатель карточки — среднее по бумагам доли дней в позиции, по сессиям ТОЛЬКО этого периода): список в порядке `periods` (name, from, to); нет данных — None.
    Периоды короче 100 сессий (январь–февраль 2026) — бумаги с любым числом дней, годы — бумаги с ≥ 30 днями (как `cel_kal.strat_values`)."""
    out = []
    for _, a, b in periods:
        rows = M.rows_of(w, a, b)
        st = K.stats_kal(w, rows, None, 30 if int(rows.sum()) >= 100 else 1)
        out.append(None if st is None else st["expo"])
    return out


def find_point(reestr, name):
    """(строка реестра или None, имя, пометка): нет строки у двойника `+exd` — строка его точки `+dv` с пометкой; иначе None."""
    names = reestr["name"].tolist()
    if name in names:
        return reestr.iloc[names.index(name)], name, ""
    if name.endswith("+exd") and name[:-4] + "+dv" in names:
        alt = name[:-4] + "+dv"
        return reestr.iloc[names.index(alt)], alt, "двойник: взята строка точки +dv"
    return None, name, ""


def row_values(r, strat):
    """Шесть показателей, отставания (карточка; доходность — `ret_k`) и мера из строки реестра точки; мера — `mera_k` строки."""
    v = {k: float(r[k]) for k in SHOW}
    lg = M.lags(strat, {"sharpe": v["sharpe"], "ret": v["ret_k"], "dd": v["dd"], "wr": v["wr_t"]})
    return {**v, "lag_sharpe": lg["sharpe"], "lag_ret_k": lg["ret"], "lag_dd": lg["dd"], "lag_wr_t": lg["wr"], "mera_k": float(r["mera_k"])}


def dev_point(reestr, name, strat, kr, root=None):
    """Разработка одной точки (kr — ряд ставки РАЗРАБОТКИ `cel_dannye.read_rate("razrabotka")`, не ряд диссертации: тот начинается в 2022): {name, note, vals (None — строки реестра нет), years (None — ряды не сохранены), expo}; ряды читаются из `cel/<имя>/daily.parquet`, баров нет."""
    r, nm, note = find_point(reestr, name)
    out = {"name": nm, "note": note, "vals": None, "years": None, "expo": None}
    if r is None:
        return out
    out["vals"] = row_values(r, strat)
    path = Path(R.CEL if root is None else root) / nm / "daily.parquet"
    if path.exists():
        wc, wn = R.load_series(path)
        first = wc.dates[0].astype("datetime64[ns]")
        if kr.index[0] > first or kr.index[-1] < wc.dates[-1].astype("datetime64[ns]"):
            raise ValueError(f"ряд ставки не покрывает окно разработки {first} … (иначе Шарп молча станет 0)")
        out["years"] = L.period_rows(wc, wn, kr, periods=DEV_YEARS, win=DEV_WIN)
        out["expo"] = expo_by_period(wc, DEV_YEARS)
    return out


def dev_pair(reestr, row, kr, root=None):
    """{S3: dev_point, S4: dev_point, mera_pair, planka} — мера пары = наибольшая из двух мер (`mera_k`), планка — прежняя `cel_metr.planka` по Шарпам разработки."""
    d = {s: dev_point(reestr, row[s.lower()], s, kr, root) for s in K.STRATS}
    if any(d[s]["vals"] is None for s in K.STRATS):
        return {**d, "mera_pair": None, "planka": None}
    v3, v4 = d["S3"]["vals"], d["S4"]["vals"]
    mp = max(v3["mera_k"], v4["mera_k"])
    return {**d, "mera_pair": mp, "planka": M.planka(mp, v3["sharpe"], v4["sharpe"])}


def ratio(gate, dev):
    """Отношение «ворота / разработка»; нет значения или разработка ≤ 0 — None."""
    if gate is None or dev is None or gate != gate or dev != dev or dev <= 1e-12:
        return None
    return gate / dev


def distinct_trials(rows, s):
    """Шарпы проб стратегии `s` по РАЗНЫМ точкам (повторы одной точки — закреплённая S3 — считаются один раз); порядок — по первому открытию."""
    seen = {}
    for r in rows:
        seen.setdefault(r[s.lower()], float(r[f"{s}_sharpe"]))
    return list(seen.values())


def dsr_distinct(num, rows, loader, kr, attempts):
    """DSR пары по обеим стратегиям при дисперсии Шарпов проб по разным точкам: N = открытия и N = попытки + открытия (как `cel_svodk.dsr_best`, меняется только набор проб)."""
    row = next(r for r in rows if int(r["num"]) == num)
    saved, out = loader(row), []
    for s in K.STRATS:
        wc = saved[s][0]
        ps = L.port_series(wc, M.rows_of(wc, *L.WIN), kr)
        trials = distinct_trials(rows, s)
        for n in (len(rows), attempts + len(rows)):
            try:
                out.append((s, n, L.dsr(ps, trials, n_trials=n)))
            except ValueError:
                out.append((s, n, None))
    return out


if __name__ == "__main__":
    assert ratio(0.8, 1.6) == 0.5 and ratio(1, 0) is None and ratio(None, 1) is None and ratio(1, float("nan")) is None
    assert distinct_trials([{"s3": "a", "S3_sharpe": "1"}, {"s3": "a", "S3_sharpe": "1"}, {"s3": "b", "S3_sharpe": "2"}], "S3") == [1.0, 2.0]
    print("OK")
