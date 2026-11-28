"""T3, цикл 8: таблицы разбора `ANALIZ.md` (только чтение сохранённых рядов; выбор — по dev, full — «просмотр», толкования (70), (71)).

python3 -W ignore -m models_v2.gl3v.t3c8.analiz --write | --check   (--check ничего не пишет; неизвестный флаг — rc 2)
Таблицы `ANALIZ_*.csv` рядом с `ANALIZ.md`. Окно dev — строки с t⁺ ≤ 31.12.2021 (ключи dev-ряда F3); full — ключи ряда M17.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17_series
from models_v2.gl3v.t3 import core

OUT, DOC = core.OUT, core.ROOT / "docs/otchety/gl3v/T3/C8"
YEARS = tuple(range(2017, 2026))
DEV = tuple(range(2017, 2022))


def _full(key: str, h: int) -> pd.DataFrame:
    s = next(x for x in m17_series.series() if x.key == key)
    return s.load(h)[0][0]


def _rd(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"{name}.parquet")[["date", "ticker", "rv", "f"]]


def stats(fr: pd.DataFrame, years) -> list:
    """По годам: QLIKE, смещение mean ln(RV/F), sd ln(RV/F), гладкость (среднее по бумагам sd шага ln F), вклад в М17 (сумма вкладов = М17)."""
    d = fr[fr["rv"] > 0].copy()
    d["date"], d["year"] = pd.to_datetime(d["date"]), pd.to_datetime(d["date"]).dt.year
    d["q"], d["e"] = evalq.qlike(d["rv"], d["f"]), np.log(d["rv"] / d["f"])
    d = d.sort_values(["ticker", "date"])
    d["dl"] = d.groupby("ticker")["f"].transform(lambda s: np.log(s).diff())
    n_t = d.groupby("ticker")["q"].transform("size")
    d["w"] = d["q"] / n_t / d["ticker"].nunique()
    out = []
    for y in years:
        g = d[d["year"] == y]
        out.append({"year": y, "n": len(g), "qlike": g["q"].mean(), "bias": g["e"].mean(), "sd_e": g["e"].std(),
                    "smooth": g.groupby("ticker")["dl"].std().mean(), "m17_part": g["w"].sum()})
    return out


def _tab(frames: dict, years) -> pd.DataFrame:
    rows = []
    for n, fr in frames.items():
        rows += [{"ряд": n, **r} for r in stats(fr, years)]
    return pd.DataFrame(rows)


def level_ceiling(fr: pd.DataFrame, years) -> pd.DataFrame:
    """Потолок поправки уровня: QLIKE при оптимальном (задним числом) множителе — общем, по году, по бумаге-году. Не прогноз."""
    d = fr[fr["rv"] > 0].copy()
    d["year"], d["r"] = pd.to_datetime(d["date"]).dt.year, d["rv"] / d["f"]
    d = d[d["year"].isin(years)]
    q = lambda r, c: float(np.mean(r / c - np.log(r / c) - 1))  # noqa: E731
    rows = []
    for name, keys in (("без поправки", None), ("общий c", []), ("c по году", ["year"]), ("c по бумаге и году", ["ticker", "year"])):
        if keys is None:
            val = np.mean([q(g["r"], 1.0) for _, g in d.groupby("year")])
        else:
            c = d.groupby(keys)["r"].transform("mean") if keys else d["r"].mean()
            dd = d.assign(c=c)
            val = np.mean([q(g["r"], g["c"]) for _, g in dd.groupby("year")])
        rows.append({"поправка": name, "D1": val})
    return pd.DataFrame(rows)


def _dev_keys(ref: pd.DataFrame, fr: pd.DataFrame) -> pd.DataFrame:
    return ref[["date", "ticker"]].merge(fr[["date", "ticker", "rv", "f"]], on=["date", "ticker"], how="inner")


def seeds_gain(names: list, avg: str, h: int) -> pd.DataFrame:
    """D1 dev по зёрнам и среднего; сдвиг средней по зёрнам: 1 → 3 зёрен и экстраполяция 3 → 10 (дисперсия оценки ∝ 1/k) — диагностика, не результат."""
    L = evalq.align({n: _rd(n) for n in names + [avg]})
    d = evalq.d1(L, names + [avg], years=DEV)
    one = float(np.mean([d[n] for n in names]))
    g13 = 100 * (1 - d[avg] / one)
    return pd.DataFrame([{"h": h, "D1 одно зерно (среднее)": one, "D1 среднее 3 зёрен": float(d[avg]), "выигрыш 1→3, %": g13,
                          "оценка 3→10, %": g13 * (1 / 3 - 1 / 10) / (1 - 1 / 3)}])


def tables() -> dict:
    f3d = _rd("T3c3.F3.h22.s0")
    full = {"печатный lgb_pr (dart)": _full("lgb_pr", 22), "F3 (gbdt, NOES)": _full("T3c3.F3", 22)}
    dev = {"F3 (gbdt, NOES)": f3d, "S0 (dart, воспроизведение печатного)": _rd("T3.S0.h22.s42"),
           "печатный lgb_pr (dart)": _dev_keys(f3d, full["печатный lgb_pr (dart)"])}
    h1d, h1f = _rd("T3c2.F2.h1.s0"), _rd("T3c5.F2f.full.h1.s0")
    q22 = full["F3 (gbdt, NOES)"].assign(p=full["печатный lgb_pr (dart)"].set_index(["date", "ticker"])["f"].reindex(
        pd.MultiIndex.from_frame(full["F3 (gbdt, NOES)"][["date", "ticker"]])).to_numpy())
    q22["q"] = pd.to_datetime(q22["date"]).dt.to_period("Q").astype(str)
    q22 = q22[q22["q"].between("2021Q4", "2022Q4")]
    qrows = [{"квартал": q, "QLIKE печатный": evalq.qlike(g["rv"], g["p"]).mean(), "QLIKE F3": evalq.qlike(g["rv"], g["f"]).mean(),
              "ср. ln(F3/печатный)": float(np.log(g["f"] / g["p"]).mean())} for q, g in q22.groupby("q")]
    return {"ANALIZ_FULL22.csv": _tab(full, YEARS), "ANALIZ_DEV22.csv": _tab(dev, DEV), "ANALIZ_Q2022.csv": pd.DataFrame(qrows),
            "ANALIZ_H1.csv": pd.concat([_tab({"F2 dev (RG4 + K1p)": h1d}, DEV), _tab({"F2f full (RG4 + K1p)": h1f}, YEARS)]),
            "ANALIZ_CEIL22.csv": level_ceiling(f3d, DEV).assign(ряд="F3 dev h22"),
            "ANALIZ_CEIL1.csv": level_ceiling(h1d, DEV).assign(ряд="F2 dev h1"),
            "ANALIZ_SEEDS.csv": pd.concat([seeds_gain([f"T3c3.NOES.h22.s{s}" for s in (42, 43, 44)], "T3c3.F3.h22.s0", 22),
                                           seeds_gain([f"T3c2.RG4.h1.s{s}" for s in (42, 43, 44)], "T3c2.F2.h1.s0", 1)])}


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print(__doc__)
        return 2
    bad = []
    for name, t in tables().items():
        p = DOC / name
        txt = t.to_csv(index=False, float_format="%.6f")
        if a == ["--write"]:
            p.write_text(txt)
        elif not p.exists() or p.read_text() != txt:
            bad.append(name)
    print("записано" if a == ["--write"] else ("РАСХОДИТСЯ: " + ", ".join(bad) if bad else "совпадает с пересборкой"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
