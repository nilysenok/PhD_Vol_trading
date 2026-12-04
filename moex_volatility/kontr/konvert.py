"""Конвертер рядов новых моделей (формат `date, ticker, rv, f[, tp]`) в файл прогнозов команды пересчёта.

f — дневная дисперсия (прогноз RV); σ = √f. Для гибрида, у которого вместо f записан ln f (`lnf`), σ = exp(lnf / 2).
Три ряда — горизонты h1, h5, h22. Выравнивание дат как в исходном файле: строка с датой d — прогноз, известный
на закрытии d, поэтому `date` переносится без сдвига; `tp` (дата цели), если есть, используется только для
проверки (цель позже даты строки). Строки с датой >= 2026-03-02 отбрасываются сразу после чтения.

python3 -m moex_volatility.kontr.konvert --h1 ряд_h1 --h5 ряд_h5 --h22 ряд_h22 --out файл.parquet [--stolbec lnf]

Результат затем проверяет и считает `pereschet`. Для выхода нужен новый путь (существующий файл не перезаписывается).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye, prognozy

GORIZONTY = ["h1", "h5", "h22"]
OTNOSHENIE_F_RV = (0.2, 5.0)    # медиана f / медиана rv: защита от σ или дисперсии не той шкалы на входе


class KonvertOtkaz(Exception):
    """Ряд не принят: сообщение называет причину."""


def v_sigma(f):
    return np.sqrt(f)


def v_sigma_iz_lnf(lnf):
    return np.exp(np.asarray(lnf, dtype=float) / 2.0)


def _prochitat(src):
    if isinstance(src, pd.DataFrame):
        return src.copy()
    p = Path(src)
    if not p.is_file():
        raise KonvertOtkaz(f"нет файла ряда: {p}")
    return pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_parquet(p)


def prinyat_ryad(src, h, stolbec="f"):
    """Один ряд → (кадр date, ticker, sigma_h), сведения. Проверки: колонки, граница дат, дубли, f > 0, шкала."""
    df = _prochitat(src)
    nuzhno = ["date", "ticker", stolbec]
    if any(c not in df.columns for c in nuzhno):
        raise KonvertOtkaz(f"{h}: нет колонок {[c for c in nuzhno if c not in df.columns]}")
    df["date"] = pd.to_datetime(df["date"])
    n0 = len(df)
    df = dannye.obrezat_granitsu(df)
    if df.empty:
        raise KonvertOtkaz(f"{h}: после обрезки по границе дат строк нет")
    if df.duplicated(["date", "ticker"]).any():
        raise KonvertOtkaz(f"{h}: дубли (date, ticker): {int(df.duplicated(['date', 'ticker']).sum())}")
    if "tp" in df.columns and (pd.to_datetime(df["tp"]) <= df["date"]).any():
        raise KonvertOtkaz(f"{h}: дата цели tp не позже date — выравнивание перевёрнуто")
    x = df[stolbec].to_numpy(dtype=float)
    if np.isinf(x).any():
        raise KonvertOtkaz(f"{h}: {stolbec} содержит бесконечные значения")
    if stolbec == "f" and (x[~np.isnan(x)] <= 0).any():
        raise KonvertOtkaz(f"{h}: f <= 0 (нужна дисперсия > 0)")
    sigma = v_sigma(x) if stolbec == "f" else v_sigma_iz_lnf(x)
    med = float(np.nanmedian(sigma))
    if not (prognozy.MASHTAB[0] <= med <= prognozy.MASHTAB[1]):
        raise KonvertOtkaz(f"{h}: медиана σ = {med:.6g} вне {prognozy.MASHTAB} — вход не дневная дисперсия")
    if "rv" in df.columns and stolbec == "f":
        o = float(np.nanmedian(x) / np.nanmedian(df["rv"].to_numpy(dtype=float)))
        if not (OTNOSHENIE_F_RV[0] <= o <= OTNOSHENIE_F_RV[1]):
            raise KonvertOtkaz(f"{h}: медиана f / медиана rv = {o:.4g} вне {OTNOSHENIE_F_RV} — шкала f не как у rv")
    out = pd.DataFrame({"date": df["date"].values, "ticker": df["ticker"].values, f"sigma_{h}": sigma})
    return out, {"strok_v_fajle": n0, "strok_otbrosheno_po_granice_dat": n0 - len(df), "nan": int(np.isnan(sigma).sum()),
                 "mediana_sigma": med}


def sobrat(ryady, stolbec="f"):
    """ryady: {"h1": src, "h5": src, "h22": src} → (таблица прогнозов, сведения)."""
    if sorted(ryady) != sorted(GORIZONTY):
        raise KonvertOtkaz(f"нужны три ряда {GORIZONTY}, дано {sorted(ryady)}")
    chasti, sved = [], {}
    for h in GORIZONTY:
        d, sved[h] = prinyat_ryad(ryady[h], h, stolbec)
        chasti.append(d.set_index(["date", "ticker"]))
    res = pd.concat(chasti, axis=1, join="outer").sort_index().reset_index()
    return res[prognozy.KOLONKI].sort_values(["ticker", "date"]).reset_index(drop=True), sved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for h in GORIZONTY:
        ap.add_argument(f"--{h}", required=True, help=f"ряд горизонта {h}: date, ticker, f (или lnf)[, rv, tp]")
    ap.add_argument("--out", required=True, help="новый файл .parquet (существующий не перезаписывается)")
    ap.add_argument("--stolbec", choices=["f", "lnf"], default="f")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"ОТКАЗ: {out} уже есть — не перезаписываю")
        return 2
    try:
        tab, sved = sobrat({h: getattr(a, h) for h in GORIZONTY}, a.stolbec)
    except KonvertOtkaz as e:
        print(f"ОТКАЗ: {e}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(out, index=False)
    sved["fajl"] = {"sha256": prognozy.sha256(out), "strok": len(tab), "stolbec": a.stolbec}
    out.with_suffix(".konvert.json").write_text(json.dumps(sved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"записано {len(tab)} строк: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
