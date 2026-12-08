"""Z23, К16: Дд — дивидендные столбцы панели на наборе «строгий набор Д8 + два события дополнения» (`div_polnota/DOPOLNENIE.csv`, подтверждены первичным раскрытием).

`python3 -m models_v2.gl3v.gibrid.div_dop` пишет отдельные файлы `data/regen/gl3v_gibrid/div_dop/DIV_DOP_{full,T2019,Y2026}_h{1,5,22}.parquet` (ticker, date, tp, `div_s_{okno,gap_tp,g,g2}`, `novoe` — строка в окне нового события)
и `docs/plany/gibrid/krug_13/DD_CHISLA.csv` («что изменилось в числах»); панели не перезаписываются. `--check` — пересчитывает и сверяет с записанным и с панелями (прежние события до 1e-12; новые флаги гэпа: по одной строке на событие на h1 и h5, на h22 ноль).
Правила не меняются: дата гэпа `t4c5.events.gap_date`, g = ln(1 − ΣDPS/P_d), строгая известность max(`announce_pit`, реестр − 10 дней) ≤ d (`t4k1s.events.with_approval`), столбцы — `rasshir_kalendar.dividendy` (функция панели).
Данные позже 27.02.2026 не читаются; 2026 год — строки до 03.02.2026. Мутации — функции-крючки: `izvestnost` (дата известности).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import events as E0
from models_v2.gl3v.t4k1s import events as K1S

from . import puti, rasshir_kalendar as KL, rasshir_sostoyanie as S

DOP = puti.REPO / "docs/plany/gibrid/div_polnota/DOPOLNENIE.csv"
OUT_D = puti.REPO / "data/regen/gl3v_gibrid/div_dop"
OUT_T = puti.REPO / "docs/plany/gibrid/krug_13"
PANEL = puti.REPO / "data/regen/gl3v_gibrid/panel_r7"
KONEC_2026, GRANICA = pd.Timestamp("2026-02-03"), pd.Timestamp("2026-02-27")
SYRYE = ["ticker", "record_date", "dps", "announce_pit"]
STOLBCY = [f"div_s_{c}" for c in KL.STOLBCY_DIV]
TOL, GOR = 1e-12, (1, 5, 22)
NOVYE_GAP = {"IRAO": pd.Timestamp("2018-05-31"), "OGKB": pd.Timestamp("2018-07-09")}


def dopolnenie(path=DOP) -> pd.DataFrame:
    """Два события файла дополнения: ticker, record_date, dps, announce_pit (дата рекомендации или собрания, как в файле)."""
    d = pd.read_csv(path, parse_dates=["record_date", "announce_pit"]).rename(columns={"dps_rub": "dps"})
    return d[SYRYE].reset_index(drop=True)


def syrye(dop: bool = True, strogie: pd.DataFrame | None = None, dop_ev: pd.DataFrame | None = None) -> pd.DataFrame:
    """События набора с исходной датой `announce_pit` свода: строгий набор Д8 (`t4k1.events.load(strict=True)`) и, если `dop`, два события дополнения. Дубль (бумага, реестр) — ошибка."""
    s = E0.load(True)[SYRYE] if strogie is None else strogie[SYRYE]
    if not dop:
        return s.reset_index(drop=True)
    d = dopolnenie() if dop_ev is None else dop_ev[SYRYE]
    if set(zip(d["ticker"], d["record_date"])) & set(zip(s["ticker"], s["record_date"])):
        raise ValueError("событие дополнения уже есть в строгом наборе")
    return pd.concat([s, d], ignore_index=True)


def izvestnost(raw: pd.DataFrame) -> pd.DataFrame:
    """Строгая известность слоя Дд: `announce_pit` = max(рекомендация, реестр − 10 дней) (мутация (а) — исходная дата без утверждения)."""
    return K1S.with_approval(raw)


def s_gap(raw: pd.DataFrame, cal) -> pd.DataFrame:
    """События слоя с датой гэпа (`t4c5.events.with_gap`, календарь — сессии истории); реестр вне календаря — события нет."""
    return EV.with_gap(izvestnost(raw), cal)


def kolonki(p: pd.DataFrame, ev: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """`div_s_{okno,gap_tp,g,g2}` по строкам `p` (ticker, date, tp) — функция панели `rasshir_kalendar.dividendy`."""
    return KL.dividendy(p[["ticker", "date", "tp"]], ev, close).add_prefix("div_s_")


def zamenit(df: pd.DataFrame, raw: pd.DataFrame, cal, close: pd.DataFrame) -> pd.DataFrame:
    """Копия ленты `df` со столбцами `div_s_gap_tp`, `div_s_g2` (их читает цепочка) по набору `raw`; остальное без изменений."""
    k = kolonki(df, s_gap(raw, cal), close)
    return df.assign(div_s_gap_tp=k["div_s_gap_tp"].to_numpy(), div_s_g2=k["div_s_g2"].to_numpy())


def kontekst(dop: bool = True) -> dict:
    """Набор, календарь сессий и закрытия: raw (события), cal (np.datetime64), close (ticker, date, close). События позже 27.02.2026 в набор не входят."""
    hist = S.istoriya()
    raw = syrye(dop)
    raw = raw[(raw["announce_pit"] <= GRANICA) & (raw["record_date"] <= GRANICA)].reset_index(drop=True)
    return dict(raw=raw, cal=np.sort(hist["date"].unique()), close=hist[["ticker", "date", "close"]])


def maska_novyh(p: pd.DataFrame, ev_novye: pd.DataFrame) -> np.ndarray:
    """Строки в окне нового события (известность ≤ d < гэп ≤ tp) — независимо от `dividendy` (цикл по событиям)."""
    tk, d, tp = p["ticker"].to_numpy(), p["date"].to_numpy("datetime64[ns]"), p["tp"].to_numpy("datetime64[ns]")
    m = np.zeros(len(p), bool)
    for e in ev_novye.itertuples():
        m |= (tk == e.ticker) & (d >= np.datetime64(e.announce_pit)) & (d < np.datetime64(e.gap)) & (tp >= np.datetime64(e.gap))
    return m


def panel(per: str, h: int) -> pd.DataFrame:
    """Ключи и столбцы `div_s_*` панели R7 (Y2026 — только d ≤ 03.02.2026)."""
    fl = [("date", "<=", KONEC_2026)] if per == "Y2026" else None
    return pd.read_parquet(PANEL / f"PANEL_R7_{per}_h{h}.parquet", columns=["ticker", "date", "tp", *STOLBCY], filters=fl)


def posle(p: pd.DataFrame, ktx: dict) -> pd.DataFrame:
    """Строки `p` с новыми столбцами и признаком `novoe`."""
    ev, novye = s_gap(ktx["raw"], ktx["cal"]), s_gap(dopolnenie(), ktx["cal"])
    return pd.concat([p[["ticker", "date", "tp"]], kolonki(p, ev, ktx["close"])], axis=1).assign(novoe=maska_novyh(p, novye).astype(int))


def sravnit(staroe: pd.DataFrame, novoe: pd.DataFrame) -> dict:
    """Что изменилось: строк с отличием (по любому из четырёх столбцов), макс. отличие вне окон новых событий, новые строки флага гэпа по бумагам, сумма g² новых строк гэпа."""
    a, b = staroe[STOLBCY].to_numpy(float), novoe[STOLBCY].to_numpy(float)
    razn = ~np.isclose(a, b, rtol=0, atol=TOL, equal_nan=True).all(axis=1)
    vne = novoe["novoe"].to_numpy() == 0
    nov = (novoe["div_s_gap_tp"].to_numpy() == 1) & (staroe["div_s_gap_tp"].to_numpy() == 0)
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(np.nan_to_num(a) - np.nan_to_num(b)))
    return dict(n_strok=len(novoe), n_izmenilos=int(razn.sum()), n_v_okne_novyh=int((~vne).sum()), n_izmenilos_vne_okon=int((razn & vne).sum()), max_otlichie_vne_okon=float(d[vne].max()) if vne.any() else 0.0,
                novye_gap_IRAO=int((nov & (novoe["ticker"] == "IRAO")).sum()), novye_gap_OGKB=int((nov & (novoe["ticker"] == "OGKB")).sum()),
                novye_gap_drugie=int((nov & ~novoe["ticker"].isin(["IRAO", "OGKB"])).sum()), summa_g2_novyh_gap=float(novoe.loc[nov, "div_s_g2"].sum()))


def schitat(ktx: dict) -> tuple:
    """Файлы (имя → таблица) и строки сводки «что изменилось в числах» по трём периодам и горизонтам."""
    files, rows = {}, []
    for per in ("full", "T2019", "Y2026"):
        for h in GOR:
            p = panel(per, h)
            n = posle(p, ktx)
            files[f"DIV_DOP_{per}_h{h}"] = n
            rows.append(dict(period=per, h=h, **sravnit(p, n)))
    return files, pd.DataFrame(rows)


def proverit(ch: pd.DataFrame) -> list:
    """Нарушения: изменения вне окон новых событий; новых флагов гэпа не по одному на событие на h1 и h5 (full, T2019) и не ноль на h22 и в Y2026."""
    bad = []
    for r in ch.itertuples():
        if r.n_izmenilos_vne_okon or r.max_otlichie_vne_okon > TOL:
            bad.append(f"{r.period} h{r.h}: изменения вне окон новых событий ({r.n_izmenilos_vne_okon}, {r.max_otlichie_vne_okon:.1e})")
        ozhid = 1 if (r.period != "Y2026" and r.h in (1, 5)) else 0
        if (r.novye_gap_IRAO, r.novye_gap_OGKB) != (ozhid, ozhid) or r.novye_gap_drugie:
            bad.append(f"{r.period} h{r.h}: новых флагов гэпа IRAO {r.novye_gap_IRAO}, OGKB {r.novye_gap_OGKB}, прочих {r.novye_gap_drugie}; ожидалось {ozhid}")
    return bad


def main(argv: list) -> int:
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    files, ch = schitat(kontekst())
    bad, ok = proverit(ch), True
    OUT_D.mkdir(parents=True, exist_ok=True)
    OUT_T.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        f = OUT_D / f"{k}.parquet"
        if check:
            ok &= f.exists() and v.equals(pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    if check:
        ok &= (OUT_T / "DD_CHISLA.csv").exists() and bool(np.allclose(ch.drop(columns="period").to_numpy(float), pd.read_csv(OUT_T / "DD_CHISLA.csv").drop(columns="period").to_numpy(float), rtol=1e-12, atol=1e-12))
    else:
        ch.to_csv(OUT_T / "DD_CHISLA.csv", index=False)
    print(ch.to_string(index=False))
    print("нарушения:", bad or "нет")
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok and not bad else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok and not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
