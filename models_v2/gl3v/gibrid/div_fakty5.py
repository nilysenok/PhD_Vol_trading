"""Z42, К22 (части А и Б): сведение пяти проходов фактов о дивидендах и таблица случаев неутверждённых и изменённых рекомендаций (`NEUTV_*.csv`).

Пять проходов — `fakty/div_k16/`, `div_k16_dop/`, `div_k17/`, `div_k18/`, `div_k19/` (пятый — поздний; правила сведения, У-23, У-25, У-26, нечисловой размер — `div_fakty4` без изменений). Ступень `vtoroj` добавляет шестой проход — `fakty/div_k19_dop/`
(каталога нет — `FileNotFoundError` с ясным сообщением; ступень `pervyj` его не касается). Покрытие и сведение — `GATES_Z42.md`, чтения 1, 4.
`NEUTV_*.csv` (столбцы Z39, 17 штук, строка — случай и исход): строка второго прохода с тем же (`ticker`, `rek_publ_data`) заменяет все строки первого целиком; строка с пустым `ishod` и примечанием «не случай…» снимает случай; ключ с несколькими строками
(SBER 2020: перенос и отзыв) — одна рекомендация, берётся строка с самой ранней подтверждённой датой известности исхода (первый подтверждённый исход прекращает рекомендацию), иначе первая. У LKOH время публикации пусто (У-26).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import div_fakty as DF, div_fakty3 as DF3, div_fakty4 as D4

PAPKA5 = DF3.FAKTY / "div_k19"
PAPKA_DOP = DF3.FAKTY / "div_k19_dop"
PAPKI5 = (*D4.PAPKI4, PAPKA5)
STUPENI = ("pervyj", "vtoroj")
KOLONKI_N = ("ticker,rek_publ_data,rek_publ_vremya,rek_dps,rek_reestr,rek_ist1,rek_ist2,rek_podtv,ishod,ishod_publ_data,ishod_publ_vremya,ishod_ist1,ishod_ist2,ishod_podtv,novyj_dps,novyj_reestr,primechanie").split(",")
ISHODY = ("otkloneno", "izmeneno", "otozvano", "pereneseno", "utverzhdeno_inache")
NE_SLUCHAJ = "не случай"
KLYUCH_N = ["ticker", "rek_publ_data"]


def papki(stupen: str) -> tuple:
    """Папки фактов ступени: `pervyj` — пять проходов; `vtoroj` — плюс шестой (`div_k19_dop`); нет каталога — `FileNotFoundError` с сообщением."""
    if stupen == "pervyj":
        return PAPKI5
    if stupen == "vtoroj":
        if not PAPKA_DOP.is_dir():
            raise FileNotFoundError(f"ступень vtoroj: каталога фактов второго прохода нет ({PAPKA_DOP}); запустить после возврата исследователей (лист Z41)")
        return (*PAPKI5, PAPKA_DOP)
    raise ValueError(f"ступень {stupen!r}: допустимы {STUPENI}")


def svesti_fakty(cal, papki_=PAPKI5, u: D4.Utochneniya = D4.VSE) -> pd.DataFrame:
    """Сведённая таблица фактов папок (`div_fakty3.svesti_prohody`: одна строка на событие, группы `rek_*`, `sobr_*` до сопоставления с набором) — те же чтения, что у `div_fakty4.zagruzit4`."""
    Fs = []
    for p in papki_:
        F, _ = D4.chitat4(p, u.nechisl)
        Fs.append(D4.ubrat_vremya_lkoh(F) if u.u26 else F)
    return DF3.svesti_prohody(Fs, cal)[0]


def chitat_neutv(papka) -> pd.DataFrame:
    """Все `NEUTV_*.csv` папки: даты — Timestamp, размеры — float, `*_podtv` — 0/1 (пусто — 0), время LKOH — пусто (У-26); неверные столбцы или `ishod` — `ValueError`; нет файлов — пустая таблица."""
    parts = []
    for f in sorted(Path(papka).glob("NEUTV_*.csv")):
        d = pd.read_csv(f)
        if list(d.columns) != KOLONKI_N:
            raise ValueError(f"{f.name}: столбцы не совпали с Z39")
        bad = set(d["ishod"].dropna()) - set(ISHODY)
        if bad:
            raise ValueError(f"{f.name}: неизвестный ishod {sorted(bad)}")
        parts.append(d.assign(paket=f.stem[len("NEUTV_"):]))
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*KOLONKI_N, "paket"])
    for c in ("rek_publ_data", "rek_reestr", "ishod_publ_data", "novyj_reestr"):
        d[c] = pd.to_datetime(d[c])
    for c in ("rek_dps", "novyj_dps"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    m = (d["ticker"] == D4.TIKER_U26).to_numpy()
    for c in ("rek_publ_vremya", "ishod_publ_vremya"):
        d[c] = pd.Series(np.where(m, np.nan, d[c].astype(object)), index=d.index, dtype=object)
    return d.assign(rek_podtv=d["rek_podtv"].fillna(0).astype(int), ishod_podtv=d["ishod_podtv"].fillna(0).astype(int))


def izvestnost_ishoda(d: pd.DataFrame) -> pd.Series:
    """Дата, с которой исход известен: `izvestno_s(ishod_publ_data, ishod_publ_vremya)` при `ishod_podtv = 1`; иначе NaT (исход не подтверждён)."""
    v = [DF.izvestno_s(a, b) if (p == 1 and pd.notna(a)) else pd.NaT for a, b, p in zip(d["ishod_publ_data"], d["ishod_publ_vremya"], d["ishod_podtv"])]
    return pd.Series(pd.to_datetime(v), index=d.index)


def odin_na_klyuch(d: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на ключ (`ticker`, `rek_publ_data`): самая ранняя подтверждённая дата известности исхода, иначе первая строка; порядок — первое появление ключа."""
    d = d.assign(ishod_izv=izvestnost_ishoda(d))
    rows = []
    for _, g in d.groupby(KLYUCH_N, sort=False, dropna=False):
        podtv = g[g["ishod_izv"].notna()]
        rows.append(podtv.sort_values("ishod_izv", kind="stable").iloc[0] if len(podtv) else g.iloc[0])
    return pd.DataFrame(rows, columns=d.columns).reset_index(drop=True)


def svesti_neutv(papka1=PAPKA5, papka2=None) -> tuple:
    """(таблица случаев, сводка): первый проход, заменённый строками второго прохода (`papka2` — каталог или None). Сводка: число ключей первого прохода, заменено, снято как «не случай», добавлено вторым проходом."""
    a = chitat_neutv(papka1)
    n1 = len(a.drop_duplicates(KLYUCH_N))
    info = dict(kluchej_pervyj=n1, zameneno=0, ne_sluchaj=0, dobavleno=0)
    if papka2 is not None and Path(papka2).is_dir():
        b = chitat_neutv(papka2)
        k1, k2 = set(zip(a["ticker"], a["rek_publ_data"])), set(zip(b["ticker"], b["rek_publ_data"]))
        ne = b["ishod"].isna() & b["primechanie"].fillna("").str.strip().str.lower().str.startswith(NE_SLUCHAJ)
        info |= dict(zameneno=len(k1 & k2), ne_sluchaj=int(b[ne].drop_duplicates(KLYUCH_N).shape[0]), dobavleno=len(k2 - k1))
        a = pd.concat([a[[k not in k2 for k in zip(a["ticker"], a["rek_publ_data"])]], b[~ne]], ignore_index=True)
    return odin_na_klyuch(a), info
