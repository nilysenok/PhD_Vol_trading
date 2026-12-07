"""Ц1: данные этапа «Ц» — константы, ворота, чтение баров с фильтром по дате до загрузки, IMOEX, ставка, сборка `rynok`, кэш, `sha_koda`.

Контракт: `docs/plany/diap/C_KONTRAKT.md` (2.1, 2.4 стыки 1–6, 6). Режим `razrabotka` читает бары с датой ≤ 30.12.2021; период проверки
читается только внутри `vorota()` (по строке замка, записанной до чтения); даты после 03.02.2026 не читаются никогда.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_urovni as U  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GRANICA_RAZRABOTKI = pd.Timestamp("2021-12-30")
KONEC = pd.Timestamp("2026-02-03")
N_BUMAG = 17
BUMAGI = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
PREZHNIE_POPYTKI = {"S5": 62, "S6": 74}
OKNA = {"R": (pd.Timestamp("2015-01-01"), pd.Timestamp("2021-12-31")), "R1": (pd.Timestamp("2015-01-01"), pd.Timestamp("2018-12-31")),
        "R2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")), "V": (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-02-03")),
        "V25": (pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")), "V26": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-03"))}
CHAS_OT, CHAS_DO = 10, 18  # «день»: бары с часом начала 10…18 включительно (аукцион 09:50, утро и вечер отбрасываются)
OHLCV = ["open", "high", "low", "close", "volume"]
BAZA = ["ticker", "vremya"] + OHLCV
REZHIMY, TF = ("razrabotka", "proverka"), ("H1", "M10")
STAVKA_CSV_S = pd.Timestamp("2017-12-18")  # с этой даты — основной ряд `stavka_klyuchevaya.csv`, раньше — `key_rate_cbr.parquet`
KONEC_MSP = pd.Timestamp("2025-12-30")  # ряд диссертации (rf_daily печати) — до этой даты, дальше основной
F_ZAMOK = ROOT / "docs/plany/diap/cel/vorota_zamok.csv"
F_VOROTA = ROOT / "docs/plany/diap/cel/vorota.csv"
F_PERESCH = ROOT / "docs/plany/diap/cel/peresch.csv"  # результаты пересчёта открытого варианта (просмотр): замок `<хэш>@<sha8>` закрыт строкой отсюда
F_USTOJ = ROOT / "docs/plany/diap/cel/ustoj_prosmotry.csv"  # результаты соседей (`--ustoj`): строка с тем же хэшем закрывает замок соседа
PUTI ={"H1": ROOT / "moex_volatility/results/final/strategies/data/ohlcv_hourly_full.parquet",
        "M10": ROOT / "moex_discovery/data/final_v6/candles_10m/stocks",
        "imoex": ROOT / "moex_discovery/data/final_v6/candles_10m/external/IMOEX.parquet",
        "stavka": ROOT / "docs/plany/diap/stavka_klyuchevaya.csv",
        "dividendy": ROOT / "docs/plany/diap/dividendy_kontr.csv",
        "stavka_cbr": ROOT / "moex_discovery/data/external/macro/raw/key_rate_cbr.parquet",
        "msp": ROOT / "moex_volatility/results/final/strategies/msp/msp_positions.parquet",
        "kesh": ROOT / "docs/plany/diap/vyhod/c/kesh"}
# файлы счёта: обязательные 13 (`c.py` и `c_*.py` листов Ц1–Ц3); любой другой `c_*.py` рядом тоже входит в `sha_koda`
FAJLY_SCHETA = ["c", "c_dannye", "c_dvizhok", "c_ispolnenie", "c_otbor", "c_otchet", "c_pokazateli", "c_progon", "c_reestr", "c_signaly",
                "c_urovni", "c_variant", "c_vorota"]
_SOST = {"vorota": []}  # записи открытых ворот: {strategiya, hash, zamok}; чтение проверки сверяет их со строкой замка в файле


class Otkaz(ValueError):
    """Вход не принят: дата позже границы, ставка не покрывает период, файла нет."""


class OtkazVorot(PermissionError):
    """Ворота периода проверки закрыты: нет строки замка, результат уже записан или вызов вне `vorota()`."""


def _est_stroka(put, strategiya, hash_):
    """Есть ли в csv `put` строка с этими `strategiya` и `hash` (файла нет — нет)."""
    p = Path(put)
    if not p.exists():
        return False
    with open(p, encoding="utf-8", newline="") as f:
        return any(r.get("strategiya") == strategiya and r.get("hash") == hash_ for r in csv.DictReader(f))


def _rezultat_v_nastoyashchih(strategiya, hash_):
    """Записан ли результат пары в НАСТОЯЩИХ `vorota.csv`, `ustoj_prosmotry.csv` или `peresch.csv` проекта (Ц7а, К1: подмена пути результата не
    в счёт; `peresch.csv` — замок пересчёта-просмотра `<хэш>@<sha8>`, ДОП3 раздел 7)."""
    return any(_est_stroka(f, strategiya, hash_) for f in (F_VOROTA, F_USTOJ, F_PERESCH))


@contextlib.contextmanager
def vorota(strategiya, hash_, put_zamka=None, put_vorot=None):
    """Ворота периода проверки (стык 1): внутри `with` разрешён `zagruzit("proverka")`. Строка замка (strategiya, hash_) обязана быть
    в `vorota_zamok.csv` (её пишет Ц3 до чтения данных); результат этой пары в `vorota.csv` — повторное открытие, отказ. Пути по умолчанию —
    настоящие `F_ZAMOK`, `F_VOROTA`. При НАСТОЯЩЕМ замке результат ищется ещё и в настоящих `vorota.csv`, `ustoj_prosmotry.csv`:
    подмена `put_vorot` при настоящем замке уже открытую пару не открывает (К1, путь 6); свой замок следа в проекте не оставляет."""
    put_zamka, put_vorot = F_ZAMOK if put_zamka is None else put_zamka, F_VOROTA if put_vorot is None else put_vorot
    if not _est_stroka(put_zamka, strategiya, hash_):
        raise OtkazVorot("ворота: нет строки замка для (%s, %s) — сначала замок, потом данные" % (strategiya, hash_))
    if _est_stroka(put_vorot, strategiya, hash_) or (_tot_zhe_fajl(put_zamka, F_ZAMOK) and _rezultat_v_nastoyashchih(strategiya, hash_)):
        raise OtkazVorot("ворота: (%s, %s) уже открывалась, результат записан — повторное открытие отказано" % (strategiya, hash_))
    zapis = {"strategiya": strategiya, "hash": hash_, "zamok": Path(put_zamka), "vorota": Path(put_vorot)}
    _SOST["vorota"].append(zapis)
    try:
        yield
    finally:
        _SOST["vorota"].remove(zapis)


def _tot_zhe_fajl(a, b):
    return Path(a).resolve() == Path(b).resolve()


def _nastoyashchie(puti, klyuchi):
    """Идёт ли чтение хотя бы одного из файлов `klyuchi` по настоящему пути проекта (в `puti` подмены нет)."""
    p = puti or {}
    return any(k not in p or _tot_zhe_fajl(p[k], PUTI[k]) for k in klyuchi)


def _dividendy_pusty(p, tf, puti):
    """Таблица дивидендов пуста только у синтетики тестов: подменены и бары `tf`, и IMOEX, а путь таблицы не задан. Любое чтение настоящего
    файла баров или IMOEX, а также явный путь таблицы — таблица читается (обхода для настоящих данных нет)."""
    return not _nastoyashchie(p, [tf, "imoex"]) and "dividendy" not in (puti or {})


def _vorota_otkryty(nastoyashchie):
    """Есть ли открытые ворота, чья строка замка стоит в файле замка сейчас (запись в памяти не верится: `_SOST` можно подделать).
    Настоящие данные проекта читаются только при замке `F_ZAMOK` — чужой файл замка след в проекте не оставляет."""
    for z in _SOST["vorota"]:
        if not _est_stroka(z["zamok"], z["strategiya"], z["hash"]) or (nastoyashchie and not _tot_zhe_fajl(z["zamok"], F_ZAMOK)):
            continue
        # запись в памяти не разрешает чтение пары, у которой результат уже записан (К1, путь 7): ни в своём, ни в настоящих файлах
        if _est_stroka(z.get("vorota", F_VOROTA), z["strategiya"], z["hash"]) or (
                _tot_zhe_fajl(z["zamok"], F_ZAMOK) and _rezultat_v_nastoyashchih(z["strategiya"], z["hash"])):
            continue
        return True
    raise OtkazVorot("ворота закрыты: нет открытых ворот со строкой замка%s — период проверки читается только внутри vorota()"
                     % (" в настоящем cel/vorota_zamok.csv" if nastoyashchie else ""))


def _granica_chteniya(konec, nastoyashchie):
    """Граница чтения: после 03.02.2026 — `Otkaz` всегда; позже 30.12.2021 — только внутри открытых ворот. Возвращает `konec` (нормализованный)."""
    k = pd.Timestamp(konec).normalize()
    if k > KONEC:
        raise Otkaz("чтение до %s: после 03.02.2026 не читается никогда" % k.date())
    if k > GRANICA_RAZRABOTKI:
        _vorota_otkryty(nastoyashchie)
    return k


def konec_rezhima(rezhim):
    """Последний день режима: 30.12.2021 (`razrabotka`) либо 03.02.2026 (`proverka`)."""
    if rezhim not in REZHIMY:
        raise Otkaz("режим %r не из %s" % (rezhim, REZHIMY))
    return GRANICA_RAZRABOTKI if rezhim == "razrabotka" else KONEC


def _daty(x):
    """Даты таблицы, ряда или индекса: столбец времени/даты у DataFrame (иначе индекс), значения у ряда времени (иначе индекс)."""
    if isinstance(x, pd.DataFrame):
        for c in ("vremya", "datetime", "timestamp", "den", "date"):
            if c in x.columns:
                return pd.DatetimeIndex(x[c])
        return pd.DatetimeIndex(x.index)
    if isinstance(x, pd.Series) and pd.api.types.is_datetime64_any_dtype(x):
        return pd.DatetimeIndex(x)
    return pd.DatetimeIndex(x.index if isinstance(x, pd.Series) else x)


def _proverit(x, konec):
    d = _daty(x)
    if len(d) and d.max().normalize() > min(pd.Timestamp(konec), KONEC):
        raise Otkaz("даты после %s (макс. %s) — вход отказан; после 03.02.2026 не читается никогда"
                    % (min(pd.Timestamp(konec), KONEC).date(), d.max().date()))
    return x


def proverit_daty(tablica_ili_indeks, rezhim):
    """Стык 4: вход без изменений; дата > `konec` режима или > 03.02.2026 — `Otkaz`."""
    return _proverit(tablica_ili_indeks, konec_rezhima(rezhim))


def _proverit_rezhim(rezhim, tf):
    konec_rezhima(rezhim)
    if tf not in TF:
        raise Otkaz("таймфрейм %r не из %s" % (tf, TF))


def _sha_fajla(put):
    h = hashlib.sha256()
    with open(put, "rb") as f:
        for kusok in iter(lambda: f.read(1 << 20), b""):
            h.update(kusok)
    return h.hexdigest()


def sha_koda():
    """Стык 6: sha256 от хэшей файлов счёта по имени: обязательные `FAJLY_SCHETA` (13: `c.py` и `c_*.py` листов Ц1–Ц3) и любой другой
    `c_*.py` рядом; обязательного файла нет — `Otkaz`."""
    papka, chasti = Path(__file__).resolve().parent, []
    for im in FAJLY_SCHETA:
        if not (papka / (im + ".py")).exists():
            raise Otkaz("sha_koda: нет файла счёта %s.py" % im)
    for im in sorted(set(FAJLY_SCHETA) | {f.stem for f in papka.glob("c_*.py")}):
        chasti.append("%s:%s" % (im, _sha_fajla(papka / (im + ".py"))))
    return hashlib.sha256("\n".join(chasti).encode("utf-8")).hexdigest()


def _chasy(x):
    """Оставить бары рабочих дней с часом начала 10…18 (поле `vremya`): суббота и воскресенье отбрасываются (Д-018, п. 6) — тонкая
    сессия выходного дня давала бы уровни понедельника в разы уже обычных."""
    t = x["vremya"].dt
    return x[(t.hour >= CHAS_OT) & (t.hour <= CHAS_DO) & (t.dayofweek < 5)]


def _granica(konec):
    return pd.Timestamp(konec).normalize() + pd.Timedelta(days=1)


def chitat_bary(tf, konec, puti, bumagi):
    """Длинная таблица (ticker, vremya, open…volume) часов 10…18 рабочих дней по `bumagi` с датой ≤ `konec`. Фильтр даты — в чтении
    parquet: строки позже границы в память не попадают. `konec` позже 03.02.2026 — `Otkaz`; позже 30.12.2021 — только внутри ворот."""
    gr = _granica(_granica_chteniya(konec, _nastoyashchie(puti, [tf])))
    if tf == "H1":
        t = pq.read_table(puti["H1"], columns=["ticker", "datetime"] + OHLCV, filters=[("datetime", "<", gr), ("ticker", "in", list(bumagi))])
        x = _chasy(t.to_pandas().rename(columns={"datetime": "vremya"}))
    else:
        chasti = []
        for tk in bumagi:
            f = Path(puti["M10"]) / ("%s.parquet" % tk)
            if not f.exists():
                raise Otkaz("нет файла 10-минутных баров %s" % f)
            y = pq.read_table(f, filters=[("timestamp", "<", gr)]).to_pandas().rename(columns={"timestamp": "vremya"})
            y.insert(0, "ticker", tk)
            chasti.append(_chasy(y[BAZA]))
        x = pd.concat(chasti, ignore_index=True)
    for tk in bumagi:
        if not (x["ticker"] == tk).any():
            raise Otkaz("нет баров бумаги %s до %s" % (tk, pd.Timestamp(konec).date()))
    return x[BAZA]


def chitat_imoex(put, konec):
    """Дневное закрытие IMOEX — закрытие последней свечи рабочего дня с часом начала 10…18; Series по `den`. Строки позже `konec` не
    читаются; `konec` позже 03.02.2026 — `Otkaz`, позже 30.12.2021 — только внутри ворот."""
    gr = _granica(_granica_chteniya(konec, _nastoyashchie({"imoex": put}, ["imoex"])))
    tip = pq.ParquetFile(put).schema_arrow.field("begin").type
    flt = [("begin", "<", gr.strftime("%Y-%m-%d") if pa.types.is_string(tip) else gr)]
    x = pq.read_table(put, columns=["begin", "close"], filters=flt).to_pandas()
    x["vremya"] = pd.to_datetime(x["begin"])
    x = _chasy(x).sort_values("vremya", kind="mergesort")
    s = x.groupby(x["vremya"].dt.normalize())["close"].last().astype("float64")
    s.index.name = "den"
    return s


def _shagi_csv(put, konec):
    """Шаги основного ряда `stavka_klyuchevaya.csv` (доля годовых) по датам вступления; строки позже `konec` отбрасываются при разборе."""
    with open(put, encoding="utf-8", newline="") as f:
        strok = [r for r in f if r.strip() and not r.lstrip().startswith("#")]
    dat, znach = [], []
    for r in csv.DictReader(strok):
        d = pd.Timestamp(r["data_vstupleniya"])
        if d <= konec:
            dat.append(d)
            znach.append(float(r["stavka_pct"]) / 100.0)
    return pd.Series(znach, index=pd.DatetimeIndex(dat), dtype="float64").sort_index()


def _shagi_cbr(put, konec):
    """Шаги дневного ряда `key_rate_cbr.parquet` до 18.12.2017 (дата первого дня нового значения), доля годовых."""
    pred = min(pd.Timestamp(konec), STAVKA_CSV_S - pd.Timedelta(days=1))
    f = pq.read_table(put, columns=["date", "value"], filters=[("date", "<=", pred)]).to_pandas().sort_values("date")
    v = f["value"].astype("float64") / 100.0
    return pd.Series(v.to_numpy(), index=pd.DatetimeIndex(f["date"]))[v.ne(v.shift(1)).to_numpy()]


def _v_kalendar(ryad, nachalo, konec):
    """Ряд значений по датам → каждый календарный день от `nachalo` до `konec`: вперёд тянется, назад не заполняется (нет покрытия — `Otkaz`)."""
    idx = pd.date_range(pd.Timestamp(nachalo).normalize(), pd.Timestamp(konec).normalize(), freq="D")
    s = ryad.astype("float64").sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s.index <= idx[-1]]
    out = s.reindex(s.index.union(idx)).ffill().reindex(idx)
    if out.isna().any():
        raise Otkaz("ставка: ряд не покрывает день %s (ряд начинается %s) — заполнение назад не делается"
                    % (out.index[out.isna()][0].date(), s.index.min().date() if len(s) else "—"))
    out.name = "stavka"
    return out


def stavka(rezhim, ryad="osnovnoj", puti=None):
    """Стык 5: ключевая ставка, доля годовых, на каждый календарный день до `konec` режима. `osnovnoj` — до 18.12.2017 шаги
    `key_rate_cbr.parquet`, дальше `stavka_klyuchevaya.csv`; `dissertacii` (только `proverka`) — rf_daily·365 из `msp_positions.parquet`
    до 30.12.2025, дальше основной ряд. Шаги позже `konec` режима не читаются."""
    p = dict(PUTI)
    p.update(puti or {})
    konec = konec_rezhima(rezhim)
    if ryad == "dissertacii" and rezhim == "proverka" and _nastoyashchie(p, ["msp"]):
        _vorota_otkryty(True)  # настоящий ряд печати 2022–2025 — только при открытых настоящих воротах
    shagi = pd.concat([_shagi_cbr(p["stavka_cbr"], konec), _shagi_csv(p["stavka"], konec)]).sort_index()
    osn = _v_kalendar(shagi, shagi.index[0], konec)
    if ryad == "osnovnoj":
        return osn
    if ryad != "dissertacii" or rezhim != "proverka":
        raise Otkaz("ряд %r в режиме %r не определён (диссертации — только proverka)" % (ryad, rezhim))
    m = pq.read_table(p["msp"], columns=["date", "rf_daily", "variant"],
                      filters=[("variant", "=", "S5_A_inst"), ("date", "<=", KONEC_MSP)]).to_pandas()
    pech = (m.groupby("date")["rf_daily"].first() * 365.0).sort_index()
    return _v_kalendar(pd.concat([pech, osn[osn.index > pech.index.max()]]), pech.index[0], konec)


def _hashi_vhodov(tf, p, bumagi):
    """sha256 входных файлов: бары (часовой файл либо файлы бумаг), IMOEX, основной ряд ставки, дневной ряд ЦБ."""
    if tf == "H1":
        h = {"H1": _sha_fajla(p["H1"])}
    else:
        h = {"M10_" + tk: _sha_fajla(Path(p["M10"]) / ("%s.parquet" % tk)) for tk in bumagi}
    for k in ("imoex", "stavka", "stavka_cbr"):
        h[k] = _sha_fajla(p[k])
    h["bumagi"] = ",".join(bumagi)
    return h


def _klyuch(hashi, rezhim, tf, konec):
    import c_dividendy as DV
    import c_indeks as IX
    kod = {"c_dannye": _sha_fajla(Path(__file__)), "c_urovni": _sha_fajla(Path(U.__file__)), "c_dividendy": _sha_fajla(Path(DV.__file__)),
           "c_indeks": _sha_fajla(Path(IX.__file__))}
    s = json.dumps({"hashi": hashi, "kod": kod, "rezhim": rezhim, "tf": tf, "konec": str(pd.Timestamp(konec).date())}, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sobrat(rezhim, tf, konec, bary, st, kl):
    """Словарь `rynok` (2.1) из готовых баров по бумагам и ряда ставки."""
    bumagi = sorted(bary)
    setka = pd.DatetimeIndex(np.unique(np.concatenate([bary[t]["vremya"].to_numpy() for t in bumagi])))
    dni = pd.DatetimeIndex(np.unique(np.concatenate([bary[t]["den"].to_numpy() for t in bumagi])))
    return {"v": 2, "rezhim": rezhim, "tf": tf, "konec": pd.Timestamp(konec), "bumagi": bumagi, "bary": bary, "setka": setka, "dni": dni,
            "stavka": st, "klyuch": kl}


def _pustye_dividendy():
    return pd.DataFrame({"ticker": pd.Series([], dtype=str), "last_cum": pd.to_datetime([]), "dps": pd.Series([], dtype="float64")})


def _sha_tablicy(t):
    return hashlib.sha256(pd.util.hash_pandas_object(t, index=False).to_numpy().tobytes()).hexdigest()


def sobrat_rynok(bary, imoex_dni, stavka, tf, rezhim, konec, hashi=None, dividendy=None, indeks=None):
    """Стык 3: `rynok` из длинной таблицы баров (ticker, vremya, open…volume), закрытий IMOEX по дням и ряда ставки. Чистая функция: без
    чтения файлов; `hashi` — хэши входных файлов для ключа (нет — хэш содержимого входов). Дата > `konec` — `Otkaz`.
    `dividendy` — таблица `c_dividendy.zagruzit` (нет — пустая: `div` = 0, `zapret_div` = False); входит в ключ.
    `indeks` — `c_indeks.chitat` (10-минутные закрытия IMOEX): задан — в `bary` последним столбцом `ind_izm`; нет — столбца нет (Ц13б)."""
    import c_dividendy as DV
    import c_indeks as IX
    _proverit_rezhim(rezhim, tf)
    konec = pd.Timestamp(konec).normalize()
    if konec > min(KONEC, konec_rezhima(rezhim)):
        raise Otkaz("konec %s позже границы режима %s (%s)" % (konec.date(), rezhim, min(KONEC, konec_rezhima(rezhim)).date()))
    _proverit(bary, konec)
    _proverit(imoex_dni, konec)
    if indeks is not None:
        _proverit(indeks, konec)
    if rezhim == "proverka":
        _vorota_otkryty(False)  # сборка рынка проверки — только внутри открытых ворот
    b = _chasy(bary[BAZA]).sort_values(["ticker", "vremya"], kind="mergesort").reset_index(drop=True)
    if b.empty or b.duplicated(["ticker", "vremya"]).any():
        raise Otkaz("бары: пусто после фильтра часов 10…18 либо повтор (ticker, vremya)")
    b[OHLCV] = b[OHLCV].astype("float64")
    b["den"] = b["vremya"].dt.normalize()
    setka = pd.DatetimeIndex(np.unique(b["vremya"].to_numpy()))
    dni = pd.DatetimeIndex(np.unique(b["den"].to_numpy()))
    im = imoex_dni.astype("float64").copy()
    im.index = pd.DatetimeIndex(im.index).normalize()
    if dividendy is None:
        dividendy = _pustye_dividendy()
    bary_d = {}
    for tk, x in b.groupby("ticker", sort=True):
        x = x.drop(columns="ticker").reset_index(drop=True)[["vremya", "den"] + OHLCV]
        x["i_setki"] = setka.searchsorted(x["vremya"].to_numpy()).astype("int64")
        x["i_dnya"] = dni.searchsorted(x["den"].to_numpy()).astype("int64")
        f = DV.dobavit_stolbcy(pd.concat([x, U.urovni_bumagi(x, im)], axis=1), dividendy[dividendy["ticker"] == tk])
        if indeks is not None:
            f["ind_izm"] = IX.stolbec(f["vremya"], f["den"], indeks, im)
        bary_d[tk] = f
    if hashi is None:
        hashi = {"bary": hashlib.sha256(pd.util.hash_pandas_object(b, index=False).to_numpy().tobytes()).hexdigest(),
                 "imoex": hashlib.sha256(pd.util.hash_pandas_object(im).to_numpy().tobytes()).hexdigest(),
                 "stavka": hashlib.sha256(pd.util.hash_pandas_object(stavka).to_numpy().tobytes()).hexdigest()}
        if indeks is not None:
            hashi["indeks"] = hashlib.sha256(pd.util.hash_pandas_object(indeks).to_numpy().tobytes()).hexdigest()
    hashi = dict(hashi)
    if "dividendy" not in hashi:
        hashi["dividendy"] = _sha_tablicy(dividendy)
    return _sobrat(rezhim, tf, konec, bary_d, _v_kalendar(stavka, dni[0], konec), _klyuch(hashi, rezhim, tf, konec))


def _v_kesh(papka, r):
    """Кэш: parquet на бумагу, ряд ставки; `meta.json` пишется последним — без него кэш не читается. Файл пишется во временное имя
    процесса и подменяется целиком (два процесса одной загрузки друг другу не мешают)."""
    papka.mkdir(parents=True, exist_ok=True)

    def zapis(df, imya):
        vrem = papka / ("%s.tmp%d" % (imya, os.getpid()))
        df.to_parquet(vrem)
        os.replace(vrem, papka / imya)

    for tk, x in r["bary"].items():
        zapis(x, "%s.parquet" % tk)
    zapis(r["stavka"].to_frame("stavka"), "stavka.parquet")
    meta = {"v": 2, "rezhim": r["rezhim"], "tf": r["tf"], "konec": str(r["konec"].date()), "bumagi": r["bumagi"], "klyuch": r["klyuch"]}
    vrem = papka / ("meta.json.tmp%d" % os.getpid())
    vrem.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    os.replace(vrem, papka / "meta.json")


def _iz_kesha(papka, kl):
    """`rynok` из кэша либо None (нет мета-файла или ключ другой — промах)."""
    mp = papka / "meta.json"
    if not mp.exists():
        return None
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta.get("v") != 2 or meta.get("klyuch") != kl:
        return None
    bary = {tk: pd.read_parquet(papka / ("%s.parquet" % tk)) for tk in meta["bumagi"]}
    st = pd.read_parquet(papka / "stavka.parquet")["stavka"]
    return _sobrat(meta["rezhim"], meta["tf"], pd.Timestamp(meta["konec"]), bary, st, kl)


def zagruzit(rezhim="razrabotka", tf="H1", kesh=True, puti=None, bumagi=None):
    """Стык 2: `rynok` с настоящих файлов. `proverka` — только внутри `vorota()` (иначе `OtkazVorot`), без кэша. Чтение — с фильтром даты
    до загрузки строк. `puti` — подмена путей (тесты); `bumagi` — подмена списка бумаг (тесты; по умолчанию 17)."""
    _proverit_rezhim(rezhim, tf)
    p = dict(PUTI)
    p.update(puti or {})
    if rezhim == "proverka":  # до любого чтения файлов, в том числе их хэшей
        _vorota_otkryty(_nastoyashchie(p, [tf, "imoex"]))
    konec, bumagi = konec_rezhima(rezhim), sorted(bumagi) if bumagi else list(BUMAGI)
    hashi = _hashi_vhodov(tf, p, bumagi)
    pusto = _dividendy_pusty(p, tf, puti)
    hashi["dividendy"] = _sha_tablicy(_pustye_dividendy()) if pusto else _sha_fajla(p["dividendy"])  # на настоящих данных — всегда файл
    kl = _klyuch(hashi, rezhim, tf, konec)
    papka = Path(p["kesh"]) / ("rynok_%s_%s" % (tf, kl[:16]))
    kesh = bool(kesh) and rezhim == "razrabotka"  # кэш в режиме проверки не пишется и не читается
    if kesh:
        r = _iz_kesha(papka, kl)
        if r is not None:
            return r
    import c_dividendy as DV
    import c_indeks as IX
    st = stavka(rezhim, "osnovnoj", puti=p)
    dv = None if pusto else DV.zagruzit(konec, p["dividendy"], sha=p.get("dividendy_sha"))
    r = sobrat_rynok(chitat_bary(tf, konec, p, bumagi), chitat_imoex(p["imoex"], konec), st, tf, rezhim, konec, hashi=hashi, dividendy=dv,
                     indeks=IX.chitat(p["imoex"], konec))
    if kesh:
        _v_kesh(papka, r)
    return r
