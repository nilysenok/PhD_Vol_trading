"""Данные по таймфреймам (K12): сессии, сборка 1 ч / 4 ч из 10 минут, загрузчик с замком ворот.

Две части данных лежат в разных каталогах: `razrabotka/` (по 30.12.2021) и `vorota/` (по 03.02.2026).
`zagruzit(tf, "vorota")` отдаёт ворота только при токене сценария ворот: токен выдаёт `vydat_token`,
которая сначала дописывает строку в реестр `VOROTA_REESTR.csv`, потом возвращает значение для переменной
окружения `KONTR_VOROTA_TOKEN`. Данные с датой >= 2026-03-02 не читаются нигде.
"""
import csv
import hashlib
import hmac
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import dannye

BUMAGI = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB",
          "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
INDEKS = "IMOEX"
TF = ("10m", "1h", "4h", "1d")
RAZRABOTKA_START = pd.Timestamp("2015-03-27")
RAZRABOTKA_KONEC = pd.Timestamp("2021-12-30")
VOROTA_START = pd.Timestamp("2022-01-03")
VOROTA_KONEC = pd.Timestamp("2026-02-03")
KONEC = {"razrabotka": RAZRABOTKA_KONEC, "vorota": VOROTA_KONEC}
KOLONKI = ["datetime", "open", "high", "low", "close", "volume", "sessiya"]
OHLCV = ["open", "high", "low", "close", "volume"]

KATALOG = dannye.KOREN / "moex_volatility" / "kontr" / "out" / "pravila"
DOC_PRAVILA = dannye.KOREN / "docs" / "plany" / "kontr" / "pravila"
REESTR = DOC_PRAVILA / "VOROTA_REESTR.csv"
REESTR_POLYA = ["variant", "vremya", "sha_koda", "sha_dannyh"]
TOKEN_ENV = "KONTR_VOROTA_TOKEN"
VERDIKT = "ВЕРДИКТ: подтверждено"

# Сессии по времени начала 10-минутного бара (МСК): утро [06:50, 09:50), основная [09:50, 19:00), вечер [19:00, 24:00).
# Бар 09:50 — аукцион открытия основной сессии. Сетка 1 ч / 4 ч — от 10:00; бар 09:50 входит в первый бар с 10:00.
MIN_OSN = 9 * 60 + 50
MIN_VECHER = 19 * 60
MIN_SETKA = 10 * 60
NACHALO_SESSII = {"utro": 6 * 60 + 50, "osnovnaya": MIN_SETKA, "vecher": MIN_VECHER}
SHAG = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}


def sessiya(dt):
    """Сессия по времени начала бара (массив строк)."""
    t = pd.DatetimeIndex(dt)
    m = t.hour * 60 + t.minute
    return np.where(m < MIN_OSN, "utro", np.where(m < MIN_VECHER, "osnovnaya", "vecher"))


def _nachalo_yachejki(g, den, tf):
    """Начало ячейки сетки (1 ч или 4 ч от 10:00 дня `den`) для времени `g` (Series datetime)."""
    shag = SHAG[tf].value
    origin = den + pd.Timedelta(hours=10)
    delta = (g - origin).values.astype("int64")
    k = np.floor_divide(delta, shag)
    return pd.Series(origin.values + (k * shag).astype("timedelta64[ns]"), index=g.index)


def agregirovat(df, tf):
    """10-минутные бары одной бумаги -> бары `tf` (1h, 4h) по фиксированной сетке от 10:00, внутри одной сессии.

    Неполный бар (утро, конец основной сессии, вечер) — отдельный бар. Метка = начало ячейки, но не раньше
    начала сессии (чтобы утренние и вечерние бары не делили метку с основной сессией).
    """
    if tf not in ("10m", "1h", "4h"):
        raise ValueError(f"agregirovat: таймфрейм {tf!r} (день берётся из дневного файла или agregirovat_den)")
    d = df.sort_values("datetime").reset_index(drop=True)
    if tf == "10m":
        d["sessiya"] = sessiya(d["datetime"])
        return d[KOLONKI]
    t = d["datetime"]
    ses = pd.Series(sessiya(t), index=d.index)
    den = t.dt.normalize()
    m = t.dt.hour * 60 + t.dt.minute
    g = t.where(~((ses == "osnovnaya") & (m < MIN_SETKA)), den + pd.Timedelta(hours=10))
    start = _nachalo_yachejki(g, den, tf)
    k = pd.DataFrame({"den": den, "sessiya": ses, "start": start})
    gr = d.groupby([k["den"], k["sessiya"], k["start"]], sort=True)
    out = gr.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                 volume=("volume", "sum")).reset_index()
    nach = out["den"] + pd.to_timedelta(out["sessiya"].map(NACHALO_SESSII), unit="m")
    out["datetime"] = pd.concat([out["start"], nach], axis=1).max(axis=1)
    out = out.sort_values("datetime").reset_index(drop=True)
    return out[KOLONKI]


def den_osnovnoj(df):
    """K17, `den = osnovnaya`: дневные бары из 10-минуток ОСНОВНОЙ сессии (K12, `sessiya == "osnovnaya"`, [09:50, 19:00)).

    open — открытие первого бара основной сессии дня, high/low — по всем её барам, close — закрытие последнего, volume — сумма; метка — полночь даты.
    День без баров основной сессии бара не имеет. Утренние и вечерние 10-минутки в дневной бар не входят. Столбцы — `KOLONKI`, `sessiya = "den"`.
    Одно правило для бумаги и для индекса."""
    d = df.sort_values("datetime")
    ses = d["sessiya"].values if "sessiya" in d.columns else sessiya(d["datetime"])
    d = d[ses == "osnovnaya"]
    g = d.groupby(d["datetime"].dt.normalize())
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum")).rename_axis("datetime").reset_index()
    out["sessiya"] = "den"
    return out[KOLONKI]


# --- замок ворот ---------------------------------------------------------------------------------

def _put(tf, chast, katalog, indeks):
    if tf not in TF:
        raise ValueError(f"таймфрейм {tf!r}: ожидается один из {TF}")
    return Path(katalog or KATALOG) / chast / f"{'indeks' if indeks else 'bars'}_{tf}.parquet"


def hash_fajla(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _token(stroka):
    return hashlib.sha256("|".join(stroka).encode("utf-8")).hexdigest()


def _chitat_reestr(reestr):
    p = Path(reestr)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("variant")]


def _dostup(chast, reestr=None):
    """Часть `vorota` — только с токеном, выданным `vydat_token` и записанным в реестре."""
    if chast == "razrabotka":
        return
    if chast != "vorota":
        raise ValueError(f"часть {chast!r}: ожидается 'razrabotka' или 'vorota'")
    tok = os.environ.get(TOKEN_ENV, "")
    ok = bool(tok) and any(hmac.compare_digest(tok, _token([r[p] for p in REESTR_POLYA]))
                           for r in _chitat_reestr(reestr or REESTR))
    if not ok:
        raise PermissionError("ворота читает только сценарий ворот: нужен токен vydat_token (реестр, карточка, проверка)")


def proverit_granicu(df, chast):
    """max(datetime) не позже границы части (assert после любого чтения)."""
    assert df["datetime"].dt.normalize().max() <= KONEC[chast], f"в части {chast} есть бары после {KONEC[chast].date()}"


def _chitat(path, chast, katalog):
    konec = KONEC[chast] + pd.Timedelta(days=1)
    sums = Path(katalog or KATALOG) / "SHA256SUMS.txt"
    if sums.exists():
        zapis = {ln.split("  ", 1)[1].strip(): ln.split("  ", 1)[0] for ln in sums.read_text().splitlines() if "  " in ln}
        ozhid = zapis.get(f"{chast}/{path.name}")
        if ozhid is not None and ozhid != hash_fajla(path):
            raise RuntimeError(f"хэш {path.name} не совпал с SHA256SUMS.txt")
    df = pd.read_parquet(path, filters=[("datetime", "<", konec.to_pydatetime())])
    proverit_granicu(df, chast)
    assert pq.ParquetFile(path).metadata.num_rows == len(df), f"{path.name}: в файле есть бары после {KONEC[chast].date()}"
    return df


def zagruzit(tf, chast="razrabotka", katalog=None, reestr=None):
    """dict ticker -> DataFrame (datetime, open, high, low, close, volume, sessiya) по 17 бумагам."""
    _dostup(chast, reestr)
    df = _chitat(_put(tf, chast, katalog, False), chast, katalog)
    gr = {t: g.drop(columns="ticker").reset_index(drop=True) for t, g in df.groupby("ticker", sort=False)}
    return {t: gr[t] for t in BUMAGI if t in gr} | {t: g for t, g in gr.items() if t not in BUMAGI}


def zagruzit_indeks(tf, chast="razrabotka", katalog=None, reestr=None):
    """DataFrame индекса МосБиржи (IMOEX) тех же столбцов."""
    _dostup(chast, reestr)
    df = _chitat(_put(tf, chast, katalog, True), chast, katalog)
    return df.drop(columns="ticker").reset_index(drop=True)


IRAO_NACHALO = pd.Timestamp("2015-01-20")      # консолидация акций 100:1 (DANNYE.md, п. 7); цены раньше — без поправки


def bez_irao_do_konsolidacii(bary):
    """K14: {тикер: DataFrame} без баров IRAO раньше 2015-01-20 (цены до консолидации без поправки). Остальные бумаги — те же объекты.

    Единственное место: источник кругов и ворот строится через `krug.istochnik`, который вызывает эту функцию."""
    if "IRAO" not in bary:
        return bary
    d = bary["IRAO"]
    return {**bary, "IRAO": d[d["datetime"] >= IRAO_NACHALO].reset_index(drop=True)}


def sha_koda(katalog=None):
    """Хэш кода правил: имена и содержимое всех *.py каталога pravila (K21: и файлов группировок `gruppy/*.csv` — они задают результат)."""
    h = hashlib.sha256()
    kat = Path(katalog or Path(__file__).parent)
    for p in sorted(kat.glob("*.py")) + sorted((kat / "gruppy").glob("*.csv")):
        h.update(p.relative_to(kat).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def sha_dannyh(katalog=None):
    """Хэш данных ворот: строки `vorota/…` из SHA256SUMS.txt."""
    sums = Path(katalog or KATALOG) / "SHA256SUMS.txt"
    strok = sorted(ln for ln in sums.read_text().splitlines() if "  vorota/" in ln)
    if not strok:
        raise FileNotFoundError(f"в {sums} нет строк vorota/")
    return hashlib.sha256("\n".join(strok).encode("utf-8")).hexdigest()


def _kartochki(doc, variant):
    """Файлы KARTOCHKA_*.md из `git ls-files`, в тексте которых назван вариант."""
    r = subprocess.run(["git", "-C", str(doc), "ls-files", "--", "KARTOCHKA_*.md"], capture_output=True, text=True)
    imena = r.stdout.split() if r.returncode == 0 else []
    pat = re.compile(r"(?<![\w.\-])" + re.escape(variant) + r"(?![\w\-])")
    return [n for n in imena if pat.search((Path(doc) / n).read_text(encoding="utf-8"))]


def _verdikt_podtverzhden(path):
    if not Path(path).exists():
        return False
    return any(ln.strip().strip("*_`. ") == VERDIKT for ln in Path(path).read_text(encoding="utf-8").splitlines())


def vydat_token(variant_id, reestr=None, doc=None, kod=None, dannye_=None, zamok=None):
    """Выдать токен ворот варианту. Строка реестра пишется ДО выдачи; повторная выдача и выдача без карточки
    в git или без `VERIFY_<variant>.md` со строкой «ВЕРДИКТ: подтверждено» — отказ (PermissionError).
    K19: `zamok` — функция без аргументов (сценарий ворот передаёт сверку хэшей кода, данных и карточки с `VERIFY_<id>.md`); вызывается после
    остальных отказов и ДО записи реестра, её отказ (исключение) реестр не меняет."""
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", variant_id or ""):
        raise ValueError(f"имя варианта {variant_id!r}: только буквы, цифры, _ . -")
    reestr = Path(reestr or REESTR)
    doc = Path(doc or DOC_PRAVILA)
    if any(r["variant"] == variant_id for r in _chitat_reestr(reestr)):
        raise PermissionError(f"вариант {variant_id} уже есть в реестре ворот: повторное открытие запрещено")
    if not _kartochki(doc, variant_id):
        raise PermissionError(f"нет KARTOCHKA_*.md с вариантом {variant_id} в git ls-files")
    if not _verdikt_podtverzhden(doc / f"VERIFY_{variant_id}.md"):
        raise PermissionError(f"нет VERIFY_{variant_id}.md со строкой «{VERDIKT}»")
    if zamok is not None:
        zamok()
    stroka = [variant_id, time.strftime("%Y-%m-%dT%H:%M:%S%z"), kod or sha_koda(), dannye_ or sha_dannyh()]
    novyj = not reestr.exists()
    reestr.parent.mkdir(parents=True, exist_ok=True)
    with open(reestr, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if novyj:
            w.writerow(REESTR_POLYA)
        w.writerow(stroka)
        f.flush()
        os.fsync(f.fileno())
    return _token(stroka)
