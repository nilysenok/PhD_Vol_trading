#!/usr/bin/env python3
"""Загрузка и сборка внешних рядов листа В15-VNESH (лист issledovatel, 05.12.2026).

Только даты <= 2025-12-31: отсечение до записи на диск; строки 2026 года не сохраняются.
Только бесплатные источники без ключа и регистрации; в запросах нет личных данных, User-Agent общий.

Режимы (запуск из корня копии):
  python3 docs/plany/lgbm/vneshnie/zagruzka.py merge     # собрать csv из страниц, уже лежащих в raw_iss/ и *.xml/*.html
  python3 docs/plany/lgbm/vneshnie/zagruzka.py download  # заново скачать всё из сети и затем собрать
  python3 docs/plany/lgbm/vneshnie/zagruzka.py sha       # только пересчитать sha256 и вывести сводку

Вывод: по каждому csv — sha256, число строк, первая и последняя дата; тот же текст пишется в
data/regen/gl3v_lgbm/vneshnie/SHA256SUMS.txt.

ВАЖНО: ISS Мосбиржи (iss.moex.com) из среды агента по https не открывается (ошибка цепочки сертификатов,
проверка сертификата не отключалась); страницы получены по http (без шифрования). Целостность — только
сверкой значений со вторым источником (см. ISTOCHNIKI_2026-12-05.md).
"""
import csv
import datetime
import hashlib
import re
import sys
import time
import urllib.request
from pathlib import Path

TILL = "2025-12-31"
OUT = Path("data/regen/gl3v_lgbm/vneshnie")
RAW = OUT / "raw_iss"
UA_GENERIC = "Mozilla/5.0 (research-client)"
UA_FRED = "curl/8.7.1"  # FRED отдаёт таймаут на нестандартный UA

ISS_INDEX = "http://iss.moex.com/iss/history/engines/stock/markets/index/securities/{s}.csv"
ISS_FX = ("http://iss.moex.com/iss/history/engines/currency/markets/selt/boards/CETS/"
          "securities/USD000UTSTOM.csv")
ISS_PARAMS = "?from={frm}&till=" + TILL + "&iss.only=history&iss.meta=off&start={start}"
INDEX_SERIES = {"RVI": "2013-11-01", "RTSVX": "2011-01-01", "IMOEX": "2013-11-01", "RTSI": "2013-11-01"}
INDEX_PAGES = 33  # по 100 строк на страницу; пустая страница — конец ряда
FRED_IDS = ["VIXCLS", "DCOILBRENTEU", "OVXCLS", "VXEEMCLS"]
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}&cosd=2013-11-01&coed=" + TILL
CBR_USD_URL = ("https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=01/01/2014&"
               "date_req2=31/12/2025&VAL_NM_RQ=R01235")
CBR_KEY_URL = ("https://www.cbr.ru/hd_base/KeyRate/?UniDbQuery.Posted=True&"
               "UniDbQuery.From=01.01.2014&UniDbQuery.To=31.12.2025")
CBR_CAL_URL = "https://www.cbr.ru/dkp/cal_mp/"

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LOG = []


def get(url, ua=UA_GENERIC, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    LOG.append((datetime.datetime.now().isoformat(timespec="seconds"), url, len(data)))
    return data


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path, header, rows):
    """rows: уже отсортированные списки; отсечение по TILL — на вызывающем."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def download():
    OUT.mkdir(parents=True, exist_ok=True)
    for s, frm in INDEX_SERIES.items():
        d = RAW / s
        d.mkdir(parents=True, exist_ok=True)
        for k in range(INDEX_PAGES):
            start = k * 100
            raw = get(ISS_INDEX.format(s=s) + ISS_PARAMS.format(frm=frm, start=start))
            (d / f"p{start}.csv").write_bytes(raw)
            time.sleep(0.3)
    d = RAW / "USD000UTSTOM"
    d.mkdir(parents=True, exist_ok=True)
    for k in range(INDEX_PAGES):
        start = k * 100
        raw = get(ISS_FX + ISS_PARAMS.format(frm="2013-11-01", start=start))
        (d / f"p{start}.csv").write_bytes(raw)
        time.sleep(0.3)
    for i in FRED_IDS:
        (OUT / f"fred_{i}_2013-11-01_{TILL}.csv").write_bytes(get(FRED_URL.format(i=i), ua=UA_FRED))
        time.sleep(0.5)
    (OUT / "cbr_usd_xml_dynamic_2014_2025.xml").write_bytes(get(CBR_USD_URL))
    (OUT / "cbr_keyrate_table_2014_2025.html").write_bytes(get(CBR_KEY_URL))
    # календарь не сохраняется на диск: содержит даты 2026-2027; решения извлекаются в памяти
    decisions_from_calendar(get(CBR_CAL_URL).decode("utf-8", "replace"))


def iss_rows(series_dir):
    """Строки истории ISS из страниц p*.csv (cp1251, разделитель ';')."""
    rows = {}
    for p in sorted(series_dir.glob("p*.csv")):
        for line in p.read_bytes().decode("cp1251", "replace").splitlines():
            f = line.split(";")
            if len(f) < 4:
                continue
            rows[line] = f
    return list(rows.values())


def merge_index(s):
    out = []
    for f in iss_rows(RAW / s):
        if len(f) < 10 or not DATE_RE.match(f[2]):
            continue
        if f[2] > TILL:
            continue
        # BOARDID;SECID;TRADEDATE;SHORTNAME;NAME;CLOSE;OPEN;HIGH;LOW;VALUE;...
        out.append([f[2], f[5], f[6], f[7], f[8], f[9], f[16] if len(f) > 16 else ""])
    out = sorted({tuple(r) for r in out})
    write_csv(OUT / f"iss_{s}_history.csv",
              ["tradedate", "close", "open", "high", "low", "value", "tradingsession"], out)


def merge_fx():
    out = []
    for f in iss_rows(RAW / "USD000UTSTOM"):
        # BOARDID;TRADEDATE;SHORTNAME;SECID;OPEN;LOW;HIGH;CLOSE;NUMTRADES;WAPRICE
        if len(f) < 10 or not DATE_RE.match(f[1]) or f[1] > TILL:
            continue
        out.append([f[1], f[4], f[5], f[6], f[7], f[8], f[9]])
    out = sorted({tuple(r) for r in out})
    write_csv(OUT / "iss_USD000UTSTOM_history.csv",
              ["tradedate", "open", "low", "high", "close", "numtrades", "waprice"], out)


def merge_fred(i):
    src = OUT / f"fred_{i}_2013-11-01_{TILL}.csv"
    rows = []
    for r in list(csv.reader(src.read_text(encoding="utf-8").splitlines()))[1:]:
        if len(r) == 2 and DATE_RE.match(r[0]) and r[0] <= TILL and r[1].strip() not in ("", "."):
            rows.append([r[0], r[1].strip()])
    write_csv(OUT / f"fred_{i}.csv", ["date", "value"], sorted(rows))


def merge_cbr_usd():
    txt = (OUT / "cbr_usd_xml_dynamic_2014_2025.xml").read_bytes().decode("cp1251", "replace")
    rows = []
    for d, m, y, nom, val in re.findall(
            r'<Record Date="(\d\d)\.(\d\d)\.(\d{4})"[^>]*><Nominal>(\d+)</Nominal><Value>([\d,]+)</Value>', txt):
        date = f"{y}-{m}-{d}"
        if date <= TILL:
            rows.append([date, f"{float(val.replace(',', '.')) / int(nom):.4f}"])
    write_csv(OUT / "cbr_usd_rub_official.csv", ["date_of_rate", "rub_per_usd"], sorted(rows))


def merge_keyrate():
    txt = (OUT / "cbr_keyrate_table_2014_2025.html").read_text(encoding="utf-8", errors="replace")
    rows = []
    for d, m, y, v in re.findall(r"<td>(\d\d)\.(\d\d)\.(20\d\d)</td>\s*<td>([\d,]+)</td>", txt):
        date = f"{y}-{m}-{d}"
        if date <= TILL:
            rows.append([date, v.replace(",", ".")])
    write_csv(OUT / "cbr_keyrate_daily.csv", ["date", "key_rate_percent"], sorted(rows))


def decisions_from_calendar(html):
    """Даты решений по ключевой ставке 2014-2025 из имён файлов пресс-релизов на странице календаря ЦБ.
    Страница содержит даты 2026-2027: отбираются только имена с годом 2014-2025, остальное не сохраняется."""
    flat = re.sub(r"\s+", " ", html)
    found = {}
    for m in re.finditer(r"file=(\d\d)(\d\d)(20(?:1[4-9]|2[0-5]))_([0-9]*)([A-Za-z]*)", flat, re.I):
        d, mo, y, hhmmss, tag = m.groups()
        if re.search(r"key|dkp|stavka", tag, re.I) or (y == "2014" and d + mo in ("0303", "1403", "2504")):
            found[f"{y}-{mo}-{d}"] = hhmmss[:6]
    rows = [[k, v] for k, v in sorted(found.items())]
    write_csv(OUT / "cbr_keyrate_decision_dates_from_calendar_2014_2025.csv",
              ["decision_date", "press_release_file_time_hhmmss_msk"], rows)
    return rows


def summary():
    lines = []
    for p in sorted(OUT.glob("*.csv")):
        rows = list(csv.reader(p.read_text(encoding="utf-8").splitlines()))[1:]
        dates = [r[0] for r in rows if r and DATE_RE.match(r[0])]
        lines.append(f"{sha256_file(p)}  {p.name}  rows={len(rows)}  first={min(dates) if dates else '-'}"
                     f"  last={max(dates) if dates else '-'}")
    for p in sorted(OUT.glob("*.xml")) + sorted(OUT.glob("*.html")):
        lines.append(f"{sha256_file(p)}  {p.name}  (сырой файл)")
    for p in sorted(RAW.glob("*/p*.csv")):
        lines.append(f"{sha256_file(p)}  {p.relative_to(OUT)}  (страница ISS)")
    text = "\n".join(lines) + "\n"
    (OUT / "SHA256SUMS.txt").write_text(text, encoding="utf-8")
    print(text)
    bad = [ln for ln in lines if re.search(r"last=2026|last=2027", ln)]
    assert not bad, f"найдены даты 2026+: {bad}"


def merge():
    for s in INDEX_SERIES:
        merge_index(s)
    merge_fx()
    for i in FRED_IDS:
        merge_fred(i)
    merge_cbr_usd()
    merge_keyrate()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "merge"
    if mode == "download":
        download()
    if mode in ("download", "merge"):
        merge()
    if LOG:
        write_csv(OUT / "ZAGRUZKA_LOG.csv", ["loaded_at_local", "url", "bytes"], LOG)
    summary()
