"""L9: общие помощники тестов отчёта (тестов здесь нет): копия входных таблиц, правка CSV, разбор таблиц Markdown."""
import csv
import shutil
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l9_format as F  # noqa: E402

TABLICY = F.TABL


def kopiya(tmp_path, nazvanie="tables"):
    """Копия всех входных таблиц отчёта (вместе с l6_vhody) в tmp_path/<nazvanie>."""
    d = tmp_path / nazvanie
    d.mkdir()
    for imya in F.VHODY_SHA:
        shutil.copy(TABLICY / f"{imya}.csv", d / f"{imya}.csv")
    return d


def chitat(imya, papka=TABLICY):
    with (Path(papka) / f"{imya}.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pravit(f, izmenit):
    """Перезаписать CSV: izmenit(rows) меняет список словарей на месте."""
    with f.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        pol, rows = rd.fieldnames, list(rd)
    izmenit(rows)
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=pol)
        w.writeheader()
        w.writerows(rows)


def razdel(tekst, nachalo):
    """Строки первой таблицы (без шапки и разделителя) под строкой, начинающейся с `nachalo`; ячейки без пробелов по краям."""
    lines = tekst.splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith(nachalo))
    while not lines[i].startswith("|"):
        i += 1
    out = []
    for s in lines[i + 2:]:
        if not s.startswith("|"):
            break
        out.append([c.strip() for c in s.strip().strip("|").split(" | ")])
    return out


def chislo(s):
    s = s.replace("*", "").replace("%", "").replace("−", "-").replace("+", "").replace(",", ".").strip()
    return Decimal(s)


def kvant(v, nd):
    return Decimal(v).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def jachejka(yach, znach, nd):
    """Ячейка отчёта равна значению таблицы, округлённому один раз до nd знаков."""
    return chislo(yach) == kvant(znach, nd)
