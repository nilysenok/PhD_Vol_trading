"""M9b: проверка данных, введённых руками (`razvedka_do_testa.csv`): у каждой строки — файл-источник и дословный фрагмент отчёта
аналитика с числом. Сборщик проверяет, что фрагмент есть в названном файле (пробелы сжимаются) и что каждое число строки встречается
среди чисел фрагментов. Подмена числа (1030 → 2030) — отказ сборки (`Otkaz`, код 2).

Несколько фрагментов одной строки — через « || » (файлы — в том же порядке в `istochnik_fajl`)."""
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from l9_format import Otkaz  # noqa: E402

RAZDELITEL = " || "
CHISLOVYE = ("sposobov_prosmotreno", "razlichnyh", "luchshij_sharp", "mediana_maksimuma_pri_nule", "p", "porog_ekspozicii_pct",
             "luchshij_sharp_pri_ekspozicii", "chislo_a", "chislo_b")
_CHISLO = re.compile(r"-?\d+(?:[.,]\d+)?")


def _sbit(tekst):
    return re.sub(r"\s+", " ", tekst).strip()


def chisla_teksta(tekst):
    """Множество чисел (Decimal) текста: «−0,524» → −0.524; «1 030» → 1030; дробная запятая — точка."""
    t = tekst.replace("−", "-")
    t = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", t)
    res = set()
    for x in _CHISLO.findall(t):
        try:
            res.add(Decimal(x.replace(",", ".")))
        except InvalidOperation:
            continue
    return res


def _znachenie(r, imya):
    s = str(r.get(imya, "")).strip()
    if s == "":
        return None
    try:
        return Decimal(s)
    except InvalidOperation as e:
        raise Otkaz(f"razvedka_do_testa.csv: в столбце «{imya}» не число: {s!r}") from e


def _opisanie(r):
    return f"круг {r.get('krug')}, {r.get('strategiya')}" + (f", факт «{r['fakt']}»" if r.get("fakt") else "")


def proverit_stroku(r, diap):
    """Отказ (Otkaz), если фрагмент не найден в файле-источнике или число строки не встречается среди чисел фрагментов."""
    fajly = [x.strip() for x in r.get("istochnik_fajl", "").split("||") if x.strip()]
    chasti = [_sbit(x) for x in r.get("istochnik_stroka_tekst", "").split("||") if x.strip()]
    gde = _opisanie(r)
    if not fajly or len(fajly) != len(chasti):
        raise Otkaz(f"razvedka_do_testa.csv ({gde}): нужны `istochnik_fajl` и `istochnik_stroka_tekst` с одинаковым числом частей")
    for f, ch in zip(fajly, chasti):
        put = Path(diap) / f
        if not put.is_file():
            raise Otkaz(f"razvedka_do_testa.csv ({gde}): нет файла-источника {put}")
        if ch not in _sbit(put.read_text(encoding="utf-8")):
            raise Otkaz(f"razvedka_do_testa.csv ({gde}): фрагмент {ch[:80]!r} не найден в {f}")
    est = set().union(*(chisla_teksta(x) for x in chasti))
    for imya in CHISLOVYE:
        z = _znachenie(r, imya)
        if z is not None and z not in est:
            raise Otkaz(f"razvedka_do_testa.csv ({gde}): число {imya} = {z} не встречается во фрагменте источника")


def proverit(rows, diap):
    """Проверка всех строк таблицы: у каждой есть источник, число в нём то же."""
    for r in rows:
        proverit_stroku(r, diap)
    return rows
