"""M6a, раздел В: режим validaciya для вариантов 311–321 круга 3 против последнего столбца карточки K3 («Кn: Шарп / экспозиция % /
входов» — числа из образца аналитика на тех же данных 2018–2021). Допуски: Шарп ±0,005, экспозиция ±0,01 п.п., число входов
точно. Расхождение не подгоняется: оно печатается, код возврата 1, запись — первой строкой отчёта.
Запуск: python3 scripts/diap/m_sverka_k3.py [--tabl docs/plany/diap/tables/m_validaciya.csv]"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m_krug as K  # noqa: E402
import m_validaciya as VD  # noqa: E402

KARTOCHKA_MD = K.KARTOCHKI / "K3.md"
DOPUSK_SHARPE, DOPUSK_EKSP = 0.005, 0.01
STROKA = re.compile(r"^\|\s*(3\d\d)\s*\|.*?\|\s*К\d+:\s*([-−]?[\d,.]+)\s*/\s*([\d,.]+)\s*%?\s*/\s*(\d+)\s*\|\s*$")


def chislo(s):
    return float(s.replace(",", ".").replace("−", "-"))


def ozhidaniya(put=KARTOCHKA_MD):
    """{номер варианта: (Шарп, экспозиция %, входов)} по строкам таблицы карточки, где последний столбец — «Кn: a / b % / c»."""
    res = {}
    for stroka in Path(put).read_text(encoding="utf-8").splitlines():
        m = STROKA.match(stroka)
        if m:
            res[int(m.group(1))] = (chislo(m.group(2)), chislo(m.group(3)), int(m.group(4)))
    return res


def sverit(ozh, stroki, krug=3):
    """[(номер, стратегия, ожидаемое, посчитанное, расхождение)] — только расходящиеся; вариант без строки в таблице — расхождение."""
    po_nomeru = {int(r["nomer"]): r for r in stroki if r["krug"] == str(krug)}
    plohie = []
    for n, (sh, ek, vh) in sorted(ozh.items()):
        r = po_nomeru.get(n)
        if r is None:
            plohie.append((n, "", (sh, ek, vh), None, "нет строки в m_validaciya.csv"))
            continue
        fakt = (float(r["sharpe_ew"]), float(r["ekspoziciya_pct"]), int(r["vhodov_vsego"]))
        net = [i for i, ok in enumerate((abs(fakt[0] - sh) <= DOPUSK_SHARPE, abs(fakt[1] - ek) <= DOPUSK_EKSP, fakt[2] == vh)) if not ok]
        if net:
            plohie.append((n, r["strategiya"], (sh, ek, vh), fakt, ", ".join(("Шарп", "экспозиция", "входы")[i] for i in net)))
    return plohie


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tabl", default=str(VD.PUT_TABLICY))
    a = ap.parse_args()
    ozh, stroki = ozhidaniya(), VD.chitat_tablicu(a.tabl)
    plohie = sverit(ozh, stroki)
    print(f"K3: вариантов с образцом {len(ozh)}, расходятся {len(plohie)}")
    for p in plohie:
        print("  РАСХОДИТСЯ:", p)
    raise SystemExit(1 if plohie or not ozh else 0)


if __name__ == "__main__":
    main()
