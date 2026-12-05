"""M5: помощники тестов сборщика отчёта по честному варианту (тестов здесь нет): маленькие синтетические таблицы во временной папке."""
import csv
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import m_otchet_chtenie as C  # noqa: E402

CELI = {"S5": ["1.0", "2.0", "1.0", "1.0", "-2.0", "50.0"], "S6": ["2.0", "4.0", "3.0", "2.0", "-5.0", "60.0"]}
ZHURNAL = """# Журнал
## Д-008 · 04.12.2026 — блок
### Правило меры — записано до счёта (04.12.2026 21:59)
1. Период оценки — тест.
8. Лучший вариант круга — с наименьшей мерой среди честных.

Толкования (класс B):
- не входит в цитату

## Д-010 · 05.12.2026 — итог
- Уточнения правила меры (класс B):
  1. Вариант без входа — пустой.
  2. Улучшение — снижение не меньше чем на 0,01.
- следующая строка не цитируется

## Д-011 · 05.12.2026 — итог круга 2
- Своя ошибка не цитируется.
- Толкования (класс B):
  1. Последний бар периода — цена первого бара следующего года.
  2. Порог голосования не меняется.
  4. Других схем весов не ввожу.
- Вопрос аналитика не цитируется.
"""
ZAGOLOVOK = (["krug", "nomer", "strategiya", "gruppa", "otlichie", "hash", "chestnyj"] + C.POKAZ
             + ["otkl_" + p for p in C.POKAZ] + ["mera_strategii", "sharpe_vyshe_nulya", "bumag_bez_pozicij", "vhodov_vsego",
                                                   "uluchshil_bazu"])


def zapisat(f, zagolovok, rows):
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=zagolovok, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def chitat(f):
    with Path(f).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def stroka(krug, nomer, s, znach, vhodov=10, gruppa="группа", otlichie="отличие", chestnyj="да", **dop):
    """Строка таблицы вариантов; отклонения и мера считаются по целям CELI (так же, как в движке)."""
    r = {"krug": krug, "nomer": nomer, "strategiya": s, "gruppa": gruppa, "otlichie": otlichie, "hash": f"h{krug}{nomer}{s}",
         "chestnyj": chestnyj, "vhodov_vsego": vhodov, "bumag_bez_pozicij": 0, "uluchshil_bazu": "нет"}
    otkl = []
    for p, z, c in zip(C.POKAZ, znach, CELI[s]):
        r[p] = str(z)
        o = abs(Decimal(str(z)) - Decimal(c)) / abs(Decimal(c))
        r["otkl_" + p] = format(o.quantize(Decimal("0.000001")), "f")
        otkl.append(o)
    r["mera_strategii"] = format(max(otkl).quantize(Decimal("0.000001")), "f")
    r["sharpe_vyshe_nulya"] = "да" if Decimal(str(znach[0])) > 0 else "нет"
    r.update(dop)
    return r


def zapisat_celi(diap):
    rows = [{"strategiya": s, "pokazatel": p, "znachenie": z} for s in C.STRATEGII for p, z in zip(C.POKAZ, CELI[s])]
    zapisat(Path(diap) / "celi_chestnyj.csv", ["strategiya", "pokazatel", "znachenie"], rows)


REESTR_ZAG = (["data_vremya", "hash", "opisanie", "mera", "planka", "chestnyj", "krug", "strategiya"]
              + [f"{s}_{p}" for s in C.STRATEGII for p in C.POKAZ])


def perezapisat_reestr(diap, mera0="1.5", nechestnyh=0):
    """Реестр из таблиц вариантов каталога: строка круга 0 (честная, мера mera0, показатели 9 — ни с чем не совпадают),
    `nechestnyh` нечестных строк круга 0 и по строке на каждую строку таблиц `m_krug<N>_varianty.csv` (хэш, мера и показатели
    своей стратегии — из таблицы, как в настоящем реестре)."""
    def ryad(**kw):
        return {"data_vremya": "2026-12-05 10:00:00", "opisanie": "{}", "planka": "нет", **kw}

    devyat = {f"{s}_{p}": "9.0" for s in C.STRATEGII for p in C.POKAZ}
    rows = [ryad(hash="e1", mera=mera0, chestnyj="да", krug="0", strategiya="", **devyat)]
    rows += [ryad(hash=f"n{i}", mera="2.0", chestnyj="нет", krug="0", strategiya="", **{k: str(i + 20) for k in devyat})
             for i in range(nechestnyh)]
    for f in sorted((Path(diap) / "tables").glob("m_krug*_varianty.csv")):
        for r in chitat(f):
            rows.append(ryad(hash=r["hash"], mera=r["mera_strategii"], chestnyj=r["chestnyj"], krug=r["krug"],
                             strategiya=r["strategiya"], **{f"{r['strategiya']}_{p}": r[p] for p in C.POKAZ}))
    zapisat(Path(diap) / "reestr_popytok.csv", REESTR_ZAG, rows)


def zapisat_krug(diap, krug, rows, shapka, reestr=True):
    """Таблица вариантов круга и (по умолчанию) реестр, пересобранный из всех таблиц каталога."""
    zapisat(Path(diap) / "tables" / f"m_krug{krug}_varianty.csv", shapka, rows)
    if reestr:
        perezapisat_reestr(diap)


def postroit(tmp_path, krug1=None, krug2=None, mera0="1.5", reestr=True, zhurnal=True, nechestnyh=0):
    """Минимальный каталог `diap`: цели, круг 1 (и круг 2), реестр, журнал. По умолчанию в круге 1 по три варианта на стратегию:
    № 1 база, № 2 лучше базы, № 3 пустой (входов 0, все показатели 0)."""
    diap = Path(tmp_path) / "diap"
    diap.mkdir(parents=True)
    zapisat_celi(diap)
    if krug1 is None:
        krug1 = []
        for s, (baza, luch) in {"S5": ([-0.3, -0.2, 0.5, 0.5, -3.0, 36.0], [0.2, 0.9, 0.9, 0.6, -2.5, 40.0]),
                                "S6": ([-0.8, -0.8, 1.7, 1.3, -7.5, 46.0], [-0.1, -0.1, 0.8, 0.4, -2.5, 31.0])}.items():
            krug1 += [stroka(1, 1, s, baza, vhodov=40, gruppa="база", otlichie="—"),
                      stroka(1, 2, s, luch, vhodov=41),
                      stroka(1, 3, s, [0, 0, 0, 0, 0, 0], vhodov=0)]
    zapisat(diap / "tables" / "m_krug1_varianty.csv", ZAGOLOVOK + ["pustoj"], krug1)
    if krug2 is not None:
        zapisat(diap / "tables" / "m_krug2_varianty.csv", ZAGOLOVOK + ["pustoj", "sharpe_ew_2018_2021", "vhodov_vsego_2018_2021"], krug2)
    if reestr:
        perezapisat_reestr(diap, mera0, nechestnyh)
    if zhurnal:
        (diap / "ZHURNAL.md").write_text(ZHURNAL, encoding="utf-8")
    return diap


RAZVEDKA_ZAG = ["krug", "strategiya", "fakt", "sposobov_prosmotreno", "razlichnyh", "luchshij_sharp", "mediana_maksimuma_pri_nule", "p",
                "porog_ekspozicii_pct", "luchshij_sharp_pri_ekspozicii", "chislo_a", "chislo_b", "istochnik", "istochnik_fajl",
                "istochnik_stroka_tekst"]


def zapisat_razvedku(diap, rows, fajl="krugi/ist.md", tekst=""):
    """`razvedka_do_testa.csv` с источником: файл `fajl` (в каталоге diap) с текстом `tekst`; у каждой строки — фрагмент (`frag`) из него.
    rows — словари со столбцами таблицы и ключом `frag` (дословный фрагмент `tekst`)."""
    f = Path(diap) / fajl
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(tekst, encoding="utf-8")
    zapisat(Path(diap) / "razvedka_do_testa.csv", RAZVEDKA_ZAG,
            [{"istochnik": "ист", "istochnik_fajl": fajl, "istochnik_stroka_tekst": r["frag"], **{k: v for k, v in r.items() if k != "frag"}}
             for r in rows])


def razdel(tekst, nomer):
    """Текст раздела «## <nomer>. …» до следующего «## »."""
    nach = tekst.index(f"\n## {nomer}. ") + 1
    kon = tekst.find("\n## ", nach + 1)
    return tekst[nach:kon if kon >= 0 else len(tekst)]
