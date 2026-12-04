"""L9: раздел «Ставка», приложение и раздел «Где лежит и как пересобрать». Все числа — из таблиц и манифеста."""
import json
import re

from l9_format import (ROOT, VHODY_SHA, Otkaz, chisl, data_slovami, fmt, fmt_stavka, gody_perioda, md_table, ochistit,
                       sha256, stavki, stroka)
from l9_glavnoe import rashozhdenie_stavki
from l9_razdely_a import opredeleniya_polnye, sverka_risunka

MANIFEST_L7 = ROOT / "docs/plany/diap/vyhod/l7/manifest.json"


def _kod(t):
    """Имена файлов и полей (со знаком «_») — в обратные кавычки."""
    return re.sub(r"[\w./\-]*_[\w./\-]*\w", lambda m: f"`{m[0]}`", t)


def _istochnik(t):
    m = re.match(r"ряд печати из (.+)$", t)
    return f"ряд печати диссертации, {_kod(m[1])}" if m else _kod(t)


def stavka(dannye):
    """Раздел 9: отрезки ряда ставки, диагностика периода 1, чувствительность периода 2."""
    pech, hv = stavki(dannye)
    a, b = fmt_stavka(hv["stavka_pct_godovyh"]), fmt_stavka(pech["stavka_pct_godovyh"])
    sp = dannye["l6_spravochnye"]
    out = ["## 9. Ставка", "",
           f"{gody_perioda(dannye, 'P1')}: ряд, по которому считалась диссертация (ряд печати).{rashozhdenie_stavki(dannye)} "
           f"Хвост: {a} по датам вступления в силу, с {data_slovami(hv['data_nachala'])} "
           f"({chisl(hv['chislo_dat'], 'торговая дата', 'торговые даты', 'торговых дат')}). Файла ставки владельца пока нет; "
           "как пересчитать с ним — в разделе 11.", ""]
    out += md_table(["С", "По", "Ставка, % годовых", "Торговых дат", "Источник", "Ключевая ставка по датам вступления в силу",
                     "Ряд равен ключевой", "Пометка"],
                    [[data_slovami(r["data_nachala"]), data_slovami(r["data_konca"]), fmt_stavka(r["stavka_pct_godovyh"]),
                      r["chislo_dat"], _istochnik(r["istochnik"]), ochistit(r["klyuchevaya_stavka_po_datam_vstupleniya"]) or "—",
                      r["ryad_raven_klyuchevoj"] or "—", ochistit(r["klyuchevaya_pometka"]) or "—"] for r in dannye["l6_stavka"]])
    out += ["", "### Таблица 8. Период 1: ставка 2025 года по датам вступления вместо ряда печати", ""]
    st = []
    for imya, s, sk in (("S5, равные веса", "S5", "ravnye_vesa_W1_EW"), ("S5, схема печати", "S5", "pechat_W2_InvVol"),
                        ("S6, равные веса (= схема печати)", "S6", "ravnye_vesa_W1_EW")):
        r = stroka(sp, tip="diagnostika_stavka_vstuplenie", period="P1", strategiya=s, skhema=sk)
        st.append([imya, fmt(r["bazovyj_sharpe_stavka"], 3), fmt(r["sharpe_stavka"], 3), fmt(r["delta"], 3, False, True)])
    out += md_table(["Строка", "Шарп при ряде печати", "Шарп при ставке по датам вступления", "Изменение"], st)
    out += ["", f"### Таблица 9. Период 2: ставка последнего дня ряда печати ({b}) вместо ставки хвоста ({a})", ""]
    st = []
    for imya, s, sk in (("S5, равные веса", "S5", "ravnye_vesa_W1_EW"), ("S5, схема печати", "S5", "pechat_W2_InvVol"),
                        ("S6, равные веса (= схема печати)", "S6", "ravnye_vesa_W1_EW")):
        r = stroka(sp, tip="p2_stavka_hvosta_kak_2025", period="P2", strategiya=s, skhema=sk)
        st.append([imya, fmt(r["bazovyj_sharpe_stavka"], 3), fmt(r["sharpe_stavka"], 3), fmt(r["delta"], 3, False, True)])
    out += md_table(["Строка", f"Шарп при ставке хвоста {a}", f"Шарп при {b}", "Изменение"], st)
    return out + ["", "Шарп одного хвоста при обеих ставках — таблица 4б.", ""]


def prilozhenie(dannye):
    """Раздел 10: полная таблица определений и сверка со скриптом рисунка."""
    return ["## 10. Приложение", "", *opredeleniya_polnye(dannye), *sverka_risunka(dannye)]


def minuty_polnogo_progona():
    """Минуты полного прогона L7 — из manifest.json (vremya_vsego_s); нет файла — None."""
    if not MANIFEST_L7.is_file():
        return None
    return round(json.loads(MANIFEST_L7.read_text(encoding="utf-8"))["vremya_vsego_s"] / 60)


def gde_lezhit(papka, konec_p2):
    """Раздел 11: пути, порядок пересборки с нуля, проверка одной командой, SHA-256 входных таблиц."""
    m = minuty_polnogo_progona()
    vremya = f"около {m} минут (два процесса, `manifest.json`: `vremya_vsego_s`)" if m else "время — в `manifest.json`"
    out = ["## 11. Где лежит и как пересобрать", "", "Отчёт: `docs/plany/diap/OTCHET_A.md`. Таблицы: `docs/plany/diap/tables/`. "
           "Исходные входы (SHA-256 файлов позиций, цен, ставки, печати): `docs/plany/diap/tables/l6_vhody.csv`.", "",
           "Порядок с нуля (из корня рабочей копии; L7 раньше L6, потому что L6 читает `vyhod/l7/parametry_A_varianty.csv`):",
           "1. Позиции подхода A (`docs/plany/diap/vyhod/l4/`) и таблицы `tables/l2_*.csv` — готовые, в ветке.",
           f"2. Варианты отбора (L7): полный прогон `python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7` — "
           f"{vremya}; либо готовые позиции из ветки (`vyhod/l7/pozicii_A_varianty.parquet`) и пересчёт таблиц оценки "
           "`... --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta` (секунды).",
           "3. Таблицы подхода A (L6): `python3 scripts/diap/l6_a_tablicy.py`.",
           "4. Этот отчёт: `python3 scripts/diap/l9_otchet.py` (сверка файла с таблицами — с `--check`).",
           "5. Вся цепочка одной командой, ничего не пишет: `python3 scripts/diap/a_proverka.py` — шаги L7, L6, L9 и тесты; "
           "итог `OK` или `НЕ OK`.",
           "Пересчёт с файлом ставки владельца: те же команды шагов 2–3 с ключом `--stavka <файл>` (файл должен покрывать "
           f"весь период с 2022 года и не содержать дат позже {konec_p2}), затем шаг 4.", "",
           "SHA-256 входных таблиц отчёта:", ""]
    for imya in VHODY_SHA:
        f = papka / f"{imya}.csv"
        if not f.is_file():
            raise Otkaz(f"нет входной таблицы {f}")
        try:
            put = f.relative_to(ROOT)
        except ValueError:
            put = f
        out.append(f"- `{put}` — {sha256(f)}")
    return out + [""]
