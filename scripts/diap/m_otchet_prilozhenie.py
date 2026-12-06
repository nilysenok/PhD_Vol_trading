"""M8b: приложение к отчёту владельцу (`OTCHET_CHESTNYJ_prilozhenie.md`): большие таблицы без обрезки и служебные сверки.
П1 правило меры дословно (цитаты журнала); П2 разбор: по бумагам и по годам; П3 таблицы вариантов кругов; П4 лучший и выбранный по
2018–2021 по 17 тикерам с параметрами; П5 полные таблицы устойчивости; П6 входные файлы и хэши.
Хэш журнала — только процитированных разделов: запись в журнал после сборки сверку не ломает."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_itog_znachit as Z  # noqa: E402
import m_otchet_krugi as K  # noqa: E402
import m_otchet_luchshie as L  # noqa: E402
import m_otchet_razbor as R  # noqa: E402
import m_otchet_sovpadenie as SV  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

_VHODY = ["celi_chestnyj.csv", "reestr_popytok.csv", "rychagi_vladelca.csv", "razvedka_do_testa.csv"]


def sha256_teksta(dannye):
    """SHA-256 строки (в UTF-8) или байтов."""
    return hashlib.sha256(dannye.encode("utf-8") if isinstance(dannye, str) else dannye).hexdigest()


def _blok(tekst):
    return [("> " + x) if x.strip() else ">" for x in tekst] + [""]


def _tsitata_pravila(lines):
    i = next((j for j, x in enumerate(lines) if x.startswith("### Правило меры")), None)
    if i is None:
        return None
    res = []
    for x in lines[i + 1:]:
        if x.startswith("Толкования") or x.startswith("## "):
            break
        res.append(x)
    return [lines[i].lstrip("# ")] + [x for x in res if x.strip()]


def _tsitata_punkta(lines, zapis, nachalo):
    """Пункт списка записи журнала `zapis` («Д-010») — строка, начинающаяся с `nachalo`, и её вложенные (с отступом) строки."""
    z = next((j for j, x in enumerate(lines) if x.startswith(f"## {zapis} ")), None)
    if z is None:
        return None
    i = next((j for j in range(z + 1, len(lines)) if lines[j].startswith(nachalo) or lines[j].startswith("## ")), None)
    if i is None or lines[i].startswith("## "):
        return None
    res = [lines[i][2:]]
    for x in lines[i + 1:]:
        if not x.startswith("  "):
            break
        res.append(x.strip())
    return res


def tsitaty(ctx):
    """Процитированные в отчёте места журнала: (правило Д-008, уточнения Д-010, толкования Д-011); нет журнала — None."""
    lines = ctx.zhurnal()
    if lines is None:
        return None
    return (_tsitata_pravila(lines), _tsitata_punkta(lines, "Д-010", "- Уточнения правила меры"),
            _tsitata_punkta(lines, "Д-011", "- Толкования"))


PUNKTY_D012_D015 = [  # (запись, начало пункта, о чём; на что ссылается основной отчёт)
    ("Д-012", "- Дополнение к отчётности", "«по существу»: лучшая мера среди вариантов с экспозицией не меньше половины цели"),
    ("Д-012", "- Счёт остановки", "счёт кругов без улучшения"),
    ("Д-013", "- Свои ошибки", "первая планка «формально» (ошибка 3 — планка держится на одной сделке)"),
    ("Д-013", "- Уточнение (класс B)", "круг может объявлять варианты только для одной стратегии"),
    ("Д-014", "- Толкование (класс B)", "правило карточки K4 для круга 5; соседи № 501 — не попытки"),
    ("Д-014", "- ≡ Шарп S5 при весах", "оговорка к весам, обратным волатильности"),
    ("Д-015", "- ≡ Повторы результата", "повторы результата"),
    ("Д-015", "- ≡ Доля веса года", "доля веса года на бумагах без сделок"),
]


def tsitaty_d012_d015(ctx):
    """[(запись, о чём, строки пункта или None)] — пункты записей Д-012…Д-015, на которые ссылается основной отчёт; нет журнала — None."""
    lines = ctx.zhurnal()
    if lines is None:
        return None
    return [(z, o, _tsitata_punkta(lines, z, n)) for z, n, o in PUNKTY_D012_D015]


def hesh_zhurnala(ctx):
    """Хэш только цитируемого текста журнала (и слов владельца о тексте диссертации, если они есть): нет журнала — None."""
    t = tsitaty(ctx)
    if t is None:
        return None
    chasti = ["\n".join(x) if x else "" for x in t] + [Z.tsitata_resheniya(ctx) or ""]
    chasti += ["\n".join(x) if x else "" for _, _, x in tsitaty_d012_d015(ctx)]
    return sha256_teksta("\n--\n".join(chasti))


def razdel1_pril(ctx):
    """П1. Правило меры и планки — дословно из журнала."""
    t = ["## П1. Правило меры и планки (дословно из журнала, `docs/plany/diap/ZHURNAL.md`)", ""]
    ts = tsitaty(ctx)
    if ts is None:
        return t + [f"Журнала `docs/plany/diap/ZHURNAL.md` нет: {ESHCHE}.", ""]
    a, b, c = ts
    t += ["**Д-008. Правило меры — записано до счёта:**", ""] + (_blok(a) if a else ["Раздел «Правило меры» в журнале не найден.", ""])
    t += ["**Д-010. Уточнения правила (до счёта круга 2):**", ""] + (_blok(b) if b else ["Раздел «Уточнения правила меры» в журнале не найден.", ""])
    t += ["**Д-011. Толкования (до счёта круга 3): последний бар периода, порог голосования ансамбля, веса, второй период и хвост:**", ""]
    t += (_blok(c) if c else ["Раздел «Толкования» записи Д-011 в журнале не найден.", ""])
    t += ["**Д-012…Д-015. Пункты записей, на которые ссылается основной отчёт (дословно; остальное содержание записей — в журнале):**", ""]
    for zapis, o, x in tsitaty_d012_d015(ctx):
        t += [f"*{zapis} — {o}:*", ""] + (_blok(x) if x else [f"Пункт записи {zapis} в журнале не найден.", ""])
    return t


def razdel2_pril(ctx):
    """П2. Разбор провала: по бумагам и по годам; сверка мер в 2.1."""
    t = ["## П2. Разбор: таблицы по бумагам и по годам; сверки", "", "### Сверка меры стратегии в 2.1", ""] + R.sverka_2_1(ctx)
    t += ["### Лучшие параметры года и лучшие на прошлых годах — по бумагам", ""] + R.p4_po_bumagam(ctx)
    t += ["### Число сделок по годам", ""] + R.p5_po_godam(ctx)
    t += ["### Совпадение значений параметров лучшей конфигурации года с лучшей прошлого окна (п. 1.4): сводка и полная таблица", ""]
    return t + SV.tablica_v_prilozhenii(ctx)


def razdel6_pril(ctx):
    """П6. Входные файлы и хэши (SHA-256, 12 знаков); журнал — хэш только цитируемых разделов."""
    t = ["## П6. Входные файлы (SHA-256, первые 12 знаков)", ""]
    fajly = [ctx.diap / x for x in _VHODY] + sorted(ctx.tabl.glob("*.csv"))
    t += [f"- `{f.relative_to(ctx.diap)}` — {sha256_teksta(f.read_bytes())[:12]}" for f in fajly if f.is_file()]
    h = hesh_zhurnala(ctx)
    t += [f"- `ZHURNAL.md` (только цитируемые разделы записей Д-008, Д-010…Д-015) — {h[:12]}" if h else "- `ZHURNAL.md` — нет файла"]
    return t + [""]


def razdel_sosedi(ctx):
    """Подраздел П3: разведка соседей на 2018–2021 (`tables/m_razvedka_sosedi.csv`), не попытки; нет таблицы — «ещё не посчитано»."""
    t = ["### Разведка соседей на 2018–2021 (только 2018–2021, не попытки)", "",
         "Соседи варианта круга 5 (№ 501) и «узкая сетка × куст × только прибыльные на окне»: считаются только на годах до теста "
         "(данные после 2021 года недоступны), в реестр попыток не идут (карточка K5).", ""]
    x = L._tablica_fajla(ctx, "m_razvedka_sosedi.csv")
    return t + (x if x is not None else [f"{ESHCHE}: таблицы `tables/m_razvedka_sosedi.csv` пока нет.", ""])


def prilozhenie(ctx):
    """Текст приложения целиком."""
    t = ["# Приложение к отчёту по честному отбору S5 и S6", "",
         "Большие таблицы без обрезки и служебные сверки. Основной отчёт — `OTCHET_CHESTNYJ.md`; итог на страницу — "
         "`ITOG_CHESTNYJ.md`. Показатели — в процентах, Шарп — безразмерный.", ""]
    t += razdel1_pril(ctx) + razdel2_pril(ctx)
    t += ["## П3. Таблицы вариантов по кругам", ""] + K.razdel4_pril(ctx) + razdel_sosedi(ctx)
    t += ["## П4. По 17 тикерам: лучший по мере и выбранный по 2018–2021, с параметрами", ""] + L.razdel7_pril(ctx) + L.sverka_vybora(ctx)
    t += ["## П5. Устойчивость: полные таблицы без обрезки", ""] + L.razdel9_pril(ctx)
    return t + razdel6_pril(ctx)
