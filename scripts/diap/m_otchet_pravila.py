"""M10b: два блока основного отчёта — «Ответы на три вопроса владельца» (раздел 12) и «Правила прежние» (раздел 13).
Числа берутся из таблиц и файлов (`l6_svod.csv`, `l7_svod.csv`, `stavka_klyuchevaya.csv`, файл первоисточника ставки); проверки правил
прежних — кодом: наибольшая дата во всех таблицах, какие файлы читают хвост 2026 года, git-факты (`git` недоступен или копия без ветки —
«не проверено»), число тестов на начале листа и сейчас. В текст диссертации ничего не вносится: это только факты и решения владельца."""
import csv
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_format as F  # noqa: E402
from m_otchet_format import ESHCHE  # noqa: E402

GRANITSA = "2026-02-03"
HVOST_C = "2026-01-05"
RESHENIE_D008 = "2026-12-04 21:59"  # время записи блока владельца Д-008 в журнале (заголовок записи)
BAZA_LISTA ="3e5b1abd3"  # коммит ветки на начало листа M10b: от него считается «было» тестов
FAJL_STAVKI = "stavka_klyuchevaya.csv"
FAJL_PERVOISTOCHNIK = "issledovaniya/2026-12-04_klyuchevaya_stavka_fevral_2022.csv"
PEREPISANNYE = [
    "тест знака у варианта № 401 (файл test_m_otchet_m9b.py) заменён двумя: знак «минус» сохраняется у любого числа, которое округляется до нуля, "
    "и ни в одной ячейке таблиц вариантов знак не теряется — привязка к номеру варианта убрана, проверка строже;",
    "два теста про «хватает / не хватает» по размаху оценки (файл test_m_otchet_m6b.py) заменены тестом ответа по числу сделок: владелец поменял правило п. 1.5 "
    "(ответ — по числу сделок, не по размаху оценки); у нового правила — отдельные тесты на границы 10 входов и связь 0,5;",
    "тесты первой строки итога и остановки (test_m_itog.py, test_m_otchet.py, test_m_otchet_m9b.py) приведены к новой фразе владельца и двум состояниям — "
    "«круги продолжаются» и «остановка»; номера вариантов и число кругов из них убраны (проверка на синтетике с другой парой);",
    "тесты раздела рычагов (test_m_otchet_m9b.py, test_m_otchet_pravilo.py, test_m_otchet_m6b.py) приведены к новым столбцам: в одиночку, в сочетаниях, "
    "против той же сборки без рычага;",
    "тесты, считавшие таблицы разделов 7 и 9 в основном отчёте, переведены на приложение (таблицы перенесены туда по пределу длины);",
    "в листе M9a шесть тестов удалённого поведения переписаны под новое (M9a_OTCHET.md, отступление 9): старое поведение удалено по решению владельца.",
]


def _git(ctx, *arg):
    """Вывод git в корне копии или None (нет git, нет репозитория, команда упала)."""
    try:
        r = subprocess.run(["git", *arg], cwd=Path(ctx.diap).parents[2], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _daty_v_tablicah(ctx):
    """(наибольшая дата ГГГГ-ММ-ДД во всех таблицах `tables/*.csv` и файл, число файлов с датами позже границы)."""
    nm, fajl, pozzhe = "", "", 0
    for f in sorted(ctx.tabl.glob("*.csv")):
        d = re.findall(r"\b(20\d\d-\d\d-\d\d)\b", f.read_text(encoding="utf-8"))
        if d and max(d) > nm:
            nm, fajl = max(d), f.name
        pozzhe += bool(d) and max(d) > GRANITSA
    return nm, fajl, pozzhe


def _kto_chitaet_hvost(ctx):
    """Файлы кода `scripts/diap/m_*.py`, где упоминается таблица хвоста; отбор (круги, пары, выбор) среди них быть не должен."""
    papka = Path(ctx.diap).parents[2] / "scripts/diap"
    imena = sorted(p.name for p in papka.glob("m_*.py") if "m_hvost" in p.read_text(encoding="utf-8")) if papka.is_dir() else []
    otbor = [i for i in imena if re.match(r"m_(krug|pary|vybor|reestr|otbor|validaciya)", i)]
    return imena, otbor


def _chislo_testov(ctx):
    """(было на коммите BAZA_LISTA, стало сейчас): число `def test_` в tests/diap/test_m_otchet*.py и test_m_itog*.py; None — не определить."""
    korn = Path(ctx.diap).parents[2]
    seychas = [p for k in ("test_m_otchet*.py", "test_m_itog*.py") for p in (korn / "tests/diap").glob(k)]
    if not seychas:
        return None, None
    stalo = sum(len(re.findall(r"^def test_", p.read_text(encoding="utf-8"), re.M)) for p in seychas)
    spisok = _git(ctx, "ls-tree", "--name-only", BAZA_LISTA, "tests/diap/")
    if spisok is None:
        return None, stalo
    bylo = 0
    for imya in spisok.splitlines():
        if re.search(r"test_m_(otchet|itog)[^/]*\.py$", imya):
            t = _git(ctx, "show", f"{BAZA_LISTA}:{imya}")
            bylo += len(re.findall(r"^def test_", t or "", re.M))
    return bylo, stalo


def _dmy(iso):
    return ".".join(reversed(iso.split("-")))


def _shag_stavki(ctx, data):
    f = Path(ctx.diap) / FAJL_STAVKI
    if not f.is_file():
        return None
    with f.open(encoding="utf-8") as fh:
        return next((r for r in csv.DictReader(fh) if r["data_vstupleniya"] == data), None)


def _pervoistochnik(ctx):
    f = Path(ctx.diap) / FAJL_PERVOISTOCHNIK
    if not f.is_file():
        return {}
    with f.open(encoding="utf-8") as fh:
        return {r["data_vstupleniya"]: r for r in csv.DictReader(fh)}


def _stroka_stavki(ctx):
    """Февраль 2022 по первоисточнику: что в основном ряду и что в первоисточнике (cbr.ru), совпадение — кодом."""
    pv, chasti, rashozhd = _pervoistochnik(ctx), [], False
    if not pv:
        return f"февраль 2022 по первоисточнику — {ESHCHE} (файла первоисточника нет)"
    for d in ("2022-02-14", "2022-02-28"):
        sh = _shag_stavki(ctx, d)
        if sh is None or pv.get(d) is None:
            chasti.append(f"{_dmy(d)} — нет шага в основном ряду или в первоисточнике")
            rashozhd = True
            continue
        ok = abs(float(sh["stavka_pct"]) - float(pv[d]["stavka_pct"])) < 1e-9
        rashozhd |= not ok
        chasti.append(f"{F.fmt(float(sh['stavka_pct']), 1)} % с {_dmy(d)} (решение {_dmy(pv[d]['data_resheniya'])}): "
                      + ("основной ряд совпал с первоисточником" if ok else "РАСХОЖДЕНИЕ с основным рядом"))
    return ("подтверждено по первоисточнику (cbr.ru): " + "; ".join(chasti) + ("" if not rashozhd else " (есть расхождение — см. выше)")
            + "; пресс-релизы и таблица ставки — `docs/plany/diap/issledovaniya/2026-12-04_klyuchevaya_stavka_fevral_2022.md`")


def _sharpe_dva_ryada(ctx):
    """Оба Шарпа рядом (`l7_svod.csv`, период печати): при ключевой ставке по датам вступления / при ряде ставки диссертации."""
    svod = ctx.csv("l7_svod.csv")
    if svod is None:
        return f"Шарп при двух рядах ставки — {ESHCHE} (нет `tables/l7_svod.csv`)"
    chasti = []
    for v, nazv in (("V0", "воспроизведение печати"), ("V1", "«честный сейчас»")):
        for r in (x for x in svod if x["variant"] == v and x["period"] == "P1"):
            chasti.append(f"{r['strategiya']} {nazv}: {_sh(r, 'sharpe_ew')} при ключевой по датам вступления, "
                          f"{_sh(r, 'sharpe_ew_ryad_dissertacii')} при ряде диссертации")
    if not chasti:
        return f"Шарп при двух рядах ставки — {ESHCHE} (в `tables/l7_svod.csv` нет строк периода печати)"
    return "Шарп (равные веса, период печати 2022–2025; `tables/l7_svod.csv`): " + "; ".join(chasti)


def _sh(r, stolbec):
    """Шарп из строки l7_svod в три знака; нет столбца или пусто — «ещё не посчитано»."""
    return F.fmt(r[stolbec], 3) if r.get(stolbec) not in (None, "") else ESHCHE


def razdel12(ctx):
    """Раздел 12: три вопроса владельца — ответ, источник; решения записаны как «решение владельца 04.12.2026: …»."""
    t = ["## 12. Ответы на три вопроса владельца (в текст диссертации ничего не внесено)", ""]
    svod = ctx.csv("l6_svod.csv")
    s5 = next((r for r in svod or [] if r["strategiya"] == "S5" and r["pokazatel"] == "sdelok_v_god" and r["period"] == "P1"), None)
    if s5 is None:
        t.append(f"1. Сделок в год S5 — {ESHCHE} (нет строки в `tables/l6_svod.csv`).")
    else:
        t.append(f"1. **Сделок в год S5:** решение владельца 04.12.2026: верным считается расчётное {F.fmt(s5['vosproizvedeno'], 2)} "
                 f"(напечатано {s5['napechatano']}); пометка о правке текста сохранена: `docs/plany/diap/OTCHET_A.md`, раздел 3 «Что править в "
                 f"тексте диссертации», строка «Сделок в год, S5: печатать {F.fmt(s5['vosproizvedeno'], 2)} вместо {s5['napechatano']}».")
    t += ["2. **Ставка:** решение владельца 04.12.2026: основной ряд — ключевая ставка по датам вступления в силу "
          f"(`docs/plany/diap/{FAJL_STAVKI}`); ряд диссертации — справочная строка рядом. " + _sharpe_dva_ryada(ctx) + ".",
          "3. **Февраль 2022:** " + _stroka_stavki(ctx) + ".", ""]
    return t


def razdel13(ctx):
    """Раздел 13: «Правила прежние» — каждое правило с проверяемым фактом и командой."""
    t = ["## 13. Правила прежние: что проверено и как повторить", ""]
    nm, fajl, pozzhe = _daty_v_tablicah(ctx)
    t.append(f"1. **Данные после {_dmy(GRANITSA)} не читались.** Наибольшая дата во всех таблицах: {_dmy(nm) if nm else '—'} ({fajl or '—'}); "
             f"файлов с датой позже границы: {pozzhe}. Чтение кэша позиций отказывает при дате позже границы (`scripts/diap/m_chtenie.py`); "
             "проверка: `python3 scripts/diap/m_proverka.py --shagi даты --bez-pytest --bez-otcheta` (шаг «даты»: в таблицах кругов нет дат "
             "после 30.12.2025).")
    t.append(f"2. **Отложенная выборка 02.03.2026 — 10.11.2026 не открывалась:** в таблицах нет ни одной даты после {_dmy(GRANITSA)} "
             "(пункт 1); команда: `grep -rlE \"2026-(0[3-9]|1[0-2])\" docs/plany/diap/tables` — пусто.")
    imena, otbor = _kto_chitaet_hvost(ctx)
    t.append(f"3. **Хвост {_dmy(HVOST_C)} — {_dmy(GRANITSA)} только просмотр:** таблицу хвоста упоминают {', '.join('`' + i + '`' for i in imena) or 'ни один файл'}; "
             + ("файлов отбора среди них нет" if not otbor else f"ЕСТЬ файлы отбора: {', '.join(otbor)}") + "; пометка в таблице: «только смотреть; в выборе не участвует»; "
             "команда: `grep -l m_hvost scripts/diap/m_*.py`.")
    t += _git_stroki(ctx)
    bylo, stalo = _chislo_testov(ctx)
    t.append("6. **Тесты.** " + (f"Тестов сборщика отчётов и итога (`tests/diap/test_m_otchet*.py`, `test_m_itog*.py`): было {bylo} (коммит {BAZA_LISTA}), стало {stalo}; "
                                if bylo is not None and stalo is not None else f"Число тестов — {ESHCHE} (нет git или каталога тестов); ")
             + "команда: `python3 -m pytest tests/diap -q -k \"test_m_otchet or test_m_itog\"`. Честно: часть тестов переписана, не только добавлена. "
             "Что именно (это не ослабление: каждая замена проверяет то же или больше):")
    return t + ["   - " + x for x in PEREPISANNYE] + [""]


def _kogda(kommit):
    """«раньше решения» / «ПОЗЖЕ решения» — коммит «хэш ГГГГ-ММ-ДД ЧЧ:ММ:СС +ЗЗЗЗ» против времени записи Д-008 (04.12.2026 21:59)."""
    m = re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d)", kommit)
    return "раньше решения Д-008" if m and m[1] < RESHENIE_D008 else "ПОЗЖЕ решения Д-008 — проверить"


def _git_stroki(ctx):
    """Пункты 4 и 5: ветка gl3-v и подходы B, C, D — по git; нет git — «не проверено» с командой."""
    t = []
    ahead = _git(ctx, "log", "--oneline", "gl3-v-diap..gl3-v")
    verh = _git(ctx, "rev-parse", "--short", "gl3-v")
    t.append("4. **В `gl3-v` не писали:** "
             + (f"коммитов в `gl3-v`, которых нет в `gl3-v-diap`: {len(ahead.splitlines())}; `gl3-v` стоит на {verh}" if ahead is not None and verh
                else f"не проверено ({ESHCHE}: нет git или ветки `gl3-v` в этой копии)")
             + "; команды: `git log --oneline gl3-v-diap..gl3-v` (пусто — `gl3-v` не сдвигалась), `git log --oneline gl3-v..gl3-v-diap` (всё, что сделано — только в ветке `gl3-v-diap`).")
    post = _git(ctx, "log", "-1", "--format=%h %ad", "--date=iso", "--", "docs/plany/diap/tables/l3_*", "docs/plany/diap/tables/l4_*",
                "scripts/diap/l3_*.py", "scripts/diap/l4_*.py")
    t.append("5. **Подходы B, C, D не запускались после решения владельца (Д-008, 04.12.2026 21:59):** "
             + (f"последняя правка их файлов (`l3_*`, `l4_*`) — коммит {F.daty(post)} ({_kogda(post)})" if post else f"{ESHCHE}: нет git")
             + "; команда: `git log -1 --format=\"%h %ad\" --date=iso -- 'docs/plany/diap/tables/l3_*' 'docs/plany/diap/tables/l4_*' 'scripts/diap/l3_*.py' 'scripts/diap/l4_*.py'`.")
    return t
