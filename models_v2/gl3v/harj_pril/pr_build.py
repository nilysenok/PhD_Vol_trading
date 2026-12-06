"""HARJ-PRIL: сборка восьми файлов приложения и README (`--build`), пересборка со сверкой с диском (`--check`), форма (`--forma`). Файл приложения собирает модуль `pr_<буква>`; числа — из пакетов и csv (только чтение)."""
from __future__ import annotations

from pathlib import Path

from . import pr_a, pr_b, pr_d, pr_e, pr_forma as FM, pr_fmt as F, pr_g, pr_src as R, pr_v, pr_z, pr_zh

MODULES = (("а", pr_a, "окна оценки: QLIKE по семи окнам в трёх периодах, тест Дибольда — Мариано, годы, где окно 62 мес. отличается от расширяющегося"),
           ("б", pr_b, "QLIKE по 17 бумагам, три горизонта, оба периода"), ("в", pr_v, "QLIKE по годам 2017–2025 и январь–февраль 2026, оба усреднения"),
           ("г", pr_g, "фильтр больших прогнозов: правило, доли замен по горизонтам и годам, QLIKE без замен"), ("д", pr_d, "устойчивость: 15 соседних вариантов, результат без каждой бумаги"),
           ("е", pr_e, "строки сравнения: K14, K11.Jl15, вторая клетка, формула 2.6, точная версия (имя в пакете и в R14), параметры"), ("ж", pr_zh, "порядок отбора: круги, просмотры, правило выбора, запись до счёта, проверяющие"),
           ("з", pr_z, "дефект IRAO: что исключено и как влияет на шесть чисел базовой"))


def readme() -> str:
    L = ["# Приложение к главе 3: материалы по новой базовой HAR-J", "", R.STATUS, "", R.BUILD, "", "Восемь файлов (буквы — пункт «а»–«з» блока 11 владельца, п. 6); у каждой таблицы подпись «Таблица П.<буква>.<n>» и одна фраза вывода; таблицы не шире 60 знаков.", ""]
    for _, m, what in MODULES:
        L.append(f"- `docs/plany/harj/PRILOZHENIE/{m.FILE}` — {what};")
    L += ["", "Рядом: `docs/plany/harj/PRILOZHENIE/GATES.md` — гейты сборки; `docs/plany/harj/PRILOZHENIE/SCHET_SPRAVKA.json` — справочный счёт для файла (з): числа без исключения IRAO, число просмотров (счётчики отбора не менялись).", ""]
    return "\n".join(L)


def texts() -> dict:
    """{имя файла: текст}: восемь файлов и README."""
    out = {m.FILE: m.build() for _, m, _ in MODULES}
    out["README.md"] = readme()
    return out


def cmd_build() -> list:
    R.PRIL.mkdir(parents=True, exist_ok=True)
    t = texts()
    for name, text in t.items():
        (R.PRIL / name).write_text(text, encoding="utf-8")
    return [f"записано {len(t)} файлов в {R.PRIL}"]


def forma() -> list:
    bad = []
    for letter, m, _ in MODULES:
        p = Path(R.PRIL / m.FILE)
        text = p.read_text(encoding="utf-8") if p.exists() else ""
        bad += [f"{m.FILE}: {x}" for x in FM.check_text(text, letter)]
    return bad


def cmd_forma() -> tuple:
    bad = forma()
    wide = sum("шире" in x for x in bad)
    nocap = sum("подпись" in x or "таблиц " in x or "нет таблиц" in x for x in bad)
    nofr = sum("вывод" in x for x in bad)
    ok = not bad
    return ok, [("ok" if ok else "ОШИБКА") + f"; ширина > 60: {wide}; таблиц без подписи: {nocap}; таблиц без ровно одной фразы вывода: {nofr}"] + bad


def cmd_check() -> tuple:
    """(ok, строки): пересборка в памяти и побайтная сверка с файлами на диске; README и восемь файлов обязательны."""
    bad = []
    for name, text in texts().items():
        p = R.PRIL / name
        if not p.exists():
            bad.append(f"{name}: файла нет")
        elif p.read_bytes() != text.encode("utf-8"):
            bad.append(f"{name}: файл на диске не равен пересборке")
    return not bad, [("ok; 9 файлов (8 + README), пересборка совпала побайтно" if not bad else "ОШИБКА")] + bad
