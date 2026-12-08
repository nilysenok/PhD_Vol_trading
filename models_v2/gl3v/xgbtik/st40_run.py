"""Лист ИТ-Л4: описание итоговой модели XGBoost для раздела 2.2 диссертации — сборка и сверка.

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st40_run --write    # пишет `docs/plany/xgb/tik/itog_x026/{OPISANIE_2_2.md,GIPERPARAMETRY.md,GIPERPARAMETRY.csv}`
  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st40_run --check    # пересчёт и побитная сверка с файлами (код 1 — расхождение)

Текст собирается кодом из констант пакета, меты ячеек и csv построителей `st37_run`, `st39_run` (`st40_text`, `st40_res`, `st40_cav`); версия — из `krug_11/VYBOR_K11.csv`. Ячейки и прогнозы не пересчитываются,
новых пар не открывается, данные после 27.02.2026 не читаются."""
from __future__ import annotations

import argparse
import hashlib
import sys

from .consts import DOC, HORIZONS, OWN_NAMES
from .st40_cav import sec6
from .st40_refs import appendix, refs
from .st40_res import load, sec5
from .st40_src import Src, attempts, goals, hyper, version
from .st40_tabl import files as tabl_files, g, shas_text, too_wide
from .st40_text import sec1, sec2, sec3, sec4

OUT = DOC / "itog_x026"
TOC = ("1. Данные и цель", "2. Опора: логарифмическая HAR по панели 17 бумаг", "3. Деревья (3.1 устройство; 3.2 входы и целевая функция; 3.3 гиперпараметры; 3.4 доля поправки и запрет на выходных; 3.5 формы прогноза T2v и T2a)",
       "4. Протокол", "5. Результаты (5.1 цели; 5.2 чтения А и Б; 5.3 сравнение с HAR-J K14 и тест Дибольда — Мариано; 5.4 вклад опоры и деревьев; 5.5 по годам; 5.6 два периода; "
       "5.7 таблица «K14, опора без деревьев, версия»; 5.8 три строки сравнения)",
       "6. Честные оговорки", "Приложение А. Ссылки на код: файл:строка", "Приложение Б. Версии, входы, источники")


def context(src: Src) -> dict:
    ver = version(src)
    return {"src": src, "ver": ver, "hy": hyper(src, ver), "L": load(src), "goals": goals(src)}


def head(C: dict) -> str:
    ver, n = C["ver"], attempts(C["src"])
    vs = "; ".join(f"h{h} (ступень `{ver[h]['stupen']}`, форма прогноза `{ver[h]['forma']}`)" for h in HORIZONS)
    w = {h: next(x["w"] for x in C["hy"] if x["h"] == h) for h in HORIZONS}
    return ("# Описание итоговой модели XGBoost для раздела 2.2 (проект)\n\n"
            "Проект текста: в диссертацию не вносится. Собирается кодом `python3 -m models_v2.gl3v.xgbtik.st40_run --write` из констант кода, меты ячеек и csv построителей; сверка — `--check`. "
            "Каждое утверждение об устройстве несёт ссылку [n] на файл и строку в приложении А; числа берутся только из файлов-источников (приложение Б). "
            f"Статус: разработка, цифры — потолок (выбор среди {n} открытых пар); отложенная выборка 02.03–10.11.2026 не открывалась, данные после 27.02.2026 не читались. "
            "Версия круга 11 принята владельцем базовой 08.12.2026 (блок X-032); новых кругов отбора нет.\n\n"
            f"Версия по горизонтам (из `krug_11/VYBOR_K11.csv`): {vs}. Названия ступеней — только в скобках здесь и в приложении Б.\n\n"
            "**В двух словах.** Итоговая модель на каждом горизонте — опора, логарифмическая HAR по панели 17 бумаг (линейная регрессия логарифма RV на RV за день, неделю и месяц, скачки цены, долю падения и объём; общие наклоны для 17 бумаг), "
            "плюс поправка деревьев XGBoost, общих для 17 бумаг и начинающих от опоры. Доля поправки деревьев: " + ", ".join(f"h{h} — {g(w[h])}" for h in HORIZONS)
            + "; форма прогноза: " + ", ".join(f"h{h} — {ver[h]['forma']}" for h in HORIZONS) + ".\n\n"
            "**Оглавление.**\n\n" + "\n".join(f"- {t}" for t in TOC) + "\n")


def appendix_b(C: dict) -> str:
    ver, hy = C["ver"], C["hy"]
    lines = [f"- h{h}: ступень `{ver[h]['stupen']}`, форма `{ver[h]['forma']}`; опора `{next(x['opora'] for x in hy if x['h'] == h)}`; ячейки-источник деревьев `{next(x['source'] for x in hy if x['h'] == h)}`" for h in HORIZONS]
    keys = hashlib.sha256("\n".join(f"{x['h']}:{x['year']}:{k}" for x in hy for k in x["keys"]).encode()).hexdigest()
    return ("## Приложение Б. Версии, входы, источники\n\n" + "\n".join(lines) + "\n\nСобственные признаки бумаги (перечень имён панели): " + ", ".join(f"`{n}`" for n in OWN_NAMES)
            + f".\n\nСводка ключей ячеек версии (sha256 отсортированных ключей): `{keys}`.\n\nИсточники (sha256 файлов):\n" + shas_text(C["src"]) + "\n")


def build(src: Src | None = None, root=None) -> dict:
    """{имя файла: текст}; ширина таблиц не больше 60 знаков (иначе ValueError)."""
    src = src or Src()
    C = context(src)
    R = refs(root)
    body = [head(C), sec1(C, R), sec2(C, R), sec3(C, R), sec4(C, R), sec5(C, R), sec6(C, R)]
    body += ["## Приложение А. Ссылки на код: файл:строка\n\n" + appendix(R) + "\n", appendix_b(C)]
    out = {"OPISANIE_2_2.md": "\n\n".join(b.strip("\n") for b in body) + "\n", **tabl_files(src)}
    for name, text in out.items():
        if name.endswith(".md") and too_wide(text):
            raise ValueError(f"{name}: строка шире 60 знаков: {too_wide(text)[0]!r}")
    return out


def write(out: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in out.items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"записано {OUT / name} ({len(text)} знаков, {text.count(chr(10))} строк)")


def check(out: dict) -> int:
    bad = [n for n, t in out.items() if not (OUT / n).exists() or (OUT / n).read_bytes() != t.encode("utf-8")]
    for n in bad:
        print(f"РАСХОЖДЕНИЕ: {n}")
    print(f"{len(out) - len(bad)} из {len(out)} файлов совпали побитно")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--write", action="store_true")
    m.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = build()
    if a.write:
        write(out)
        return 0
    return check(out)


if __name__ == "__main__":
    sys.exit(main())
