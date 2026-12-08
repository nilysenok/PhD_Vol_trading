"""Лист ЗК-Л3 (блок X-032): приложение к описанию 2.2 и материалы к нему — сборка и сверка.

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st44_run --write   # пишет `docs/plany/xgb/tik/zakrytie/{PRILOZHENIE.md,UMOLCHANIYA_U1_U14.md,POPYTKI_PO_KRUGAM.md,POPYTKI_PO_KRUGAM.csv}`
  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st44_run --check   # пересчёт и побитная сверка (код 1 — расхождение)

Всё собирается из csv и текстов пакета (`st44_src.FILES`); числа руками не вписываются; блоки не шире 60 знаков (иначе ValueError до записи). Ячейки и прогнозы не пересчитываются,
новых пар не открывается, данные после 27.02.2026 не читаются."""
from __future__ import annotations

import argparse
import sys

from .consts import DOC, HORIZONS
from .st40_res import load
from .st40_src import Src
from .st40_tabl import too_wide
from .st44_part import PARTS, TITLES
from .st44_popytki import csv_text, md as pop_md
from .st44_src import CSV, FILES, Doc
from .st44_umol import md as umol_md

OUT = DOC / "zakrytie"


def version_line(doc: Doc) -> str:
    return "; ".join(f"h{r['h']} `{r['stupen']} · {r['forma']}`" for r in doc.rows("vybor"))


def head(doc: Doc) -> str:
    n = len(doc.rows("popytki"))
    shas = "\n".join(f"- {FILES[k]}: {doc.sha(k)}" for k in FILES if k != "zhurnal")  # журнал растёт (только добавление): хэш сломал бы сверку при каждой новой записи
    toc = "\n".join(f"{i}. {t}" for i, t in enumerate(TITLES, 1))
    return ("# Приложение к описанию итоговой модели XGBoost (раздел 2.2): материалы закрытия, блок X-032\n\n"
            f"Статус: разработка и тест 2019–2025, потолок: выбор среди {n} открытых пар (`POPYTKI.csv`, круги 1–11); отложенная выборка 02.03–10.11.2026 не открывалась, данные после 27.02.2026 не читались; новых пар не открыто. "
            "Версия круга 11 принята владельцем базовой 08.12.2026 (X-032); новых кругов нет. Опора версии называется «логарифмическая HAR по панели 17 бумаг»; «K14» — только базовая HAR-J, с которой сравнивают. "
            "Собирается кодом `python3 -m models_v2.gl3v.xgbtik.st44_run --write` из csv-источников; сверка — `--check`.\n\n"
            f"Версия по горизонтам (из `krug_11/VYBOR_K11.csv`): {version_line(doc)}.\n\n**Части.**\n\n{toc}\n\nИсточники (sha256 файлов, пути от `docs/plany/xgb/tik/`; журнал `docs/plany/xgb/ZHURNAL.md` — только добавление, читаются записи X-026…X-030 для текстов и номеров строк умолчаний):\n{shas}\n")


def build(doc: Doc | None = None) -> dict:
    """{имя файла: текст}; ширина блоков не больше 60 знаков (иначе ValueError)."""
    doc = doc or Doc()
    L = load(Src(doc=doc.doc))
    parts = [f"## {i}. {t}\n\n{f(doc, L).strip(chr(10))}" for i, (t, f) in enumerate(zip(TITLES, PARTS), 1)]
    out = {"PRILOZHENIE.md": head(doc) + "\n" + "\n\n".join(parts) + "\n", "UMOLCHANIYA_U1_U14.md": umol_md(doc) + "\n", "POPYTKI_PO_KRUGAM.md": pop_md(doc), "POPYTKI_PO_KRUGAM.csv": csv_text(doc)}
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
