"""`README.md` каталога приложения: что в каком файле, определения, статус, хэши входов."""
from __future__ import annotations

import hashlib

from ..lgbm_nhc import bylo
from . import spec
from .render_pop import S0_FILE

FILES = [
    ("PO_GODAM.md / .csv", "М17 по годам 2017–2025 и «янв–фев 26»: итоговые версии full, новая HAR-J, прежняя LightGBM; чтения А и Б"),
    ("PO_BUMAGAM.md / .csv", "QLIKE по 17 бумагам: два периода × два чтения (full), тест 2019 (одно чтение); строка М17 в конце каждой таблицы"),
    ("DVA_PERIODA_DVA_CHTENIYA.md / .csv", "сводная: шесть чисел и строки сравнения × три периода × два чтения; тест 2019"),
    ("POPYTKI.md", "счёт попыток и открытий: сверка с ожиданием, открытия full и теста 2019, просмотры, повторы, ступени dev, все строки VOROTA, все замки"),
    ("POPYTKI_*.csv", "те же таблицы полностью (с путями первичных файлов): OTKRYTIYA_FULL, OTKRYTIYA_TEST2019, ZAMKI, VOROTA, STUPENI, POVTORY"),
    ("GATES.md, OTCHET_V36_PRIL.md", "гейты листа и отчёт"),
]
DEFS = [
    "Потеря QLIKE: r = RV/F, r − ln r − 1 (`common.evalq`); строки RV ≤ 0 вне счёта. QLIKE бумаги — среднее по её строкам; М17 — среднее по 17 бумагам. У h5 потеря строки — среднее по зёрнам 42–44.",
    "Чтение А: строка относится к году даты прогноза. Чтение Б: плюс дата цели не позже конца окна — 31.12.2025 для 2017–2025.",
    "Окна с 2026 годом («2017 — 03.02.2026», «янв–фев 2026»): все цели не позже 03.02.2026, поэтому чтение Б равно А (определение листа; дословное «цель ≤ 31.12.2025» убрало бы строки 2026 года целиком, и Б этого периода совпало бы с Б столбца 2017–2025).",
    "Прежняя версия — действующая до блока 07.12 (`itog/VERSII.csv`): h1 `H1-5.OBA`, h5 `H5-7.SREZ`, h22 `H22-11.ENS.K` (без сигнала) и `H22-18.ENSK1.K` (с сигналом). Рядов 2026 года и теста 2019 у неё нет — «–».",
    "HAR-J — новая K14.W62.U125 (`ITOG2/ryady`, сумма по записке до чтения; строки 2026 года — `ryady_2026`). Дата цели для чтения Б — из ряда HAR-J того же горизонта.",
    "Базовая версия h22 — с дивидендным сигналом (K1); без сигнала — строка сравнения. h5 теста 2019: основное `N+O` 0,371057, рядом `H5-T3.P.A` 0,377300 (дообучение на 2018 годе).",
    "Ряд `H5-T3.P.A` взят из `nh/t19r/T19R_P.parquet` (зёрна, столбец G); его М17 равен числу из файла потерь пакета рядов `LGBM_NH_POTERI_T2019_h5A` (соседний лист; 0,377300, расхождение 0).",
    "Метрики — только импорт (`lgbm_h5a.score`, `common.m17`, `lgbm_nhc.chtenie`, `lgbm_nhsr.series`); второго определения нет. Числа сверяются с записанными до шести знаков (`--check`).",
    "Не вошло: строка S0 (справочная, не итоговая) — её число 0,903371 в `POPYTKI.md`; отложенная выборка (с 02.03.2026) не открывалась; обучений нет.",
]


def inputs() -> list:
    r = spec.RYADY
    ps = [spec.NH / "h1/H1-N.OBA.P.series.parquet", spec.NH / "sloj/H5-NHS.DS.full.series.parquet", spec.NH / "sloj/H22-NHS.DS.full.series.parquet",
          spec.NH / "t19e/T19E_N+O.parquet", spec.NH / "h22/H22-NH.P.t19.series.parquet", spec.T3_FILE, S0_FILE, r / "LGBM_NH_T2019_h1.parquet", r / "LGBM_NH_T2019_h1P.parquet",
          spec.VOROTA, spec.REPO / "docs/plany/lgbm/itog/VERSII.csv"]
    ps += [r / "ryady_2026" / f"LGBM_NH_Y2026_{k}.parquet" for k in ("h1", "h22", "h22k1")] + [r / "ryady_2026/LGBM_NH_ZERNA_Y2026_h5.parquet"]
    ps += sorted((spec.NH).glob("*/OPENINGS*.jsonl")) + sorted(r.glob("H1T19_*.json"))
    for h in (1, 5, 22):
        ps += [bylo.RYADY / f"{bylo.HJ_PREFIX}_{s}h{h}.parquet" for s in ("", "T2019_")] + [bylo.HARJ / "docs/plany/harj/ITOG2/ryady_2026" / f"{bylo.HJ_PREFIX}_Y2026_h{h}.parquet"]
    ps += [spec.REPO / rel for rel, _ in (v for k, v in bylo.versii().items() if k in ("H1-5.OBA", "H5-7.SREZ", "H22-11.ENS.K", "H22-18.ENSK1.K"))]
    return ps


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text() -> str:
    out = ["# Материалы для приложения: LightGBM, итоговые версии (лист В36-PRIL)\n",
           "Статус: после независимой проверки; тест 2019 закрыт. Пакет `models_v2/gl3v/lgbm_nhpr` (`--write`, `--check`), тесты `tests/test_gl3v_lgbm_nhpr.py`. Обучений нет, строки позже 03.02.2026 не читались.\n",
           "## Файлы\n"] + [f"- `{a}` — {b}" for a, b in FILES] + ["\n## Определения\n"] + [f"- {x}" for x in DEFS]
    out += ["\n## Хэши входов (sha256)\n", "```"]
    for p in inputs():
        name = str(p.relative_to(spec.REPO)) if p.is_relative_to(spec.REPO) else p.name
        out.append(f"{sha(p)}  {name}")
    return "\n".join(out + ["```", ""])
