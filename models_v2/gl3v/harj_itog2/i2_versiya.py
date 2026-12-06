"""HARJ-ITOG2: версия как параметр сборки. `i2_komanda --versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА` строит по готовым рядам версии `ID` те же таблицы двух периодов (`PERIOD_*.csv`, `GODA.csv`), короткий `ITOG_{ID}.md`
(шесть чисел и отклонения, D и планки, по бумагам, по годам и янв–фев 2026, фильтр и доли замен, устойчивость) и ряды с потерями (`ryady/`). Без параметра собирается базовая (`i2_vyhody`) — её выходы не меняются.
Ряды в каталоге: `ID.h{1,5,22}.full.parquet`, `ID.T2019_h{1,5,22}.parquet`, `ID.Y2026_h{1,5,22}.parquet` (столбцы `date, ticker, rv, f, tp, repl, step`; `f_nof` — если есть, добавляются «без фильтра» и вариант А).
Не строятся (нужны движок и сравниваемые версии): бутстрап, сравнение версий, чтения Б по бумагам вне периода, контроль против `POD/`. Даты прогноза позже 03.02.2026 — отказ (`i2_period.PeriodError`)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import i2_g26 as G26, i2_poteri as PT, i2_ryady as X, i2_spec as S, i2_tabl as T, i2_tekst5 as T5, i2_vyhody as V


def load(vid: str, folder: Path) -> tuple:
    """(Z с ключами ("full", h), ("test", h); Z26 {h: кадр}); нет файла — понятная ошибка."""
    Z = {}
    for h in S.HORIZONS:
        for key, fname in (("full", f"{vid}.h{h}.full.parquet"), ("test", f"{vid}.T2019_h{h}.parquet")):
            p = folder / fname
            if not p.exists():
                raise FileNotFoundError(f"нет ряда версии {vid}: {p}")
            Z[(key, h)] = pd.read_parquet(p)
    return Z, G26.stored(folder, vid)


def build(vid: str, folder: Path) -> dict:
    """{'files': {имя: текст}, 'Z': ряды, 'Z26': ряды 2026}; таблицы — те же функции, что у базовой."""
    Z, Z26 = load(vid, folder)
    tabs = V.period_tables(Z, Z26)
    tabs["GODA.csv"] = T.goda({h: Z[("full", h)] for h in S.HORIZONS})
    files = {n: V.csv(df) for n, df in tabs.items() if n.startswith("PERIOD_")}
    files["ITOG.md"] = text(vid, tabs)
    return {"files": files, "Z": Z, "Z26": Z26}


def text(vid: str, tabs: dict) -> str:
    """Короткий итог версии: узкие таблицы двух периодов рядом (≤ 60 знаков); цели и планки блока 8 — как у базовой."""
    return (f"# Версия {vid}: итог для двух периодов\n\nСтатус: разработка; отложенная выборка (с 02.03.2026) не открывалась; основная панель — до 03.02.2026. «До 2025» — даты прогноза 2017–2025; "
            "«до 03.02.2026» — те же строки плюс прогнозы 2026 года с датой цели не позже 03.02.2026. Цели full 0.480 / 0.740 / 0.900, тест 2019 0.297 / 0.413 / 0.456; планки блока 8: 0 — D ≤ 2 %, 1 — ≤ 1,5 %, 2 — ≤ 1 %. "
            "Бутстрап, сравнение версий и контроль против `POD/` в этой сборке не строятся.\n\n"
            f"## Шесть чисел\n\n{T5.chisla_views(tabs)}\n## D и планки\n\n{T5.d_view(tabs)}\n## По бумагам\n\n{T5.per_ticker(tabs)}\n## По годам и январь–февраль 2026\n\n{T5.goda_view(tabs)}\n"
            f"## Фильтр и доли замен\n\n{T5.filter_view(tabs)}\n## Устойчивость (без года, без бумаги)\n\n{T5.ustojch_view(tabs)}\n")


def out(vid: str, folder: Path, dest: Path) -> int:
    """Пишет таблицы и `ITOG.md` в `dest`, ряды (full, тест 2019, потери) — в `dest/ryady/` под именем версии, `VERSIYA.json` — вход и sha ряда."""
    b = build(vid, folder)
    dest.mkdir(parents=True, exist_ok=True)
    for n, t in b["files"].items():
        (dest / n).write_text(t, encoding="utf-8")
    Zf = {h: b["Z"][("full", h)] for h in S.HORIZONS}
    Zt = {h: b["Z"][("test", h)] for h in S.HORIZONS}
    shas = X.write(Zf, dest / "ryady", vid) | X.write_t(Zt, dest / "ryady", vid) | PT.write(Zf, Zt, dest / "ryady", vid)
    (dest / "VERSIYA.json").write_text(json.dumps({"версия": vid, "каталог_рядов": str(folder), "sha256": shas}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"версия {vid}: {len(b['files'])} файлов в {dest}, ряды — {dest / 'ryady'}")
    return 0
