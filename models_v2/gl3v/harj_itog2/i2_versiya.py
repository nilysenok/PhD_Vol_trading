"""HARJ-ITOG2: версия как параметр сборки. `i2_komanda --versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА` строит по готовым рядам версии `ID` те же таблицы двух периодов (`PERIOD_*.csv`, `GODA.csv`), доли замен и М17 без замен по годам (`PERIOD_FILTR_GODA.csv`),
устойчивость в периоде до 2025 (`USTOJCH_DO2025.csv`), отличие от базовой тестом Дибольда — Мариано (`DM_S_BAZOVOJ.csv`, `i2_dm`), `ITOG.md` (первая строка и оговорки — `i2_vers_nachalo`; описание версии — `i2_vers_opis`; шесть чисел и отклонения, D и планки,
по бумагам, по годам и янв–фев 2026, фильтр и доли замен, устойчивость в двух периодах), ряды с потерями (`ryady/`) и ряды 2026 (`ryady_2026/`, `i2_ryady26`). Шапка csv — по версии (`status`); для копии базовой она равна шапке базовой.
Без параметра собирается базовая (`i2_vyhody`) — её выходы не меняются. Ряды в каталоге: `ID.h{1,5,22}.full.parquet`, `ID.T2019_h{1,5,22}.parquet`, `ID.Y2026_h{1,5,22}.parquet` (столбцы `date, ticker, rv, f, tp, repl, step`; `f_nof` — если есть, добавляются «без фильтра» и вариант А).
Не строятся (нужны движок и сравниваемые версии): бутстрап, сравнение версий, чтения Б по бумагам вне периода, контроль против `POD/`. Даты прогноза позже 03.02.2026 — отказ (`i2_period.PeriodError`)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from . import i2_dm as DM, i2_g26 as G26, i2_poteri as PT, i2_ryady as X, i2_ryady26 as R26, i2_spec as S, i2_tabl as T, i2_tekst5 as T5, i2_vers_nachalo as VN, i2_vers_opis as VO, i2_vers_info as VI, i2_vers_tab as VT, i2_versiya_tekst as VX, i2_vyhody as V

EXTRA_CSV = ("PERIOD_FILTR_GODA.csv", "USTOJCH_DO2025.csv", "DM_S_BAZOVOJ.csv")


def status(vid: str) -> str:
    """Первая строка csv: статус и версия (для копии базовой — шапка базовой побайтно)."""
    if vid == VI.BASE:
        return f"# статус: разработка; {VI.BASE_STATUS}; версия {vid}; full — 2017–2025 по дате прогноза, период до 03.02.2026 — с рядами 2026 (якорь 2026); отложенная выборка (с 02.03.2026) не открывалась; тест 2019 — отдельный прогон"
    return (f"# статус: разработка; версия {vid} ({VI.role(vid)}; строка сравнения, не базовая: базовая HAR-J — {VI.BASE}; {VI.BASE_DECISION}); full — 2017–2025 по дате прогноза, период до 03.02.2026 — с рядами 2026 (якорь 2026); "
            "отложенная выборка (с 02.03.2026) не открывалась; тест 2019 — отдельный прогон")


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


def dm_ref(vid: str) -> str:
    """С кем сравнивается версия тестом Дибольда — Мариано: базовая K14.W62 — с K11.Jl15, остальные — с базовой."""
    return VI.OLD_BASE if vid == VI.BASE else VI.BASE


def losses(Zf: dict, Zt: dict) -> dict:
    """{(вид, h): кадр дневных потерь версии} — те же кадры, что пишутся в файлы потерь (`i2_poteri.frame`)."""
    return {(k, h): PT.frame(PT.rows_of(k, Z[h]), k) for k, Z in (("full", Zf), ("T2019", Zt)) for h in S.HORIZONS}


def build(vid: str, folder: Path) -> dict:
    """{'files': {имя: текст}, 'Z': ряды, 'Z26': ряды 2026, 'tabs': таблицы}; таблицы периодов — те же функции, что у базовой."""
    Z, Z26 = load(vid, folder)
    Zf, Zt = ({h: Z[(k, h)] for h in S.HORIZONS} for k in ("full", "test"))
    tabs = V.period_tables(Z, Z26)
    tabs["GODA.csv"] = T.goda(Zf)
    tabs["PERIOD_FILTR_GODA.csv"] = VT.filter_years(Zf, Z26)
    tabs["USTOJCH_DO2025.csv"] = VT.ustojch_2025(Zf, Zt)
    tabs["DM_S_BAZOVOJ.csv"] = DM.table(losses(Zf, Zt), ref=dm_ref(vid))
    csv = lambda df: status(vid) + "\n" + df.to_csv(index=False)  # noqa: E731
    files = {n: csv(df) for n, df in tabs.items() if n.startswith("PERIOD_") or n in EXTRA_CSV}
    files["ITOG.md"] = VN.nachalo(vid, tabs, tabs["DM_S_BAZOVOJ.csv"]) + text(vid, tabs, Z)
    return {"files": files, "Z": Z, "Z26": Z26, "tabs": tabs}


def text(vid: str, tabs: dict, Z: dict) -> str:
    """Итог версии: описание, шесть чисел двух периодов рядом, D и планки, по бумагам, по годам, фильтр и доли замен, устойчивость в двух периодах, тест Дибольда — Мариано, файлы; таблицы ≤ 60 знаков.
    Порядок «Чтение Б» → «D и планки» не менять: на нём стоят сверки (`tests/test_gl3v_harj_kandidat_paket.py`)."""
    return (f"# Версия {vid}: итог для двух периодов\n\nСтатус: разработка; отложенная выборка (с 02.03.2026) не открывалась; основная панель — до 03.02.2026. «До 2025» — даты прогноза 2017–2025; "
            "«до 03.02.2026» — те же строки плюс прогнозы 2026 года с датой цели не позже 03.02.2026. Цели full 0.480 / 0.740 / 0.900, тест 2019 0.297 / 0.413 / 0.456; планки блока 8: 0 — D ≤ 2 %, 1 — ≤ 1,5 %, 2 — ≤ 1 %; "
            "D — наибольшее по модулю из шести отклонений (три full и три теста 2019), %; «среднее по бумагам» — М17, «среднее по годам» — среднее девяти годовых М17 2017–2025 (2026 не входит). "
            "Буква «Б» в тексте — только чтение Б (чат XGBoost). Бутстрап, сравнение версий и контроль против `POD/` в этой сборке не строятся.\n\n"
            f"{VO.opis(vid, Z[('full', 1)])}\n## Шесть чисел\n\n{T5.chisla_views(tabs)}\nЧтение Б (чат XGBoost: без строк с датой цели позже 31.12.2025; у теста 2019 оба чтения равны):\n\n{VX.chtenie_b(tabs)}\n\n"
            f"## D и планки\n\n{T5.d_view(tabs)}\n\n## По бумагам\n\n{T5.per_ticker(tabs)}\n\n## По годам и январь–февраль 2026\n\n{T5.goda_view(tabs, False)}\n\n"
            f"## Фильтр и доли замен\n\nДоля замен — замены / все строки ряда за период (включая строки rv ≤ 0); «М17 без» — без замен там, где ŷ > 0 (вариант «А»).\n\n{T5.filter_view(tabs)}\n\n"
            f"По годам (янв–фев 2026 — только прогнозы 2026 года):\n\n{T5.filter_years_view(tabs)}\n\n"
            f"## Устойчивость, период до 2025 (без года, без бумаги)\n\n{T5.ustojch_view(tabs, 'USTOJCH_DO2025.csv')}\n\n"
            f"## Устойчивость, период до 03.02.2026 (без года, без бумаги)\n\n{T5.ustojch_view(tabs)}\n\n"
            f"## Отличие от базовой: тест Дибольда — Мариано\n\n{dm_text(tabs['DM_S_BAZOVOJ.csv'], dm_ref(vid))}\n\n## Файлы\n\n{files_text(vid)}\n")


def dm_view(dm: pd.DataFrame) -> str:
    """Таблица теста: окно, h, вариант, разность М17 (база − версия), статистика HLN, p, лаг, число дат."""
    from . import i2_md as MD  # noqa: PLC0415

    win = dm["окно"].str.replace("full 2017–2025", "full").str.replace("тест 2019", "т2019")
    v = pd.DataFrame({"окно": win, "h": dm["h"], "вариант": dm["вариант"], "DM": ["—" if pd.isna(x) else f"{x:+.2f}" for x in dm["DM_HLN"]], "p": ["—" if pd.isna(x) else f"{x:.4f}" for x in dm["p"]], "лаг": dm["лаг"]})
    one = dm[dm["вариант"] == "проект"]
    d = pd.DataFrame({"окно": win[one.index], "h": one["h"], "разн. М17": [f"{x:+.6f}" for x in one["разность_М17"]], "дат": one["дат"], "общих строк": one["общих_строк"]})
    return f"{MD.md(v, 4, key=3)}\n\nРазность М17 (сравниваемая − версия, сумма ряда D_t), число дат и общих строк (одинаковы в двух вариантах):\n\n{MD.md(d, 4, key=2)}"


def dm_text(dm: pd.DataFrame, ref: str = None) -> str:
    ref = ref or VI.BASE
    return (f"Тест по дневным потерям (`DM_S_BAZOVOJ.csv`): ряд d_t = потеря версии `{ref}` (в таблице — «базовая») − потеря версии на общих строках чтения А (full — даты прогноза 2017–2025, rv > 0; тест 2019 — строки теста); статистика с поправкой Харви — Лейборна — Ньюболда, p двусторонний по t(T − 1); "
            "«+» — версия лучше. Вариант «проект» — `stat/core.py` (D_t = Σ_i d / (17·n_i), лаг h − 1 + ⌈4·(T/100)^{2/9}⌉); вариант «карточка» — как в `OKNO/OKNO.md`, раздел 6 (d_t — среднее по бумагам даты, лаг h − 1). "
            "«Разн. М17» — М17 сравниваемой версии минус М17 версии (сумма ряда D_t). Без поправки на множественность (шесть сравнений на окно).\n\n" + dm_view(dm))


def files_text(vid: str) -> str:
    return (f"- `ryady/` — ряды full, ряды теста 2019 и дневные потери (24 файла, схема и sha256 — `ryady/README.md`); `ryady_2026/` — ряды января–февраля 2026 (`ryady_2026/README.md`); `VERSIYA.json` — вход и sha256.\n"
            f"- Таблицы: `PERIOD_*.csv` (шесть чисел, D, по бумагам, по годам, фильтр, устойчивость), `PERIOD_FILTR_GODA.csv`, `USTOJCH_DO2025.csv`, `DM_S_BAZOVOJ.csv`; шапка каждого csv — статус и версия `{vid}`.\n"
            f"- Пересборка и сверка: `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --versiya {vid} --ryady <каталог рядов> --out | --check <каталог выхода>`.")


def write_all(vid: str, folder: Path, dest: Path, shown: str = None, built: dict = None) -> int:
    """Пишет таблицы и `ITOG.md` в `dest`, ряды (full, тест 2019, потери) и `README.md` с sha256 — в `dest/ryady/`, ряды 2026 и их `README.md` — в `dest/ryady_2026/`, `VERSIYA.json` — вход и sha; возвращает число файлов таблиц.
    `shown` — путь каталога `ryady/` в примерах README (по умолчанию `dest/ryady`; `check` подставляет путь проверяемого выхода)."""
    b = built or build(vid, folder)  # `built` — готовая сборка `build()` (пакет базовой строит её один раз)
    dest.mkdir(parents=True, exist_ok=True)
    for n, t in b["files"].items():
        (dest / n).write_text(t, encoding="utf-8")
    Zf = {h: b["Z"][("full", h)] for h in S.HORIZONS}
    Zt = {h: b["Z"][("test", h)] for h in S.HORIZONS}
    shown = shown or S.shown(dest / "ryady")
    shas = X.write(Zf, dest / "ryady", vid) | X.write_t(Zt, dest / "ryady", vid) | PT.write(Zf, Zt, dest / "ryady", vid)
    (dest / "ryady" / "README.md").write_text(VX.readme(vid, Zf, Zt, shas, b["tabs"], shown, Zf), encoding="utf-8")
    shown26 = str(Path(shown).parent / R26.DIR)
    shas26 = R26.write(b["Z26"], dest / R26.DIR, vid)
    (dest / R26.DIR / "README.md").write_text(R26.readme(vid, b["Z26"], shas26, shown26), encoding="utf-8")
    (dest / "VERSIYA.json").write_text(json.dumps({"версия": vid, "каталог_рядов": S.shown(folder), "sha256": shas, "sha256_ryady_2026": shas26}, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(b["files"])


def out(vid: str, folder: Path, dest: Path) -> int:
    n = write_all(vid, folder, dest)
    print(f"версия {vid}: {n} файлов в {dest}, ряды и README — {dest / 'ryady'}, ряды 2026 — {dest / R26.DIR}")
    return 0


def check(vid: str, folder: Path, dest: Path) -> int:
    """Пересборка во временный каталог и сверка с `dest` побайтно (таблицы, `ITOG.md`, `VERSIYA.json`, ряды, потери, ряды 2026, оба `README.md`); ничего в `dest` не пишет. Файлы `dest` не из этой сборки (пакет главы 3) не смотрит."""
    with tempfile.TemporaryDirectory() as tmp:
        write_all(vid, folder, Path(tmp), shown=S.shown(dest / "ryady"))
        bad = []
        for f in sorted(Path(tmp).rglob("*")):
            rel = f.relative_to(tmp)
            if f.is_file() and (not (dest / rel).is_file() or (dest / rel).read_bytes() != f.read_bytes()):
                bad.append(str(rel))
    print("check: ок" if not bad else "check: расхождения с пересборкой: " + ", ".join(bad))
    return 1 if bad else 0
