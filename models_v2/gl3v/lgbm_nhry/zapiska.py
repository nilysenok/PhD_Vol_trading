"""Записка для чата гибрида (`ZAPISKA_GIBRIDU.md`): версии, пути, числа в двух чтениях, опора, оговорки Л-036, Л-037, Л-040. Таблицы ≤ 60 знаков."""
from __future__ import annotations

from models_v2.gl3v.lgbm_nhry import build, spec
from models_v2.gl3v.lgbm_nhry.texts import DATA, LABEL, f6, table

ROOT = str(spec.REPO)


def versions() -> list:
    return table(["что", "версия", "ключ"], [
        ["h1 full", "H1-N.OBA.P", "full_h1"], ["h5 full", "H5-NHS.DS", "full_h5"], ["h22 с/с (база)", "H22-NHS.DS + K1", "full_h22k1"], ["h22 б/с (сравн.)", "H22-NHS.DS", "full_h22"],
        ["h1 т2019", "PO (и P рядом)", "T2019_h1 / h1P"], ["h5 т2019", "N+O (основное)", "T2019_h5"], ["h5 т2019 рядом", "H5-T3.P.A", "T2019_h5A"],
        ["h22 т2019", "P: с/с база, б/с сравн.", "T2019_h22(k1)"]])


def harj_table(res: list) -> list:
    from models_v2.gl3v.lgbm_nhry import sverka
    by, hj, rows = {r["key"]: r for r in res}, sverka.harj_numbers(), []
    for n in (1, 5, 22):
        rows.append([f"h{n}", f6(by[f"full_h{n}"]["m17_A"]), f6(hj[(n, "full")]), f6(by[f"T2019_h{n}"]["m17_A"]), f6(hj[(n, "T2019")])])
    return table(["h", "LGBM full", "HAR-J", "LGBM т19", "HAR-J"], rows)


def numbers(res: list) -> list:
    from models_v2.gl3v.lgbm_nhry import bazovye
    rows = [[LABEL[r["key"]], f6(r["m17_A"]), f6(r["m17_B"]), f6(r["zapisano"])] for r in res]
    h5a = next(r for r in bazovye.rows() if r["klyuch"] == "T2019_h5A")
    rows.append(["h5 т2019 +2018", f6(h5a["m17_A"]), f6(h5a["m17_B"]), f6(bazovye.RECORDED["T2019_h5A"])])
    return table(["версия", "А", "Б", "ворота"], rows)


def text(made: dict, res: list, ks: list, lines: list) -> str:
    from models_v2.gl3v.lgbm_nhry import bazovye
    t = ["# Записка для чата гибрида: ряды и потери итоговых версий LightGBM на новой опоре",
         "Статус: разработка; отложенная выборка (с 02.03.2026) не открывалась; даты прогноза ≤ 30.12.2025, цели ≤ 03.02.2026. Строки 05.01–03.02.2026 — в `ryady_2026/` (лист В34-RYADY2); в файлах full их нет.", ""]
    t += bazovye.section(bazovye.rows()) + ["**Версии:**", ""] + versions() + ["", "**Пути** (рабочая копия `gl3-v-lgbm`, абсолютные):", "",
         f"- ряды: `{ROOT}/{DATA}/{spec.PREFIX}_<ключ>.parquet` (и `.csv`)",
         f"- дневные потери: `{ROOT}/{DATA}/{spec.PREFIX}_POTERI_<ключ>.parquet`",
         f"- зёрна h5: `{ROOT}/{DATA}/{spec.PREFIX}_ZERNA_full_h5.parquet`, `{spec.PREFIX}_ZERNA_T2019_h5.parquet`, `{spec.PREFIX}_ZERNA_T2019_h5A.parquet`",
         f"- h5 теста 2019 с дообучением (`H5-T3.P.A`): `{ROOT}/{DATA}/{spec.PREFIX}_T2019_h5A.parquet`, `{spec.PREFIX}_POTERI_T2019_h5A.parquet`",
         f"- указатель базовых версий: `{ROOT}/docs/plany/lgbm/nh/ryady/BAZOVYE.csv` (и `.md`)",
         f"- строки 2026 года: `{ROOT}/{DATA}/ryady_2026/{spec.PREFIX}_Y2026_<h>.parquet` и `{spec.PREFIX}_POTERI_Y2026_<h>.parquet`, `<h>` = `h1`, `h5`, `h22`, `h22k1`; зёрна — `{spec.PREFIX}_ZERNA_Y2026_h5.parquet`",
         f"- README и суммы: `{ROOT}/docs/plany/lgbm/nh/ryady/README.md`, `SHA256SUMS.txt`", "",
         "Схема — как у HAR-J: `ticker, date, tp, f, rv, step, versiya`; потери — плюс `loss, god, v_m17, tp_le_2025` (тест 2019 — плюс `rol`, `v_val18`).",
         "`f` — прогноз RV дня `tp`. **h5:** `f` — геометрическое среднее зёрен, но потеря строки (`loss`) — среднее потерь трёх зёрен; считать М17 по `loss`.", "",
         "**М17** (среднее по 17 бумагам среднего QLIKE бумаги), чтение А — по году даты прогноза, Б — цель ≤ 31.12.2025 (у теста 2019 равны):", ""] + numbers(res)
    t += ["", "Рядом новая HAR-J K14 (пересчитано по её файлам потерь, равно записке до шести знаков), чтение А:", ""] + harj_table(res)
    from models_v2.gl3v.lgbm_nhry import y2026
    made26 = y2026.load_made()
    t += ["", "**Два периода** (М17, чтение А, LGBM; 2026 — 05.01–03.02.2026, строки 442 / 374 / 85 и 17 бумаг; по ним ничего не отбиралось; у h22 5 дат):", ""]
    t += y2026.two_periods(res, y2026.numbers(made26, made))
    t += ["", "**Опора** (прогноз HAR-J на строках панели, честные годовые якоря, одно правило для строк оценки и обучения): `docs/plany/lgbm/nh/opora/KAK_SDELANO.md`.", "",
          "**Оговорки (Л-036, Л-037, Л-040):**", "",
          "1. h22 без сигнала — строка сравнения (базовая — с сигналом, решение владельца 07.12): запас к цели 0,14 %; основа слоя — одна реализация неустойчивой конструкции (устойчивое число 0,8894). В чтении Б — 0,851982, выше цели 0,850.",
          "2. h22: `tp` — дата цели панели (`tpan`); по календарной дате версии (`tcal`) у 82 строк она не определена, М17 было бы 0,852248.",
          "3. h5 full хуже прежней версии на 0,85 % (0,620229 → 0,625507); вес HAR-J в слое: h5 ср. 0,108, h22 0,210 (с 2023 года у h5 — 0).",
          "4. h5 т2019: основное число 0,3711 (`N+O`), рядом 0,3773 (`H5-T3.P.A`, с дообучением на 2018 годе; только строки 2019 года). Пятое открытие теста 2019 для h5 (восьмое в блоке 07.12);",
          "   правило выбора записано после просмотра годовых чисел 2019 года; `N+O`: запас к цели 0,25 %, `H5-T3.P.A` цель 0,372 не взяло (+1,4 %); устройство прогона `N+O` (слоя `S` нет) отличается от full (`D+S`).",
          "5. h1 т2019: вид `PO` выбран по валидации 2018 (Т79), `P` — для сравнения; ряд получен повтором прогона (М17 теста и валидации 2018 совпали с воротами до 1e-9) — это не новое открытие.",
          "   Повтор сделан тем же кодом `lgbm_nh1`, числа h1 теста 2019 отдельно не пересчитывались; независимая проверка 07–08.12 переобучила заново h1 full `H1-N.OBA.P` (9 шагов × 3 зерна; М17 0,359757 в чтении А, 0,359885 в Б; макс. |Δ ln F| с рядом ворот 3,6·10⁻¹⁵). Блок остановки у h1 — строки 2018 года.",
          "6. h22 т2019: файл содержит только строки 2019 года (рядов 2018 года прогона нет); у h5 `N+O` строки 2018 года — только с целью ≤ 31.12.2018.",
          "7. Сравнивать с HAR-J — на общих ключах; расхождения ключей списком — `KLYUCHI_HARJ.md`, `KLYUCHI_HARJ_SPISOK.csv` (h22 full: 4 строки с rv = 0 есть только у HAR-J).", "",
          "**sha256 parquet-рядов и потерь** — в `SHA256SUMS.txt` (всего " + str(len(lines)) + " файлов данных).", ""]
    return "\n".join(t)
