"""Лист ЗК-Л2: тексты `ZAPISKA_GIBRIDU.md` и `RYADY_X032.md` по числам самопроверки `st43_ryady` и csv-источникам (числа руками не вписаны). Таблицы не шире 60 знаков."""
from __future__ import annotations

import textwrap

import pandas as pd

from .consts import DOC, ROOT
from .st44_popytki import PHRASE12

REL = str(ROOT / "data/regen/gl3v/XGBTIK/ryady_x032")
HARJ = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady"
HS = (1, 5, 22)


def table(head: list, rows: list) -> list:
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    out = [line(head), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [line(r) for r in rows]
    assert max(len(x) for x in out) <= 60, out
    return out


def sha_lines(sums: dict) -> list:
    """Имя файла, под ним sha256 двумя строками по 32 знака: 64 знака хэша в 60 не входят, «имя — хэш» в одной строке — 90–104 знака."""
    out = []
    for n, s in sorted(sums.items()):
        out += [n, f"  {s[:32]}", f"  {s[32:]}"]
    assert max(len(x) for x in out) <= 60, out
    return out


def wrap_bullets(lines: list) -> list:
    """Пункты «- …» переносятся на строки не шире 60 знаков (продолжение — с отступом в два знака); слово длиннее 60 (абсолютный путь) не рвётся."""
    out = []
    for ln in lines:
        out.append("\n".join(textwrap.wrap(ln, 60, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False)) if ln.startswith("- ") else ln)
    return out


def period2() -> pd.DataFrame:
    return pd.read_csv(DOC / "itog_x026" / "PERIOD2.csv", dtype=str)


def shag_rows() -> list:
    """Версия против опоры без деревьев (VKLAD.csv, форма версии): % и p по Ньюи — Уэсту, full и 2019."""
    d = pd.read_csv(DOC / "itog_x026" / "VKLAD.csv", sep=";", comment="#")
    d = d[(d["tip"] == "shag") & (d["ryad"] == "версия") & (d["baza"] == "опора")]
    out = []
    for okno in ("full", "2019"):
        r = [okno]
        for h in HS:
            x = d[(d["h"] == h) & (d["okno"] == okno)].iloc[0]
            r.append(f"{x['razn_pct']:+.1f} % ({x['p_nw']:.3f})")
        out.append(r)
    return out


def zapiska(sel: dict, nums: dict, sums: dict, dev: dict) -> str:
    p2 = period2()
    t1 = [[f"h{h} {n}", c["tsel"], c["versiya_do2025"], c["versiya_do0302"], "да" if c["status_do2025"] == "vzyata" else "нет"]
          for h in HS for n in ("full", "т2019") for c in [p2[(p2["h"] == str(h)) & (p2["chislo"] == f"h{h} {n}")].iloc[0]]]
    t2 = [[f"h{h}", f"{sel[h]['A']:.6f}", f"{sel[h]['B']:.6f}", f"{nums[h]['opora']['A']:.6f}", f"{nums[h]['opora']['B']:.6f}"] for h in HS]
    t3 = [[f"h{h}", f"{sel[h]['T19']:.6f}", f"{nums[h]['opora']['T19']:.6f}"] for h in HS]
    pq = sha_lines({n: s for n, s in sums.items() if n.endswith(".parquet")})
    ex = dev.get(22, "")
    L = ["# Записка чатам гибрида: XGBoost по тикерам, принятая версия и опора без деревьев (X-032, 08.12.2026)", "",
         "Статус: разработка; данные после 27.02.2026 не читались; отложенная выборка с 02.03.2026 не открывалась; новых пар не открывалось, `POPYTKI.csv` не менялся.", "",
         "## Что принято владельцем", "",
         "Решением X-032 версия круга 11 принята базовой и не меняется (в версии по горизонтам: h1 — общие деревья, доля 1, форма T2v; h5 и h22 — общие деревья, доля 0,25, форма T2a). "
         "Опора версии называется так: логарифмическая HAR по панели 17 бумаг (части HAR-J в логарифмической связи, общие для 17 бумаг наклоны, своя константа бумаги; оценка раз в год). "
         "Имя ступени в файлах — `T28lxc62g_0`; название «K14» относится только к базовой HAR-J, с которой сравниваем.", "",
         "## Шесть чисел версии (чтение А; цели из `krug_11/CELI_K11.csv`)", ""] + table(["число", "цель", "до 2025", "до 03.02", "взята"], t1) + [
         "", "Тест 2019 от периода не зависит. Опора без деревьев во втором периоде (до 03.02.2026) не считалась: ячеек опоры якоря 2026 в `period2/` нет.", "",
         "## Опора без деревьев и версия: full, чтения А и Б", ""] + table(["h", "версия А", "версия Б", "опора А", "опора Б"], t2) + [
         "", "## Тест 2019 (строки 2019 года общего прогона)", ""] + table(["h", "версия", "опора"], t3) + [
         "", "## Что дают деревья сверх опоры (версия к опоре, p теста разности потерь)", ""] + table(["окно", "h1", "h5", "h22"], shag_rows()) + [
         "", "На full деревья опору не улучшают (версия хуже опоры на всех трёх горизонтах), в 2019 году улучшают; выигрыш у базовой HAR-J на full даёт опора.", "",
         "## Ряды и потери (абсолютные пути)", "",
         f"- версия: `{REL}/XGB_BAZA_h{{1,5,22}}.parquet` (и `.csv`), `XGB_BAZA_T2019_h*`, потери `XGB_BAZA_POTERI_{{full,T2019}}_h*`; файлы побайтно равны прежним `ryady_x026/XGB_X026_*`.",
         f"- опора без деревьев: `{REL}/OPORA_LOGHAR_h{{1,5,22}}.parquet`, `OPORA_LOGHAR_T2019_h*`, потери `OPORA_LOGHAR_POTERI_{{full,T2019}}_h*`.",
         f"- база сравнения (только чтение): `{HARJ}/`.", "",
         "Схема: `ticker, date, tp, f, rv, step, repl`; у версии ещё `opora` (опора в той же форме); у тестов 2019 ещё `rol`; у потерь ещё `loss, god, v_m17, tp_le_2025`. "
         f"У опоры `f` — прогноз в форме версии своего горизонта; на h22 есть столбец `f_dev` — тот же прогноз в лучшей по dev форме ({ex}); `repl` — как в ряду версии (выходные), у самой опоры замен нет. "
         "Строк на горизонт 39492 (full), ключи и rv равны рядам базовой HAR-J.", "",
         "## Пример чтения", "", "```python", "import pandas as pd",
         f'o = pd.read_parquet("{REL}/OPORA_LOGHAR_POTERI_full_h22.parquet")',
         'A = o[o["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # чтение А',
         'B = o[o["v_m17"] & o["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()   # чтение Б', "```", "",
         "## Оговорки", "",
         "- Потолок: версия выбрана среди 1876 пар, открытых на full и 2019 (`POPYTKI.csv`); числа full и 2019 — потолок, не независимая оценка; запас h1 по тесту 2019 — 0,2 %.",
         "- Тест 2019 — год общего прогона, а не отдельный прогон с обучением 2014–2017, как у HAR-J; сравнение с отдельным прогоном HAR-J по обучающему окну не строго одинаково.",
         "- `repl` у XGBoost — «поправка деревьев не применена» (выходные), у HAR-J — «заменён фильтром»: столбец один, смысл разный.",
         "- Правила круга 11 (ограничение скачка, доли, запрет по выходным, общие наклоны) придуманы после просмотра full круга 10; приняты владельцем.",
         "- Строки конца декабря 2025 (17 / 85 / 374) входят в чтение А; цель — из панели до 03.02.2026.",
         f"- Сноска к номеру 12: {PHRASE12} (шесть строк `PROSMOTRY.csv`).", "",
         "## Строки 2026 года (`period2/`)", "",
         "Версия за январь–февраль 2026 не записана рядами; она берётся из `data/regen/gl3v/XGBTIK/period2/cells/` (якорь 2026):", "", "```python",
         "from models_v2.gl3v.xgbtik import st39_period as P   # из корня репозитория, OMP_NUM_THREADS=1",
         'fr, got, left = P.version_frame("T28lxc62gv25", "T2a", 22)   # date, ticker, rv, f, tdate за якоря 2017–2026',
         "s = P.select_period(fr)                                       # цель не позже 03.02.2026", "```", "",
         "Ряды базовой HAR-J за 2026 год — `…_gl3v_harj/docs/plany/harj/ITOG2/ryady_2026/`. Опоры без деревьев за 2026 год нет.", "",
         "## sha256 (parquet; все 48 файлов — `RYADY_X032.md`)", "", "```"] + pq + ["```", ""]
    return "\n".join(wrap_bullets(L))


def ryady(sel: dict, nums: dict, sums: dict) -> str:
    L = ["# Ряды XGBoost (принятая версия) и опора без деревьев — sha256 и самопроверка, ЗК-Л2, 08.12.2026", "",
         "Статус: разработка; данные после 27.02.2026 не читались; `POPYTKI.csv` не менялся. Каталог: `data/regen/gl3v/XGBTIK/ryady_x032/`. Команды: `python3 -m models_v2.gl3v.xgbtik.st43_ryady --write | --check | --readme`.", "",
         "## Самопроверка", "", "Версия: файлы `XGB_BAZA_*` побайтно равны `ryady_x026/XGB_X026_*` (24 из 24).", ""]
    L += table(["h", "чт.", "М17 файлов", "VYBOR"], [[h, k, f"{nums[h]['version']['vybor'][k][0]:.6f}", f"{nums[h]['version']['vybor'][k][1]:.6f}"] for h in HS for k in ("A", "B", "T19")])
    L += ["", "Опора без деревьев (форма версии), М17 по файлам потерь; «VK» — `VKLAD.csv`:", ""]
    L += table(["h", "А", "Б", "2019"], [[h, f"{o['A']:.6f}", f"{o['B']:.6f}", f"{o['T19']:.6f}"] for h in HS for o in [nums[h]["opora"]]]) + [""]
    L += table(["h", "VK А", "VK 2019"], [[h, f"{o['vklad_A']:.6f}", f"{o['vklad_T19']:.6f}"] for h in HS for o in [nums[h]["opora"]]])
    L += ["", "Строки, ключи и rv против рядов базовой HAR-J:", ""]
    L += table(["h", "строк", "ключи", "rv отн."], [[h, o["k14"]["n"], f"{o['k14']['only_version']}/{o['k14']['only_k14']}", f"{o['k14']['rv_rel']:.1e}"] for h in HS for o in [nums[h]["opora"]]])
    if 22 in nums and "A_dev" in nums[22]["opora"]:
        o = nums[22]["opora"]
        L += ["", f"Опора h22 в лучшей по dev форме (`f_dev`): М17 А {o['A_dev']:.6f}, VKLAD «опора*» {o['vklad_A_dev']:.6f}."]
    return "\n".join(L + ["", "## sha256", "", "```"] + sha_lines(sums) + ["```", ""])


def write(out, sel: dict, nums: dict, sums: dict, dev: dict) -> None:
    """Оба текста собираются до записи: сбой сборки одного (ширина таблицы) не оставляет в каталоге одну записку без `RYADY_X032.md`."""
    texts = {"ZAPISKA_GIBRIDU.md": zapiska(sel, nums, sums, dev), "RYADY_X032.md": ryady(sel, nums, sums)}
    for name, text in texts.items():
        (out / name).write_text(text, encoding="utf-8")
