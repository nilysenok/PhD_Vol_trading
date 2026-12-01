"""Р11-MAP: отчёт `MAP.md` из таблиц `MAP_*.csv` (данные и реестр не читаются — класс № 178/215).

  python3 -W ignore -m models_v2.gl3v.t4map.report --check         MAP.md против пересборки из таблиц (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.report --claims-check  числа текста — из таблиц; p-значений для выбора нет (только чтение)
  python3 -W ignore -m models_v2.gl3v.t4map.report --write         записать MAP.md (единственная запись этого модуля)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

from ..common.data import ROOT
from . import inputs as In, regime as Rg, tables as Tb
from .doc import Doc, free_numbers, strip_marked, tokens
from .frames import NAMES

OUT = ROOT / "docs/otchety/gl3v/T4/MAP"
CSV = {"tick": "MAP_TICK.csv", "year": "MAP_YEAR.csv", "cell": "MAP_CELL.csv", "regime": "MAP_REGIME.csv", "shock": "MAP_SHOCK.csv"}
BEST = Tb.BEST
ALL = (*NAMES, BEST)


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def inputs_sha() -> str:
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(In.INPUTS.items())).encode()).hexdigest()[:16]


def load(out: Path = OUT) -> dict:
    return {k: pd.read_csv(out / n) for k, n in CSV.items()}


def md(d: Doc, head: list, rows: list) -> None:
    d.add("| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|", *["| " + " | ".join(r) + " |" for r in rows], "")


def sel(df: pd.DataFrame, h: int, **kw) -> pd.DataFrame:
    m = df["h"] == h
    for k, v in kw.items():
        m &= df[k] == v
    return df[m]


def sec_total(d: Doc, T: dict, h: int) -> None:
    s, tk, yr = sel(T["shock"], h), sel(T["tick"], h), sel(T["year"], h)
    rows = []
    for S in NAMES:
        g = lambda w, c: float(s[(s["S"] == S) & (s["window"] == w)][c].iloc[0])  # noqa: E731
        sh = "MAP_SHOCK.csv: "
        rows.append([S, d.n(g("main", "L_F"), sh + "L_F", "{:.5f}"), d.n(g("main", "L_S"), sh + "L_S", "{:.5f}"), d.n(g("main", "delta_pct"), sh + "delta_pct"),
                     d.n(g("dev", "delta_pct"), sh + "delta_pct"), d.n(g("a", "delta_pct"), sh + "delta_pct"), d.n(g("b", "delta_pct"), sh + "delta_pct"),
                     d.n(int(((tk["S"] == S) & (tk["delta_ticker_pct"] > 0)).sum()), "MAP_TICK.csv: delta_ticker_pct", "{:d}"),
                     d.n(int(((yr["S"] == S) & (yr["delta_year_pct"] > 0)).sum()), "MAP_YEAR.csv: delta_year_pct", "{:d}")])
    d.add(f"### h{h}: общий Δ гибрида против каждого соперника", "")
    md(d, ["S", "М17 гибрида, вне шока", "М17 S, вне шока", "Δ вне шока, %", "Δ с шоком, %", "Δ (а), %", "Δ (б), %", "бумаг, где S лучше (из 17)", "лет, где S лучше (из 5)"], rows)


def sec_lose(d: Doc, T: dict, h: int) -> None:
    tk = sel(T["tick"], h)
    tot = tk[tk["S"].isin(NAMES)].groupby("S")["total_delta_pct"].first()
    top = str(tot.idxmax())
    d.add(f"**h{h}: где гибрид теряет.** Сильнейший самостоятельный по общему Δ вне шока — {top} ({d.n(tot.max(), 'MAP_TICK.csv: total_delta_pct')} %); "
          f"Δ > 0 — соперник лучше гибрида.", "")
    bt = float(tk[tk["S"] == BEST]["total_delta_pct"].iloc[0])
    bc = float(sel(T["cell"], h, S=BEST)["contrib_pct"].sum())
    d.add(f"- Потолок выбора: лучший из пяти на каждую бумагу дал бы Δ {d.n(bt, 'MAP_TICK.csv: total_delta_pct')} %, на каждую клетку бумага × год — {d.n(bc, 'MAP_CELL.csv: contrib_pct')} % "
          "(не модель: выбор по тем же данным).")
    a = tk[(tk["S"] == top) & (tk["delta_ticker_pct"] > 0)].sort_values("contrib_pct", ascending=False)
    d.add(f"- Бумаги, где {top} лучше гибрида: " + (", ".join(f"{r.ticker} ({d.n(r.delta_ticker_pct, 'MAP_TICK.csv: delta_ticker_pct')} %)" for r in a.itertuples()) or "нет") + ".")
    b = tk[(tk["S"] == BEST) & (tk["delta_ticker_pct"] > 0)].sort_values("contrib_pct", ascending=False)
    d.add(f"- Бумаги, где лучший из пяти в клетке (потолок) лучше гибрида: {d.n(len(b), 'MAP_TICK.csv: delta_ticker_pct', '{:d}')} из 17 — "
          + ", ".join(f"{r.ticker} ({r.best}, {d.n(r.delta_ticker_pct, 'MAP_TICK.csv: delta_ticker_pct')} %, вклад {d.n(r.contrib_pct, 'MAP_TICK.csv: contrib_pct')} п.п.)" for r in b.itertuples()) + ".")
    ce = sel(T["cell"], h, S=BEST)
    d.add(f"- Клеток бумага × год, где лучший в клетке лучше гибрида: {d.n(int((ce['delta_cell_pct'] > 0).sum()), 'MAP_CELL.csv: delta_cell_pct', '{:d}')} из {d.n(len(ce), 'MAP_CELL.csv: delta_cell_pct', '{:d}')}.")
    yb = sel(T["year"], h)
    yy = yb[(yb["S"].isin(NAMES)) & (yb["delta_year_pct"] > 0)].sort_values("delta_year_pct", ascending=False)
    d.add("- Годы (t⁺), где соперник лучше гибрида: " + ("; ".join(f"{r.year} — {r.S} ({d.n(r.delta_year_pct, 'MAP_YEAR.csv: delta_year_pct')} %)" for r in yy.itertuples()) or "нет") + ".")
    rg = sel(T["regime"], h)
    rr = rg[(rg["S"].isin(NAMES)) & (rg["delta_pool_pct"] > 0)].sort_values("delta_pool_pct", ascending=False).head(6)
    d.add("- Режимы, где соперник лучше гибрида (первые шесть по Δ): " + ("; ".join(f"{r.label} — {r.S} ({d.n(r.delta_pool_pct, 'MAP_REGIME.csv: delta_pool_pct')} %, доля строк {d.n(100 * r.share_rows, 'MAP_REGIME.csv: share_rows', '{:.1f}')} %)" for r in rr.itertuples()) or "нет") + ".", "")


def sec_tick(d: Doc, T: dict, h: int) -> None:
    tk, rows = sel(T["tick"], h), []
    for t in sorted(tk["ticker"].unique()):
        r = [t]
        for S in ALL:
            r.append(d.n(float(tk[(tk["ticker"] == t) & (tk["S"] == S)]["delta_ticker_pct"].iloc[0]), "MAP_TICK.csv: delta_ticker_pct"))
        b = tk[(tk["ticker"] == t) & (tk["S"] == BEST)].iloc[0]
        rows.append(r + [str(b["best"]), d.n(float(b["contrib_pct"]), "MAP_TICK.csv: contrib_pct")])
    d.add(f"### h{h}: по бумагам, Δ бумаги в % (положительное — соперник лучше)", "")
    md(d, ["бумага", *NAMES, "лучший в клетке", "кто лучший", "вклад лучшего в Δ, п.п."], rows)


def sec_year(d: Doc, T: dict, h: int) -> None:
    yr, rows = sel(T["year"], h), []
    for y in sorted(yr["year"].unique()):
        rows.append([str(int(y))] + [d.n(float(yr[(yr["year"] == y) & (yr["S"] == S)]["delta_year_pct"].iloc[0]), "MAP_YEAR.csv: delta_year_pct") for S in ALL])
    d.add(f"### h{h}: по годам t⁺, Δ года (М17 года) в %", "")
    md(d, ["год", *NAMES, "лучший в клетке"], rows)


def sec_cells(d: Doc, T: dict, h: int) -> None:
    ce = sel(T["cell"], h, S=BEST).sort_values("contrib_pct", ascending=False).head(10)
    rows = [[r.ticker, str(int(r.year)), d.n(r.n_rows, "MAP_CELL.csv: n_rows", "{:d}"), d.n(r.delta_cell_pct, "MAP_CELL.csv: delta_cell_pct"), str(r.best), d.n(r.contrib_pct, "MAP_CELL.csv: contrib_pct")] for r in ce.itertuples()]
    d.add(f"### h{h}: десять клеток бумага × год с наибольшим вкладом в потерю против лучшего в клетке", "")
    md(d, ["бумага", "год t⁺", "строк", "Δ клетки, %", "кто лучший", "вклад, п.п."], rows)


def sec_regime(d: Doc, T: dict, h: int) -> None:
    rg, rows = sel(T["regime"], h), []
    for v in Rg.VARS:
        for k, lab in enumerate(Rg.LABELS[v]):
            g = rg[(rg["var"] == v) & (rg["class"] == k)]
            rows.append([f"{v}: {lab}", d.n(100 * float(g["share_rows"].iloc[0]), "MAP_REGIME.csv: share_rows", "{:.1f}")] +
                        [d.n(float(g[g["S"] == S]["delta_pool_pct"].iloc[0]), "MAP_REGIME.csv: delta_pool_pct") for S in ALL])
    d.add(f"### h{h}: по режимам PIT, Δ класса (пул строк класса) в %", "")
    md(d, ["режим", "доля строк, %", *NAMES, "лучший в клетке"], rows)


def sec_shock(d: Doc, T: dict, h: int) -> None:
    s, rows = sel(T["shock"], h), []
    for w in ("dev", "main", "a", "b", "shock"):
        g = s[s["window"] == w]
        rows.append([str(g["label"].iloc[0]), d.n(int(g["n_dates_excluded"].iloc[0]), "MAP_SHOCK.csv: n_dates_excluded", "{:d}"), d.n(int(g["n_rows_in"].iloc[0]), "MAP_SHOCK.csv: n_rows_in", "{:d}")] +
                    [d.n(float(g[g["S"] == S]["delta_pct"].iloc[0]), "MAP_SHOCK.csv: delta_pct") for S in NAMES])
    d.add(f"### h{h}: чувствительность к окну шока, общий Δ в %", "")
    md(d, ["окно", "дат исключено (у «только шок» — дат в окне)", "строк в окне", *NAMES], rows)


def build(T: dict) -> Doc:
    d = Doc()
    n_rows = {k: len(v) for k, v in T.items()}
    tot = sum(n_rows.values())
    d.add("# MAP — карта ошибок гибрида h5 и h22 на dev вне шоков (Р11-MAP, Ж-325)", "",
          f"Статус: **разработка, dev (t⁺ ≤ 2021-12-31), после аудита R12; числа — потолок** (выбор только по dev, окно 2022–2025 не использовано, Ж-325 п. 2). Описание, не отбор: "
          f"гипотез и p-значений нет, в реестр ничего не записано. Код t4map: {d.lit(code_sha(), 'models_v2/gl3v/t4map/*.py: sha256')}; хэш входов: {d.lit(inputs_sha(), 'inputs.py: INPUTS')}.", "",
          "## 0. Определения",
          "- Гибрид F: h5 — F5c (`T4C9H5.F`), h22 — HS22 (`T4C9H22.F`), ряды манифеста R12. Соперники: HAR-J, XGBoost, LightGBM (точные версии R12), HAR-C (h5 — версия R12; h22 — `T1c9.HARC22` с КЛ1 по закрытым парам), GRU (справочный ряд КЛ1, не версия R12).",
          "- L = М17: среднее по 17 бумагам среднего QLIKE бумаги; Δ(S) = (L_F − L_S)/L_F в процентах; **Δ > 0 — соперник лучше гибрида (гибрид теряет)**. Зёрна усредняются в потерях.",
          "- Вклад клетки в Δ аддитивен: Σ вкладов бумаг = Σ вкладов годов = Σ вкладов классов режима = Δ (тождество проверяет `run --identity-check`).",
          "- «Лучший в клетке» — минимум потери среди пяти соперников в клетке таблицы; это потолок (выбран по тем же данным), не модель.",
          "- Год — год даты цели t⁺. Режимы дня d используют данные не позже d: σ, доля скачков — терциль по строго прошлому бумаги (не меньше "
          f"{d.n(Rg.MIN_PAST, 'regime.py: MIN_PAST', '{:d}')} прошлых значений); всплеск — RV дня d выше удвоенного среднего за 22 строки; рынок — доля прошлых дат с меньшим средним ln C22 (терцили 1/3 и 2/3).",
          "- Шок: даты прогноза d ∈ 2020-02-01…2020-04-30 исключены из основной карты (изученный период, историческая стресс-проверка, не отложенная выборка). Чувствительности: (а) исключение по t⁺ в том же окне; (б) дополнительно без 2018-04 и 2021-12 по d.", "",
          "## 1. Коротко", "")
    for h in (5, 22):
        sec_total(d, T, h)
        sec_lose(d, T, h)
    d.add("## 2. По бумагам", "")
    for h in (5, 22):
        sec_tick(d, T, h)
    d.add("## 3. По годам", "")
    for h in (5, 22):
        sec_year(d, T, h)
    d.add("## 4. Бумага × год", "")
    for h in (5, 22):
        sec_cells(d, T, h)
    d.add("## 5. Режимы", "")
    for h in (5, 22):
        sec_regime(d, T, h)
    d.add("## 6. Шок 2020", "")
    for h in (5, 22):
        sec_shock(d, T, h)
    d.add("## 7. Оговорки",
          "- Все числа — потолок разработки: прогнозы известны, выбор слоёв делался на dev. Карта указывает места потерь, не доказывает их закономерность (p-значений нет).",
          "- Лучший в клетке не реализуем: его выбор использует факт; чем мельче клетка, тем он оптимистичнее.",
          "- Клетки бумага × год малы (порядка одного года торговых дней), соседние даты перекрываются горизонтом; различия в одной клетке — наблюдение, не результат.",
          "- GRU — справочный ряд, не версия R12; HAR-C h22 пересчитан из ряда цикла 9 с КЛ1 по закрытым парам без обучения (отступление от задания: сохранённого ряда с КЛ1 в манифесте нет; сверка М17 dev с `harc_dev.csv` сошлась).",
          "- Режимы jsh3 и mk3 объявлены этим листом (в c13 их нет): терцили по строго прошлому; sig3, spike, mk_pct и jsh22 сверены с c13 на трёх датах и по всем строкам dev (тест `test_gl3v_t4map_regime.py`).",
          "- «Лучший в клетке» введён сверх задания как потолок. Мутации тестов подложены подменой функций в процессе теста, не в отдельной копии дерева; автор кода и тестов один — нужна независимая проверка.",
          "- Таблицы режимов считают пул строк класса, не М17 класса: у класса может не быть строк у части бумаг.", "",
          "## 8. Источники и просмотры",
          "- Таблицы: `MAP_TICK.csv`, `MAP_YEAR.csv`, `MAP_CELL.csv`, `MAP_REGIME.csv`, `MAP_SHOCK.csv`; у каждого числа в таблицах выше источник — файл и столбец, указанные в коде `report.py` (`Doc.n`).",
          f"- Число просмотренных срезов (строк таблиц h × соперник × клетка): {d.n(tot, 'MAP_*.csv: число строк', '{:d}')}; из них бумага × год — {d.n(n_rows['cell'], 'MAP_CELL.csv: число строк', '{:d}')}, "
          f"режимы — {d.n(n_rows['regime'], 'MAP_REGIME.csv: число строк', '{:d}')}, бумаги — {d.n(n_rows['tick'], 'MAP_TICK.csv: число строк', '{:d}')}, годы — {d.n(n_rows['year'], 'MAP_YEAR.csv: число строк', '{:d}')}, "
          f"шок — {d.n(n_rows['shock'], 'MAP_SHOCK.csv: число строк', '{:d}')}.")
    return d


def check_claims(d: Doc, T: dict, report_text: str | None = None) -> list:
    """Замечания: свободные числа в тексте, p-столбцы в таблицах, нет названного числа срезов, числа сопроводительного файла вне отчёта."""
    bad = [f"число вписано руками: {x}" for x in free_numbers(strip_marked(d.marked))]
    for k, df in T.items():
        bad += [f"{CSV[k]}: столбец p-значения {c}" for c in df.columns if c == "p" or c.startswith("p_") or "pval" in c]
    if "просмотренных срезов" not in d.text:
        bad.append("не названо число просмотренных срезов")
    if report_text is not None:
        bad += [f"REPORT.md: число {x} не из MAP.md" for x in sorted(tokens(report_text) - tokens(d.text))]
    return bad


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--check", "--claims-check", "--write"):
        print(__doc__)
        return 2
    T = load()
    d = build(T)
    p = OUT / "MAP.md"
    if argv[0] == "--write":
        p.write_text(d.text, encoding="utf-8")
        print(f"записано MAP.md: {len(d.text.splitlines())} строк")
        return 0
    if argv[0] == "--check":
        if not p.exists() or p.read_text(encoding="utf-8") != d.text:
            print("ОТКАЗ: MAP.md не совпадает с пересборкой из таблиц")
            return 1
        print("MAP.md совпадает с пересборкой; файлов записано 0")
        return 0
    rp = OUT / "REPORT.md"
    bad = check_claims(d, T, rp.read_text(encoding="utf-8") if rp.exists() else None)
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print("числа в тексте: все из таблиц; p для выбора: нет")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
