"""Рисунки 3.1–3.9 из рядов снимка TAB3 (Р4-FIG): `python3 -W ignore -m models_v2.gl3v.fig4.build --write | --check`.

`--write` читает снимок TAB3 (после проверки sha его входов), `TAB_ITOG_*`, `ISHODNYE.csv` и пишет в `docs/otchety/gl3v/FIG/`:
`FIG_ITOG_<н>.csv` и `.png`, `FIG_ITOG_REESTR.md`, `FIG_UTVERZHDENIYA.md`. `--check` пересобирает всё по снимку и сверяет побайтно
(PNG — по sha CSV в метаданных), проверяет равенство чисел рисунков ячейкам таблиц; ничего не пишет. Иной аргумент — отказ (rc 2).
После нового `tab3 --write` (цикл 4) нужен новый `--write`: до него `--check` красный по имени файла.
"""
from __future__ import annotations

import hashlib
import sys

from ..fig import spec as old_spec
from ..fig.build import png_description
from . import claims, data, orig, plot, spec, src, tie

TABLES = ("3.1", "3.2", "3.2_HJX", "3.5", "3.6")  # 3.2_HJX — сильнейшая (точная) HAR-J по годам для рисунков 3.7–3.9 (R14, Ж-332)
REESTR, UTV = "FIG_ITOG_REESTR.md", "FIG_UTVERZHDENIYA.md"


def _tag(csv_text: str) -> str:
    return "sha256:" + hashlib.sha256(csv_text.encode("utf-8")).hexdigest()[:16]


def rows_all(tab_dir=None) -> tuple:
    """(строки по рисункам, таблицы-входы): ряды — только по снимку TAB3; живой FIX не читается."""
    snap = src.snapshot()
    tabs = {t: src.tab_rows(t, tab_dir) for t in TABLES}
    ctx = data.Ctx(tabs, orig.load(), src.series(snap), src.print_year())
    return {f.num: data.build(f, ctx) for f in spec.FIGS}, tabs


def _inputs() -> list:
    paths = [spec.SNAPSHOT, spec.ISHODNYE, spec.M17_YEAR] + [spec.TAB / f"TAB_ITOG_{t}.csv" for t in TABLES]
    return [f"- `{p.relative_to(spec.ROOT)}` `{src.sha(p)[:12]}`" for p in paths]


def reestr(rows_by_fig: dict, texts: dict) -> str:
    L = ["# FIG_ITOG_REESTR — рисунки 3.1–3.9 (Р4-FIG, `python3 -W ignore -m models_v2.gl3v.fig4.build --write | --check`)", "",
         "Генерируется; руками не править. Рисунки и таблицы строятся из одних рядов: снимок `TAB/TAB3_SNAPSHOT.json`; числа CSV рисунка "
         "равны ячейкам `TAB_ITOG_*` (проверяется `--check` и тестами). Три панели PNG: первоначальная (числа скриптов диссертации, "
         "`DISS/ISHODNYE.csv`), воспроизведённая (сохранённые прогнозы), итоговая (снимок TAB3). Рисунки 3.4–3.6 — плоские столбцы вместо "
         "3D оригинала (читаемость трёх панелей; числа те же). Гибрид — канал блока `hybrid` манифеста FIX R8 (HH½ h1, P5½ h5, M22 h22, (114)), принятая ступень; резерва по (47) нет. "
         "3.7–3.9 — та же версия гибрида, что в табл. 3.6 (проверка `tie`).", "", "Входы (sha256 байтов):"] + _inputs() + [""]
    L += ["| № | Подпись | Период | Модели | Агрегация | Версия гибрида | CSV | Рисунок | Старый скрипт |", "|---|---|---|---|---|---|---|---|---|"]
    old = {f.num: f.old for f in old_spec.FIGS}
    for f in spec.FIGS:
        rows = rows_by_fig[f.num]
        ms = ", ".join(dict.fromkeys(r["ряд"] for r in rows))
        hv = "; ".join(sorted({r["версия"] for r in rows if r["ряд"] == "Гибрид"})) or "—"
        L.append(f"| {f.num} | {f.title} | {f.period} | {ms} | {f.agg} | {hv} | `{f.stem}.csv` `{_tag(texts[f.stem + '.csv'])[7:19]}` "
                 f"| `{f.stem}.png` | {old[f.num]} |")
    return "\n".join(L) + "\n\n" + f"Скрипт построения: `{spec.SCRIPT}` (модули `fig4/*`).\n"


def files(tab_dir=None) -> tuple:
    """({имя: текст}, строки по рисункам, таблицы)."""
    rows_by_fig, tabs = rows_all(tab_dir)
    out = {f"{f.stem}.csv": data.to_csv(rows_by_fig[f.num]) for f in spec.FIGS}
    out[REESTR] = reestr(rows_by_fig, out)
    out[UTV] = claims.render(claims.evaluate({k: v for k, v in rows_by_fig.items() if k in ("3.7", "3.8", "3.9")}),
                             f"Снимок: `{spec.SNAPSHOT.name}` `{src.sha(spec.SNAPSHOT)[:12]}`.")
    return out, rows_by_fig, tabs


def _put(p, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def write(out=spec.OUT) -> int:
    texts, rows_by_fig, tabs = files()
    bad = tie.problems(spec.FIGS, rows_by_fig, tabs)
    if bad:
        raise src.NoInput("числа рисунков не равны таблицам: " + "; ".join(bad[:3]))  # до записи: красное не пишется
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        _put(out / name, text)
    for f in spec.FIGS:
        plot.draw(f, rows_by_fig[f.num], out / f"{f.stem}.png", _tag(texts[f"{f.stem}.csv"]))
    print(f"записано: {len(spec.FIGS)} рисунков, {len(spec.FIGS)} CSV, {REESTR}, {UTV} в {out}")
    return 0


def problems(out=spec.OUT, tab_dir=None) -> list:
    texts, rows_by_fig, tabs = files(tab_dir)
    bad = [f"расходится с пересборкой по снимку: {n}" for n, t in texts.items()
           if not (out / n).exists() or (out / n).read_text(encoding="utf-8") != t]
    for f in spec.FIGS:
        if png_description(out / f"{f.stem}.png") != _tag(texts[f"{f.stem}.csv"]):
            bad.append(f"{f.stem}.png: нет файла или нарисован не по этому CSV")
    bad += tie.problems(spec.FIGS, {f.num: tie.read_csv(out / f"{f.stem}.csv") for f in spec.FIGS if (out / f"{f.stem}.csv").exists()}
                        if all((out / f"{f.stem}.csv").exists() for f in spec.FIGS) else rows_by_fig, tabs)
    return bad


def check() -> int:
    bad = problems()
    print("\n".join("КРАСНОЕ: " + b for b in bad) if bad else "ОК: CSV, реестр и утверждения равны пересборке по снимку TAB3; числа рисунков = ячейки TAB_ITOG; PNG по CSV")
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: python3 -W ignore -m models_v2.gl3v.fig4.build --write | --check", file=sys.stderr)
        return 2
    try:
        return write() if argv[0] == "--write" else check()
    except src.NoInput as e:
        print("ОТКАЗ:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
