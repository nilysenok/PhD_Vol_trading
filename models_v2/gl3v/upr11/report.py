"""UPR11: отчёт `UPR11.md` — пересборка из `decisions_<CELL>.json` (числа только из файлов решений и двух справочных файлов прежних серий). `--write` пишет (отказ при расхождении с существующим),
`--check` пересобирает и сверяет (только чтение), `--repro-check` проверяет команды воспроизведения."""
from __future__ import annotations

import hashlib
import json
import sys

from . import lad, spec as S

OUT = S.DOCS / "UPR11.md"
FREQ = {1: "раз в год", 2: "раз в 2 года", 3: "раз в 3 года", 9: "один раз на старте"}
AXIS = {"R": "реже переобучение", "W": "без недельной или месячной компоненты", "P": "общие свободные члены (число групп)", "S": "h5 в структуре h1"}
PRIOR = {"HJ1": ("docs/otchety/gl3v/T1/S7/decision.json", "T1S7.h1.E2"), "HJ5": ("docs/otchety/gl3v/UPR8/decisions_HJ5.json", "UPR8.HJ5.P5")}


def cname(cell: str) -> str:
    return f"HAR-J h{S.cell_h(cell)}"


def cx_txt(cx: dict) -> str:
    return f"{cx['params']} парам. ({cx['per_ticker']} своб. чл.), {cx['reest']} переоц., {cx['estimates']} оценок, окно {cx['window']} дн."


def freq_txt(k: int) -> str:
    return FREQ.get(k, f"раз в {k} лет")


def dec_txt(s: dict, d: dict) -> str:
    ch = d["choice"]
    if s["id"] == ch["winner"]:
        return "**принята**"
    t = next((x for x in ch["tried"] if x["id"] == s["id"]), None)
    if s["verdict"]["passed"] and t:
        return f"допущена по dev, отвергнута воротами full: М17 full {t['m17_full']:.4f} > {d['target']}"
    if s["verdict"]["passed"]:
        return "допущена по dev; full не считался (в порядке выбора после принятой)" if ch["winner"] else "допущена по dev"
    return "отклонена: " + "; ".join(s["verdict"]["why"])


def table_cell(cell: str, d: dict) -> list:
    b, bc = d["base"], d["base"]["cx"]
    L = [f"### {cname(cell)} (`{cell}`)", "", f"База `{'T1S5.h1.Z.K1E1' if cell == 'HJ1' else 'T1S7.h5.Z.E2P6'}`: {cx_txt(bc)}, КЛ {b['kl']}, {freq_txt(d['base']['cfg']['k'])}, время {b['wall_sec']:.2f} с (ход dev). М17 dev {b['m17']['dev']:.4f}, full {b['m17']['full']:.4f}, цель {d['target']}.", "",
         "| Ступень | Ось | Изменение | Новая сложность | Время, с | М17 dev до → после | Потеря % (ворота ≤ 3,0) | Справочно: граница 90 % / бумаг / лет / кризис 2020 | Сокращение мер, % (параметры / оценки / переоценки / окно) | Решение |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in d["steps"]:
        k, v, c = s["id"].split(".")[-1], s["vs_base"], s["cuts_pct"]
        what = S.CAND[cell][k][1] if k in S.CAND[cell] else "сочетание: " + ", ".join(s["steps"])
        L.append(f"| {s['id']} | {s['axis']} | {what} | {cx_txt(s['cx'])}, КЛ {s['kl']} | {s['wall_sec']:.2f} | {v['m17_ref']:.4f} → {v['m17_cand']:.4f} | {v['loss_pct']:+.2f} | "
                 f"{v['upper90_pct']:+.2f} / {v['stab']['tickers_ok']}/17 / {v['stab']['years_ok']}/5 / {v['crisis'][next(iter(v['crisis']))]:+.2f} | "
                 f"{c['params']:+.1f} / {c['estimates']:+.1f} / {c['reest']:+.1f} / {c['window']:+.1f} | {dec_txt(s, d)} |")
    L.append("")
    if d["full"]:
        L += ["Ворота (2) — full (2017–2025; просмотр выбранной, порядок проверки задан только dev):", "", "| Ступень | М17 full база → ступень | Потеря % | Цель | Ворота (2) | 2022–2025: М17 база → ступень, потеря %, DM p | Кризис 2022-02…03, % |", "|---|---|---|---|---|---|---|"]
        for t in d["choice"]["tried"]:
            f = d["full"][t["id"]]
            a = f["add"]
            L.append(f"| {t['id']} | {f['m17_ref']:.4f} → {f['m17_cand']:.4f} | {f['loss_pct']:+.2f} | {d['target']} | {'да' if t['ok'] else 'нет'} | {a['m17_ref']:.4f} → {a['m17_cand']:.4f}, {a['loss_pct']:+.2f}, {a['dm_p1']:.3f} | {f['crisis'].get('2022-02…03'):+.2f} |")
        L.append("")
    return L


def axes_txt(cell: str, d: dict) -> list:
    """Заключение по каждой оси из записанных чисел (общие коэффициенты и «h5 в структуре h1» — по применимости)."""
    L = []
    if cell == "HJ1":
        L.append("- общие коэффициенты для всех бумаг: неприменима — наклоны и свободный член уже общие, оценка одна;")
        L.append("- h5 в структуре h1: к h1 не относится;")
    w = d["choice"]["winner"]
    wx = next((s["cx"]["estimates"] for s in d["steps"] if s["id"] == w), None)

    def one(s: dict) -> str:
        t = f"{s['id'].split('.')[-1]}: потеря {s['vs_base']['loss_pct']:+.2f} %, оценок {s['cx']['estimates']}, "
        if not s["verdict"]["passed"]:
            return t + "; ".join(s["verdict"]["why"])
        if s["id"] == w:
            return t + "выбрана"
        return t + "допущена по dev" + (f", не выбрана (оценок больше, чем у выбранной: {wx})" if wx is not None and s["cx"]["estimates"] > wx else "")

    for ax in ("P", "R", "W", "S"):
        ss = [s for s in d["steps"] if s["axis"] == ax]
        if ss:
            L.append(f"- {AXIS[ax]}: " + " | ".join(one(s) for s in ss) + ";")
    return L


def caveats(ds: dict) -> list:
    """Справочные оговорки выбранных ступеней (full, 2022–2025, кризис); решений не меняют."""
    L = []
    for c, d in ds.items():
        w = d["choice"]["winner"]
        if w:
            f = d["full"][w]
            L.append(f"- {cname(c)} `{w}`: на full потеря {f['loss_pct']:+.2f} %, на 2022–2025 {f['add']['loss_pct']:+.2f} % (DM p «ступень лучше» {f['add']['dm_p1']:.3f}), кризис 2022-02…03 {f['crisis'].get('2022-02…03'):+.2f} % — справочно (71), решения не меняют.")
    return L


def prior_row(cell: str) -> str:
    path, sid = PRIOR[cell]
    j = json.loads((S.ROOT / path).read_text())
    if cell == "HJ1":
        s = next(x for x in j["h1"]["steps"] if x["id"] == sid)
        loss, cut = s["r_loss_pct"], f"параметров {s['params']} вместо 5"
    else:
        s = next(x for x in j["steps"] if x["id"] == sid)
        loss, cut = s["vs_base"]["loss_pct"], f"параметров {s['cx']['params']} вместо {j['base_cx']['params']}"
    return f"- {sid}: записанная потеря против базы листа {loss:+.2f} %, {cut}; источник `{path}`."


def build() -> str:
    ds = {c: json.loads(lad.dec_path(c).read_text()) for c in S.CELLS}
    L = ["# UPR11 — упрощение простых версий HAR-J h1 и h5 (Р12-UPR11, Ж-327, толкование (138))", "",
         "Статус: **разработка, выбор на dev (t⁺ ≤ 31.12.2021); full — ворота выбранной ступени**; код и решения: sha в конце. Выбор и счёт на одном dev: числа — потолок (честной половины нет). Точные версии HAR-J не менялись; гибрид сравнивается с ними.", "",
         "## 1. Решения", "", "| Клетка | Решение | Что изменено | Потеря М17 dev, % | М17 full / цель |", "|---|---|---|---|---|"]
    for c, d in ds.items():
        w = d["choice"]["winner"]
        s = next((x for x in d["steps"] if x["id"] == w), None)
        k = w.split(".")[-1] if w else ""
        what = (S.CAND[c][k][1] if k in S.CAND[c] else "сочетание: " + ", ".join(s["steps"])) if s else "—"
        L.append(f"| {cname(c)} | {'принята ' + w if w else 'простая версия сохраняется'} | {what} | " + (f"{s['vs_base']['loss_pct']:+.2f} | {d['full'][w]['m17_cand']:.4f} / {d['target']} |" if s else "— | — |"))
    L += [""] + caveats(ds) + ["", "## 2. Сложность: исходная и новая (Ж-324 п. 11, Ж-327)", "", "| Клетка | Версия | Параметры | Оценки по бумагам (свободные члены бумаги / группы) | Оценки за dev (параметры × переоценки) | Частота переоценки | Переоценок dev / full | Окно признаков, дн. | Время хода dev, с |", "|---|---|---|---|---|---|---|---|---|"]
    for c, d in ds.items():
        w = d["choice"]["winner"]
        s = next((x for x in d["steps"] if x["id"] == w), None)
        b = d["base"]
        L.append(f"| {cname(c)} | исходная (база) | {b['cx']['params']} | {b['cx']['per_ticker']} | {b['cx']['estimates']} | {freq_txt(b['cfg']['k'])} | {b['cx']['reest']} / {b['cx']['reest_full']} | {b['cx']['window']} | {b['wall_sec']:.2f} |")
        if s:
            x = s["cx"]
            L.append(f"| {cname(c)} | новая `{w}` | {x['params']} | {x['per_ticker']} | {x['estimates']} | {freq_txt(s['cfg']['k'])} | {x['reest']} / {x['reest_full']} | {x['window']} | {s['wall_sec']:.2f} |")
        else:
            L.append(f"| {cname(c)} | новая | — (простая версия сохраняется) | — | — | — | — | — | — |")
    L += ["", "## 3. Таблицы по клеткам", ""]
    for c, d in ds.items():
        L += table_cell(c, d)
        L += [f"Заключение по осям ({cname(c)}):", ""] + axes_txt(c, d) + [""]
    L += ["## 4. Ранее посчитанные шаги, формально проходящие ворота нового допуска (не пересчитаны; решение дирижёра)", "",
          "Эти шаги отвергнуты в прежних сериях по прежним порогам и по (138) не повторяются; их записанные числа показывают, что ворота (1) и (3) они проходят. В выбор не входят, full у них не считался.", ""]
    L += [prior_row(c) for c in S.CELLS] + [""]
    n = sum(len(d["steps"]) for d in ds.values())
    L += ["## 5. Реестр и воспроизведение", "", f"Посчитано ступеней и сочетаний: {n}; зарегистрировано (с местами сочетаний): {sum(len(S.ids_of(c)) for c in S.CELLS)}. N по своим строкам (`{S.PFX}.*` в `REESTR.csv`).", "",
          "Команды независимого воспроизведения (из корня копии, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`; ряды выбранной существуют — перезапись запрещена, проверяющий пересчитывает `models_v2.gl3v.upr11.harj.series_of` в чистом каталоге и сверяет побитно):", "",
          "- `python3 -m models_v2.gl3v.upr11.run --dec-check`", "- `python3 -m models_v2.gl3v.upr11.run --choice-check`", "- `python3 -m models_v2.gl3v.upr11.report --check`", "- `python3 -m pytest tests/test_gl3v_upr11_*.py -q`", "",
          f"Запись расчёта: sha кода при регистрации и счёте `{ds['HJ1']['code_sha'][:16]}`, текущий sha кода `{S.code_sha()[:16]}`, sha карточки `{S.card_sha()[:16]}`, sha решений `{sha_dec()[:16]}`.", "",
          "Отступление: после регистрации и счёта правились только `series.py` и `report.py` (печать обоих sha) — проверка `--series-check` читала столбец `tp` через `stat.series.read_frame`, который его не отдаёт (теперь — `pandas.read_parquet`); расчёт, решения и ряды не затронуты, поэтому sha кода при счёте и текущий различаются."]
    return "\n".join(L) + "\n"


def sha_dec() -> str:
    return hashlib.sha256("".join(lad.dec_path(c).read_text() for c in S.CELLS).encode()).hexdigest()


def main(argv: list) -> int:
    if argv == ["--write"]:
        txt = build()
        if OUT.exists() and OUT.read_text() != txt:
            print("UPR11.md уже записан с другим содержимым — перезапись запрещена", file=sys.stderr)
            return 1
        OUT.write_text(txt)
        return 0
    if argv == ["--check"]:
        ok = OUT.exists() and OUT.read_text() == build()
        print("UPR11.md совпадает с пересборкой" if ok else "UPR11.md расходится с пересборкой")
        return 0 if ok else 1
    if argv == ["--repro-check"]:
        txt = OUT.read_text()
        ok = all(x in txt for x in ("--dec-check", "--choice-check", "report --check", "test_gl3v_upr11_"))
        print("команды воспроизведения: ok" if ok else "команд воспроизведения нет")
        return 0 if ok else 1
    print("использование: --write | --check | --repro-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
