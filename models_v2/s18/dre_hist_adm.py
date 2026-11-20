"""DRe (Ж-301 п. 1; раздел H): раздел отчёта «какие проверки допуска фактически выполнены для DRe» — только чтение файлов `W15/DR/{ADMIT.json, GATES.md, GATES_T.md, CARD.md, REG.json}`, `W15/VERIFY_DR_BD_SV.md`, `W15/VERIFY_STATUS.csv`
и `W15_MAIN/BOUND/YEARS.csv`. Числа — из ADMIT.json и этих файлов; цитаты — дословные строки. Статистику и допуск DR1 на DRe не переносит.
Публичное API: `FILES` — читаемые файлы (относительно корня); `section(root) -> list[str]` — строки markdown (отказ, если ожидаемая строка файла не найдена)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

W = "docs/otchety/harj_struct/W15"
FILES = tuple("%s/%s" % (W, f) for f in ("DR/ADMIT.json", "DR/GATES.md", "DR/GATES_T.md", "DR/CARD.md", "DR/REG.json", "VERIFY_DR_BD_SV.md", "VERIFY_STATUS.csv", "W15_MAIN.csv", "W15_BOUND.csv", "W15_YEARS.csv"))
DRE = "W15-DRe"


def f(x, d: int = 3) -> str:
    return ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


def _find(text: str, pat: str, what: str) -> str:
    m = re.search(pat, text, re.S)
    if not m:
        raise SystemExit("раздел допуска DRe: в %s не найдено %r" % (what, pat))
    return m.group(0).strip()


def _rows(root: Path, name: str, col: str) -> pd.DataFrame:
    d = pd.read_csv(root / W / name, comment="#")
    return d[d[col] == DRE]


def _admit(a: dict) -> list:
    r, n, s = a["result"], a["result"]["null_wdre"], a["seeds"]
    u, e = r["eff_wdre"], r["effe_wdre"]
    return [
        "**Допуск `wdr_chk --admit` (%s; admitted = %s; fail = %s; только чтение = %s; один запуск, seeds нуля %d…%d, эффекта по u %d…%d, по E/RV %d…%d).** "
        "Обязательные условия допуска (A-B8, A-B8w, A-NZ, A-SH, A-F) относятся к процедуре W15-DR1; для DRe та же процедура прогонялась на тех же мирах, и её числа записаны как диагностика (не условия):" % (
            a["time_local"], a["admitted"], a["fail"] or "пусто", a["read_only"], s["null"][0], s["null"][1], s["eff"][0], s["eff"][1], s["effe"][0], s["effe"][1]),
        "- мир без эффекта, %d реализаций: средняя цена DRe к W9 на активных датах вне маски — по первым 5 реализациям %s %%, по всем %d — %s %% (sd %s); групп по 5 с ценой > 0,50 %% — %d из %d, диапазон групп [%s; %s] %%." % (
            n["n_all"], f(n["b8"]), n["n_all"], f(n["mean_all"]), f(n["sd"]), n["groups_over"], n["groups"], f(n["group_min"]), f(n["group_max"])),
        "- мир эффекта по u (DR1 = (D − E_перест[D])/RV), 20 реализаций: у DRe доля оракула %s, R²_shape %s, к W9 %s %% — вход DRe мир не содержит (контроль различает механизмы); у DR1 в том же мире доля %s." % (
            f(u["share_oracle"]), f(u["r2_shape"]), f(u["vs_W9_pct"]), f(r["eff_wdr1"]["share_oracle"])),
        "- мир эффекта по E/RV (вход DRe), 10 реализаций: у DRe доля оракула %s, R²_shape %s (min %s), к W9 %s %%; у DRr %s, у DR1 %s." % (
            f(e["share_oracle"]), f(e["r2_shape"]), f(e["r2_shape_min"]), f(e["vs_W9_pct"]), f(r["effe_wdrr"]["share_oracle"]), f(r["effe_wdr1"]["share_oracle"])),
        "- проверка `_pre` внутри допуска (inputs, store, reg, nest, level, pit, scan): fail = %s; по плану (CARD разд. 8) DRr и DRe проходят ту же процедуру с другим x." % (a["fail"] or "пусто"),
    ]


def section(root: Path) -> list:
    root = Path(root)
    a = json.loads((root / W / "DR/ADMIT.json").read_text(encoding="utf-8"))
    gates, gt = (root / W / "DR/GATES.md").read_text(encoding="utf-8"), (root / W / "DR/GATES_T.md").read_text(encoding="utf-8")
    card, ver = (root / W / "DR/CARD.md").read_text(encoding="utf-8"), (root / W / "VERIFY_DR_BD_SV.md").read_text(encoding="utf-8")
    reg = json.loads((root / W / "DR/REG.json").read_text(encoding="utf-8"))
    rg = [x for x in reg["rows"] if x["id"] == DRE]
    vs = pd.read_csv(root / W / "VERIFY_STATUS.csv", comment="#")
    vs = vs[vs["team"] == "DR"].iloc[-1]
    smoke = _find(gates, r"Контроли в мире u:.*?(?=\sЗакрыт)", "GATES.md G8").rstrip(".")
    pre = _find(gates, r"nest — пустой пул.*?\(3 ряда\)", "GATES.md G7") + "; … pit — … " + _find(gates, r"«закрыто \+ 1» отказан у 3 рядов", "GATES.md G7")
    adm = _find(card, r"Проверяется процедура W15-DR1;.*?\(вложение, level, pit\)\.", "CARD.md разд. 8")
    vrow = _find(ver, r"\| W15-DRe \|[^\n]*", "VERIFY_DR_BD_SV.md")
    vadd = _find(ver, r"Добавили 3, 4 или 5 п\.п\.[^\n]*", "VERIFY_DR_BD_SV.md")
    mn, bd, yr = _rows(root, "W15_MAIN.csv", "series"), _rows(root, "W15_BOUND.csv", "series"), _rows(root, "W15_YEARS.csv", "series")
    mc = _rows(root, "W15_MAIN.csv", "base")
    out = ["Источники читаются как есть, ничего не пересчитывается; sha256 файлов — в шапке. Статистика и допуск основной строки 01 (DR1) на DRe **не переносятся**.", "", "### Выполнено на DRe", ""]
    out += _admit(a)
    out += ["- проверки `--pre` до допуска (`GATES.md` G7, 19.11, три ряда, разработка): «%s»." % pre,
            "- разработка (не допуск, seeds разработки; `GATES.md` G8, `--smoke`): «%s»." % smoke,
            "- независимая проверка (не автор, не тестировщик): ряд воспроизведён из входов — `%s`; общий вердикт команды DR (`VERIFY_STATUS.csv`): «%s» — %s" % (vrow, vs["verdict"], vs["note"]),
            "- рядом с проверкой: «%s»" % vadd, "", "### Только для DR1 (на DRe не переносится)", "",
            "- Пороги допуска A-B8 ≤ 0,50 %%, A-B8w ≤ 0,50 %%, A-NZ ≥ 0,40 (мир u), A-SH ≥ 0,50 и ≥ 0,25: проверялись для W15-DR1 (`%s`)." % adm,
            "- Основная строка 01 в оценке W15: DR1 против W9-U1n и против DRr (6а, `H-DR:U1n`, `H-DR:ctl`), SPA, Холм, вердикт и границы к порогам 3/4/5 п.п. — только для DR1.",
            "- Тесты тестировщика (`GATES_T.md`) выписаны для процедуры DR; упоминаний DRe в `GATES_T.md`: %d." % gt.count("DRe"), "", "### Для DRe не делалось", "",
            "- DRe не зарегистрирован как кандидат: роль в REG — `%s` («%s»); статус по REG: «%s»." % (rg[0]["role"], rg[0]["name"], rg[0]["status"]),
            "- Строк с DRe как оцениваемым рядом в `W15_MAIN.csv`: %d (6а: %d), в `W15_BOUND.csv`: %d, в `W15_YEARS.csv`: %d; DRe встречается только как база в строке 6б «DR1 против DRe» (строк: %d)." % (
                len(mn), int((mn["block"] == "6а").sum()), len(bd), len(yr), len(mc)),
            "- Не считались для DRe: SPA / StepM, Холм в семействе гипотез волны, добавка к бустингам и одновременная нижняя граница (`W15_BOUND`), вердикт «подтверждено / номинально»; исторический статус DRe — контроль, выбранный для дальнейшей проверки после просмотра результатов (Ж-301 п. 2).",
            "- Порог A-NZ допуска для DRe не применялся и в мире u не выполняется по построению (доля оракула %s < 0,40, см. выше)." % f(a["result"]["eff_wdre"]["share_oracle"]), ""]
    return out
