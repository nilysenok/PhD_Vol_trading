"""Р9-OTD12: разделы отчёта владельцу выпуска R12 — что изменилось с R11 ((е2), (е3)) и исследования после R11 ((и5): K1X, UPR9, CAL).

(е2) роли и версии: манифесты FIX текущего выпуска и архива предыдущего (`FIX/arhiv/`); (е3) значимость гибрида h22 против HAR-J до и после смены базы (J1b → N1): выход R11 читается из git (`git show`, коммит выпуска R11),
текущий — из `STAT/R11_ZNACH.csv` (модуль `stat.r11_znach` называет выходы так и в R12). Числа и тексты — только из файлов-источников; статус независимой проверки — из реестра вердиктов (последняя строка по объекту).
"""
from __future__ import annotations

import csv
import io
import json
import re

from .r11 import REG
from .r11chk import OUT
from .render import Section
from .src import DASH, P, OtdError, Src, fmt, num
from .t1 import HS, roles
from .znach import ZN_LAST

R11_OUT_COMMIT = "ffc5ed73"  # коммит, в котором выходы выпуска R11 записаны и слиты (R11 заморожен на e7419cd2)
K1X_MD, UPR9_MD, CAL_MD = P + "T4/K1X/ARH_K1X.md", P + "UPR9/UPR9.md", P + "T4/CAL/ARH_CAL.md"
MODELS = ("HAR-J", "XGBoost", "LightGBM")


def prev_manifest(src: Src, h: int, rel: int) -> dict:
    """Манифест FIX предыдущего выпуска (релиз − 1) из архива `FIX/arhiv/`; нет — отказ."""
    for p in sorted((src.root / P / "FIX/arhiv").glob(f"FIX_h{h}_*.json")):
        newer = json.loads(p.read_text(encoding="utf-8")).get("release")
        if isinstance(newer, int) and newer > rel - 1:  # архив более нового выпуска не нужен и входом отчёта не становится (закрытые R12 и ниже не краснеют от новых архивов)
            continue
        d = src.json(str(p.relative_to(src.root)))
        if d.get("release") == rel - 1 and d.get("h", h) == h:
            return d
    raise OtdError(f"нет архива FIX_h{h}_*.json выпуска R{rel - 1}")


def _nums(v: dict) -> tuple:
    n = v.get("numbers") or {}
    return n.get("m17_dev", v.get("m17_dev")), n.get("m17_full", v.get("m17_full_cal"))


def _cell(v: dict | None) -> tuple:
    if v is None:
        return DASH, DASH, DASH
    dev, full = _nums(v)
    return f"{v['series_id' if 'series_id' in v else 'id']} ({v['kl']}{'; ' + v['stage'] if 'stage' in v else ''})", fmt(dev), fmt(full)


def _hyb_roles(fix: dict) -> dict:
    hy = fix.get("hybrid") or {}
    return {"канал выпуска": hy or None, "простая версия гибрида (134)": hy.get("simple")}


def changes(src: Src, rel: int) -> Section:
    """(е2): по каждой модели, горизонту и роли — версия, М17 dev и full в предыдущем и текущем выпуске; Δ full по ряду версии."""
    rows = []
    for h in HS:
        cur, old = src.json(P + f"FIX/FIX_h{h}.json"), prev_manifest(src, h, rel)
        for m in MODELS:
            ro, rc = roles(old, m, h), roles(cur, m, h)
            for lab, key in (("точная", "exact"), ("простая", "simple"), ("рекомендованная", "rec")):
                a, b = ro[key], rc[key]
                if a is None and b is None:
                    continue
                rows.append(_row(m, h, lab, a, b))
        for lab, key in (("канал выпуска", "канал выпуска"), ("простая версия гибрида (134)", "простая версия гибрида (134)")):
            a, b = _hyb_roles(old)[key], _hyb_roles(cur)[key]
            if a is not None or b is not None:
                rows.append(_row("Гибрид", h, lab, a, b))
    note = (f"Выпуск R{rel - 1} — манифесты `FIX/arhiv/` (архив выпуска), R{rel} — `FIX/FIX_h{{1,5,22}}.json`. Роли — манифест: точная (126) — наименьшая М17 dev среди принятых; простая и рекомендованная — по (134) упрощения UPR8 (`UPR8/UPR8.md`); "
            "канал гибрида не менялся, простая версия гибрида — кандидат абляции по правилу (134) (`T4/ABL/ABL_TABLE.csv`). Прочерк в роли — версии с такой ролью в выпуске нет (у HAR-J h22 N1 — точная и рекомендованная, отдельной простой роли нет: ((126), (134))). "
            "М17 dev — шкала О, окно 2017–2021; М17 full — 2017–2025, просмотр; Δ full — по ряду версии с её калибровкой, минус — лучше. Выбор и счёт на одном dev: числа — потолок. Прежние версии сохранены отдельными строками манифестов.")
    return Section(f"(е2) Изменения R{rel - 1} → R{rel}: версии, роли, М17 dev и full до и после",
                   ["Модель", "h", "Роль", f"R{rel - 1}: версия", f"М17 dev R{rel - 1}", f"М17 full R{rel - 1}", f"R{rel}: версия", f"М17 dev R{rel}", f"М17 full R{rel}", "Δ full, % (минус — лучше)", "Версия"],
                   rows, key=2, tag="(е2)", note=note)


def _row(m: str, h: int, lab: str, a: dict | None, b: dict | None) -> list:
    ca, cb = _cell(a), _cell(b)
    ida = None if a is None else a.get("series_id", a.get("id"))
    idb = None if b is None else b.get("series_id", b.get("id"))
    d = DASH
    if a is not None and b is not None and _nums(a)[1] is not None and _nums(b)[1] is not None:
        d = fmt((float(_nums(b)[1]) / float(_nums(a)[1]) - 1) * 100, 2)
    state = "не менялась" if ida == idb else ("сменилась" if a is not None and b is not None else ("новая" if a is None else "снята"))
    return [m, str(h), lab, *ca, *cb, d, state]


# ---------------------------------------------------------------- (е3) значимость HAR-J h22: J1b → N1

def _zrows(text: str) -> list:
    return list(csv.DictReader(io.StringIO(text)))


def _pick(rows: list, h: int, fam: str, hyp: str, what: str) -> dict:
    got = [r for r in rows if r["Окно"] == "full" and r["h"] == str(h) and r["Семейство"].startswith(fam) and r["Гипотеза"] == hyp and r["База"].startswith("HAR-J:")]
    if len(got) != 1:
        raise OtdError(f"{what}: строк {len(got)} (h={h}, {fam}, {hyp})")
    return got[0]


def znach_harj22(src: Src, rel: int) -> Section:
    old = _zrows(src.git_text(R11_OUT_COMMIT, P + f"STAT/R{ZN_LAST}_ZNACH.csv"))
    cur = src.csv(P + f"STAT/R{ZN_LAST}_ZNACH.csv")
    out = []
    for fam, hyp in (("точная", "H1.4"), ("рекомендованная простая", "H1.4r")):
        a, b = _pick(old, 22, fam, hyp, f"R{ZN_LAST}_ZNACH (git {R11_OUT_COMMIT})"), _pick(cur, 22, fam, hyp, f"R{ZN_LAST}_ZNACH")
        for win, cols in (("full", ("М17 базы", "Δ, % (плюс — гибрид лучше)", "p (односторонний)", "p Холма", "p бутстрапа с Холмом", "Статус")),
                          ("2022–2025", ("М17 базы, 2022–2025", "Δ, %, 2022–2025", "p, 2022–2025", "p Холма, 2022–2025", "p бутстрапа с Холмом, 2022–2025", "Статус, 2022–2025"))):
            for c in cols:
                if c not in a or c not in b:
                    raise OtdError(f"R{ZN_LAST}_ZNACH.csv: нет столбца {c}")
            out.append([win, fam, a["База"], b["База"], *[f"{a[c]} → {b[c]}" for c in cols]])
    note = (f"Гибрид h22 теперь сравнивается с `UPR8.HJ22.N1` (точная HAR-J по (126)), а не с `T1c10.J1b`: база в строке «H1.4» сменилась вместе с ролью. «До» — выход R{rel - 1} из коммита {R11_OUT_COMMIT} (`git show`, `STAT/R{ZN_LAST}_ZNACH.csv`), «после» — текущий `STAT/R{ZN_LAST}_ZNACH.csv`. "
            "Δ — плюс: гибрид лучше базы; p — односторонний DM, Холм — по семейству. Канал гибрида (`T4C9H22.F`) и его числа не менялись, меняется только база; как изменились М17 базы, Δ, p и статус — в столбцах «до → после» (значимость — не по знаку Δ, а по p Холма и p бутстрапа). "
            "Окно 2022–2025 — вне окна выбора (127), не отложенная выборка.")
    return Section(f"(е3) Значимость гибрида h22 против HAR-J: база J1b → N1 (R{rel - 1} → R{rel}), гибрид h22 теперь сравнивается с N1, а не с J1b",
                   ["Окно", "Семейство", f"База R{rel - 1}", f"База R{rel}", "М17 базы, до → после", "Δ, %, до → после", "p, до → после", "p Холма, до → после", "p бутстрапа с Холмом, до → после", "Статус, до → после"],
                   out, key=1, tag="(е3)", note=note)


# ---------------------------------------------------------------- (и5) исследования после R11

def ru(s) -> str:
    """Десятичная точка между цифрами → запятая; даты (31.12.2021) и версии не затрагиваются."""
    return re.sub(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])", r"\1,\2", str(s))


def _status(text: str, what: str) -> str:
    for ln in text.split("\n"):
        if ln.startswith("Статус:"):
            return ru(ln[len("Статус:"):].replace("**", "").strip())
    raise OtdError(f"{what}: нет строки «Статус:»")


def _points(text: str, what: str) -> list:
    """Пункты раздела «## 0. Коротко»: строки «- …» или «<n>. …» до следующего заголовка."""
    lines = text.split("\n")
    i = next((k for k, ln in enumerate(lines) if ln.startswith("## 0.")), None)
    if i is None:
        raise OtdError(f"{what}: нет раздела «## 0.»")
    out = []
    for ln in lines[i + 1:]:
        if ln.startswith("## "):
            break
        m = re.match(r"^(?:- |\d+\. )(.+)$", ln)
        if m:
            out.append(ru(m.group(1).replace("**", "").strip()))
    if not out:
        raise OtdError(f"{what}: в разделе «## 0.» нет пунктов")
    return out


def _upr9_cells(text: str) -> list:
    lines = text.split("\n")
    i = next((k for k, ln in enumerate(lines) if ln.startswith("## 1.")), None)
    if i is None:
        raise OtdError("UPR9.md: нет раздела «## 1.»")
    tab = []
    for ln in lines[i + 1:]:
        if ln.startswith("## "):
            break
        if ln.startswith("|"):
            tab.append([c.strip() for c in ln.strip().strip("|").split("|")])
    if len(tab) < 3 or any(len(r) != len(tab[0]) for r in tab):
        raise OtdError("UPR9.md: таблица «Решения по клеткам» не разбирается")
    return tab[2:]


def _verdicts(src: Src) -> str:
    rows = src.csv_part(REG, lambda r: bool(re.match(r"(T4)?(K1X|CAL)\b|UPR9", (r.get("объект") or "").strip())) or (r.get("примечание") or "").startswith(("VERIFY_K1X", "VERIFY_CAL", "VERIFY_UPR9")), "K1X, UPR9, CAL")
    if not rows:
        return "ждёт независимой проверки: строк в реестре вердиктов нет"
    last = {}
    for r in rows:
        last[(r.get("объект") or "").strip()] = (r.get("вердикт") or "").strip()
    ok = sum(1 for v in last.values() if v == "воспроизведено")
    return f"объектов в реестре: {len(last)}; воспроизведено: {ok}; иной вердикт: {len(last) - ok}"


def after(src: Src, rel: int) -> list:
    k1x, upr9, cal = src.text(K1X_MD), src.text(UPR9_MD), src.text(CAL_MD)
    rows = [["K1X — потолок ниже MDE", "Статус", _status(k1x, "ARH_K1X.md"), K1X_MD]]
    rows += [["K1X — потолок ниже MDE", f"Вывод {i}", t, K1X_MD] for i, t in enumerate(_points(k1x, "ARH_K1X.md"), 1)]
    rows.append(["UPR9 — серия упрощения XGBoost остановлена", "Статус", _status(upr9, "UPR9.md"), UPR9_MD])
    for r in _upr9_cells(upr9):
        rows.append(["UPR9 — серия упрощения XGBoost остановлена", ru(r[0]), ru("; ".join(f"{h}: {v}" for h, v in zip(("решение", "что изменено", "М17 dev до → после", "потеря % / граница"), r[1:]))), UPR9_MD])
    rows.append(["CAL — ниже MDE", "Статус", _status(cal, "ARH_CAL.md"), CAL_MD])
    rows += [["CAL — ниже MDE", f"Вывод {i}", t, CAL_MD] for i, t in enumerate(_points(cal, "ARH_CAL.md"), 1)]
    note = (f"Сделано после выпуска R{rel - 1}: K1X — обучение и калибровка гибрида h1 без строк дивидендного гэпа (`T4/K1X/ARH_K1X.md`), UPR9 — следующий цикл минимально достаточных спецификаций XGBoost (`UPR9/UPR9.md`), "
            "CAL — календарь заранее известных событий кроме дивидендов (`T4/CAL/ARH_CAL.md`). Тексты выводов — слова файлов-источников (десятичная точка заменена запятой), новых формулировок отчёт не вводит. "
            "Все три — исследования на dev (t⁺ ≤ 2021-12-31): выбор и счёт на одном dev, числа — потолок; ступени не зарегистрированы, в выпуск, манифесты FIX, итог по целям и гибрид не входят. "
            "Отложенная выборка 2026 года не открывалась.")
    return [Section(f"(и5) После R{rel - 1}: K1X, UPR9, CAL ({OUT} R{rel}; исследования; независимая проверка: {_verdicts(src)})", ["Исследование", "Пункт", "Содержание (слова источника)", "Источник"], rows, key=1, tag="(и5)", note=note)]
