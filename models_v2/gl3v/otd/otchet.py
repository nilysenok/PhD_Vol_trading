"""Отчёт владельцу выпуска FIX (Р7-FX3, Ж-320; Р7-OTD10, Ж-323 п. 7): `docs/otchety/gl3v/OTCHET_R<выпуск>.md`. Отчёт R9 (`OTCHET_2026-11-30.md`) — закрытый файл, этим генератором не сверяется.

`python3 -W ignore -m models_v2.gl3v.otd.otchet --write | --check | --check-known`. Все числа — из таблиц и рядов (манифесты FIX, `OTD`, `STAT`, `T4`, реестр вердиктов), в текст генератора не вписываются (№ 138 / 151).
Порядок: итог по целям (достигнуто N из 12), задачи агентов и время, план следующего цикла, карта пунктов Ж-323 п. 7; разделы (а)–(е), (в3) и глоссарий.
Номер выпуска — из манифестов FIX (`itog.release`); sha кода — из записи файла, не живых модулей (№ 230 а); нет `OTD/AGENTY.csv` или `OTD/PLAN.md` — отказ до записи.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from . import harj, hyb_a, itog, r11, r11chk, r11res, r12res, r13res, render, sloz, status, t1, znach
from .render import Doc, Section
from .src import DASH, P, ROOT, OtdError, Src, fmt, md_row, num

GEN_NEW = "python3 -W ignore -m models_v2.gl3v.otd.otchet --write | --check | --check-known"
MODS = ("otchet", "itog", "status", "sloz", "znach", "r11", "r11res", "r11chk", "r11k1", "r12res", "r13k1")  # модули, в тексте которых не должно быть вписанных чисел отчёта
CYC_FULL = {8: P + "T4/C8/C8_FULL_STATS.csv", 9: P + "T4/C9/C9_FULL_STATS.csv", 10: P + "T4/C10/C10_FULL_STATS.csv"}


def out_path(rel: int) -> str:
    return P + f"OTCHET_R{rel}.md"


def _prev_release(src: Src, h: int, cur: dict, rel: int) -> dict:
    """Манифест FIX предыдущего выпуска (релиз − 1) из архива `FIX/arhiv/`; нет — отказ."""
    want = rel - 1
    for p in sorted((src.root / P / "FIX/arhiv").glob(f"FIX_h{h}_*.json")):
        newer = json.loads(p.read_text(encoding="utf-8")).get("release")
        if isinstance(newer, int) and newer > want:  # архив более нового выпуска не нужен и входом отчёта не становится (закрытые R10 и R11 не краснеют от новых архивов)
            continue
        d = src.json(str(p.relative_to(src.root)))
        if d.get("release") == want and d.get("h", h) == h:
            return d
    raise OtdError(f"нет архива FIX_h{h}_*.json выпуска R{want}")


def _pick(d: dict, model: str, what: str):
    vs = [v for v in d["versions"] if v["model"] == model]
    got = [v for v in vs if v["recommended"]] if what == "rec" else [v for v in vs if v["role"] == "exact"]
    return got[0] if len(got) == 1 else None


def _changes(src: Src, rel: int) -> list:
    rows = []
    for h in (1, 5, 22):
        cur = src.json(P + f"FIX/FIX_h{h}.json")
        old = _prev_release(src, h, cur, rel)
        for m in ("HAR-J", "XGBoost", "LightGBM"):
            a, b, ea, eb = _pick(old, m, "rec"), _pick(cur, m, "rec"), _pick(old, m, "exact"), _pick(cur, m, "exact")
            if not (a and b):
                continue
            d = (b["m17_full_cal"] / a["m17_full_cal"] - 1) * 100
            rows.append([m, str(h), f"{a['series_id']} ({a['kl']})", fmt(a["m17_full_cal"]), f"{b['series_id']} ({b['kl']})", fmt(b["m17_full_cal"]), fmt(d, 2),
                         f"{ea['series_id']} ({ea['kl']})" if ea else DASH, f"{eb['series_id']} ({eb['kl']})" if eb else DASH])
        ho, hc = old["hybrid"], cur["hybrid"]
        d = (hc["numbers"]["m17_full"] / ho["numbers"]["m17_full"] - 1) * 100
        rows.append(["Гибрид", str(h), f"{ho['id']} ({ho['stage']})", fmt(ho["numbers"]["m17_full"]), f"{hc['id']} ({hc['stage']})", fmt(hc["numbers"]["m17_full"]), fmt(d, 2), DASH, DASH])
    return rows


def _full_cycles(src: Src, rel: int = 10) -> Section:
    cols = ["Цикл", "h", "М17 full гибрида", "База B0 на full", "Источник"]
    rows = []
    if rel >= 11:  # каналы циклов 11 и позже, вошедшие в манифест выпуска (цикл 12 — h1 в R11): число — из блока `hybrid` манифеста
        for h in (1, 5, 22):
            hy = src.json(P + f"FIX/FIX_h{h}.json").get("hybrid") or {}
            m = re.match(r"T4C(\d+)H", hy.get("id", ""))
            if m and int(m.group(1)) >= 11:
                rows.append([f"C{m.group(1)}", str(h), fmt(float(hy["numbers"]["m17_full"])), DASH, P + f"FIX/FIX_h{h}.json"])
    for n, f in CYC_FULL.items():
        seen = set()
        for r in src.csv(f):
            if r["h"] in seen:
                continue
            seen.add(r["h"])
            rows.append([f"C{n}", r["h"], fmt(num(r["m17_hyb"])), DASH, f])
    for r in src.csv(hyb_a.C7_STATS):
        if r["base"] == "H":
            rows.append(["C7", r["h"], fmt(num(r["m17_F"])), DASH, hyb_a.C7_STATS])
    rows.sort(key=lambda r: (int(r[1]), int(r[0][1:])))
    return Section("(в2) М17 full гибрида по циклам (считался только принятый на dev ступень; окно full 2017–2025 — просмотр)", cols, rows,
                   note="Цикл без строки на горизонте — full не считался (ступень не принята или цикл не затрагивал горизонт). Ориентир цели — таблица «Итог».", key=2, tag="(в2)")


def _formulas(src: Src, rel: int) -> Section:
    """Формулы версий HAR-J — слова карточек листов (`T1/S7/S7_CARD.md`, `T1/C10/C10_DEV.md`); новых формулировок генератор не вводит."""
    s7, c10 = src.text(P + "T1/S7/S7_CARD.md"), src.text(P + "T1/C10/C10_DEV.md")
    rows = []
    for cand in ("E2", "P6"):
        r = md_row(s7, cand)
        if r is None or len(r) < 5:
            raise OtdError(f"S7_CARD.md: нет строки кандидата {cand}")
        rows.append(["T1S7.h5.Z.E2P6", cand, r[1], r[2], r[3], P + "T1/S7/S7_CARD.md"])
    for cand, sid in (("E1", "T1c10.E1"), ("J1a", "T1c10.J1a"), ("J1b", "T1c10.J1b")):
        r = md_row(c10, cand)
        if r is None or len(r) < 2:
            raise OtdError(f"C10_DEV.md: нет строки кандидата {cand}")
        rows.append([sid, cand, r[1], DASH, DASH, P + "T1/C10/C10_DEV.md"])
    return Section(f"(д2) Спецификации версий HAR-J выпуска R{rel} (слова карточек листов)", ["Версия", "Ступень", "Что изменено", "Описание члена", "Формула", "Источник"], rows, key=2, tag="(д2)",
                   note="Точная версия `T1-FULL-FINAL` и версии HAR-RV — `T1/S4/SPEC_MIN.md`; число признаков и параметров версий — таблица (д).")


def _sa(src: Src, sec: Section, rel: int, later: list) -> Section:
    """(а): статус печати LSTM/GRU — из `COVERAGE/STATUSY.csv`, не из `TAB_CELLS.csv`; у гибрида — циклы, идущие вне выпуска."""
    rows = []
    for r in sec.rows:
        r = list(r)
        if r[0] in ("LSTM", "GRU"):
            head = r[2].rpartition("; ")[0]
            r[2] = f"{head}; печать: {status.print_status(src, r[0], int(r[1])) or 'о печати в STATUSY.csv не сказано'})"
        if r[0] == "Гибрид" and later:
            r[7] = f"{r[7]}; вне выпуска идут циклы {', '.join('C' + str(n) for n in later)}"
        rows.append(r)
    note = (f"Текущая М17 — М17 full 2017–2025 рекомендованной версии выпуска FIX R{rel} с калибровкой (одно определение «текущей» на весь отчёт); «Лучшая версия» — точная по (126): наименьшая М17 dev среди принятых процедурой, "
            "на full она не обязательно лучшая; «Простая версия» — простая. Статус печати LSTM и GRU — из `COVERAGE/STATUSY.csv`, статус цели — оттуда же. Подробные пояснения и источники — `OTD/OTD_T1.md`.")
    return Section("(а) Семь моделей на трёх горизонтах", sec.cols, rows, note=note, key=2, tag="(а)")


def build(src: Src) -> Doc:
    rel = itog.release(src)
    used: dict = {}  # вложенные `scope()` Src сравнивают словари по значению — входы собираются из отдельных последовательных областей
    d1, dh = t1.build(src), harj.build(src)
    used |= d1.used | dh.used
    with src.scope() as own:
        later = status.later_cycles(src, {h: src.json(P + f"FIX/FIX_h{h}.json") for h in t1.HS})
        s_goal, s_ag, s_plan = itog.goals(src, rel), itog.agents(src), itog.plan(src)
        sa = _sa(src, d1.sections[0], rel, later)
        sb = sloz.build(src, rel)
        sc = hyb_a.cycles(src)
        sc = Section("(в) Прогресс гибрида по циклам C1–C10 по горизонтам: М17 dev, принято / нет, механизм (имя ступени)", sc.cols, sc.rows, note=sc.note, key=sc.key, tag="(в)")
        sc2, sc3 = _full_cycles(src, rel), status.cycles(src)
        sg = znach.section(src, rel)
        sd = dh.sections[0]
        sd = Section("(д) HAR-J до и после исправления: формулы (по версиям), параметры, М17", sd.cols, sd.rows, note=sd.note, hide=sd.hide, key=sd.key, tag="(д)")
        sf = _formulas(src, rel)
        se = Section(f"(е) Что изменилось с выпуском R{rel - 1} (рекомендованные и точные версии, канал гибрида; М17 full)",
                     ["Модель", "h", f"R{rel - 1}: рекомендованная", f"М17 full R{rel - 1}", f"R{rel}: рекомендованная", f"М17 full R{rel}", "Δ, % (минус — лучше)", f"R{rel - 1}: точная", f"R{rel}: точная"],
                     _changes(src, rel), key=2, tag="(е)")
        more = (r11.cycle_tables(src) + r11res.research(src, rel)) if rel >= 11 else []
        chg = [r12res.changes(src, rel), r12res.znach_harj22(src, rel)] if rel >= 12 else []  # R12: что изменилось с R11 — роли и версии, значимость h22 при смене базы
        more += r12res.after(src, rel) if rel >= 12 else []  # R12: исследования после R11 — K1X, UPR9, CAL
    used |= own
    notes = [
        f"Выпуск FIX R{rel} (ветка `gl3-v`; номер — из манифестов). Самостоятельные версии и каналы гибрида — id в таблицах (а), «Итог»; статус независимой проверки циклов — раздел (в3), из реестра `VERIFY_STATUS_ITOG.csv`. "
        "Прежние рекомендованные и точные версии сохранены отдельными строками манифестов. Отложенная выборка 2026 года не открывалась. Термины — в конце отчёта (раздел «Глоссарий»).",
        "Числа — только из таблиц и рядов; `--check` пересобирает отчёт из источников и сверяет побайтно. Первая цифра гибрида — потолок: каналы выбраны после просмотра (114); подтверждение — отложенная проверка (Ж7).",
    ]
    if rel >= 11:
        notes.append(f"Волна 8 (Ж-324): таблицы цикла по п. 11 — (ж) самостоятельные модели, (з) гибрид; исследования K1, K3, C13, C15 — разделы (и1)–(и4), они {r11chk.OUT} R{rel}: в итог по целям, манифесты FIX и таблицы моделей не входят. "
                     "Статус независимой проверки каждого — из реестра вердиктов `VERIFY_STATUS_ITOG.csv` (последняя строка по объекту). Шок 2020 — историческая стресс-проверка (изученный период), не отложенная выборка.")
    if rel >= 12:
        notes.append("Выпуск R12 ((134), (135)): самостоятельные упрощения UPR8 получили роли «простая / рекомендованная» (HAR-J h22 N1 — точная и рекомендованная по (126)), простые версии гибрида — кандидаты абляции (таблица (е2)); "
                     f"дивидендный гэп K1s в выпуск не входит (раздел (и1), {r11chk.OUT} R12); после R11 сделаны K1X, UPR9, CAL — раздел (и5). Что изменилось — (е), (е2), (е3).")
    if rel >= 13:
        notes.append(r13res.paragraph(src, rel))
    return Doc(f"OTCHET_R{rel}", f"Отчёт владельцу — выпуск FIX R{rel}, гибрид и самостоятельные модели", notes,
               [s_goal, s_ag, s_plan, itog.where(rel), sa, sb, sc, sc2, sc3, sg, sd, sf, se, *chg, *more, itog.glossary(rel)], used)


def text(src: Src, head: str, code: str | None = None) -> str:
    return render.md_text(build(src), head, code).replace(render.GEN, GEN_NEW)


def cmd_write(root: Path = ROOT) -> int:
    try:
        src = Src(root)
        rel = itog.release(src)
        t = text(src, render.head_sha(Path(root)))
        bad = itog.check_text(t) + itog.harj_check(src, t, rel)
        if bad:
            raise OtdError("собранный отчёт несогласован: " + "; ".join(bad))
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    (Path(root) / out_path(rel)).write_text(t, encoding="utf-8")
    print(f"записан {out_path(rel)}")
    return 0


def _closed_rels(root: Path, live: int) -> list:
    """Закрытые отчёты: файлы `OTCHET_R<n>.md` с n меньше номера живого выпуска."""
    got = [int(m.group(1)) for p in (Path(root) / P).glob("OTCHET_R*.md") if (m := re.fullmatch(r"OTCHET_R(\d+)\.md", p.name))]
    return sorted(n for n in got if n < live)


def check_report(root: Path, rel: int, closed: bool) -> int:
    """Сверка одного отчёта. Закрытый — по архиву своего выпуска (`FIX/arhiv/`, `OTD/arhiv/R<n>/`), не по живому: новый выпуск его не краснит (классы № 178/215)."""
    label = f"R{rel}" + (" (закрытый, по архиву своего выпуска)" if closed else "")
    try:
        src = Src(root, closed=rel if closed else None)
        p = Path(root) / out_path(rel)
        if not p.is_file():
            raise OtdError(f"нет файла {out_path(rel)} (нужен --write)")
        old = p.read_text(encoding="utf-8")
        m = render.CODE_RE.search(old)
        if m is None:
            raise OtdError(f"{out_path(rel)}: в шапке нет sha кода")
        if itog.release(src) != rel:
            raise OtdError(f"манифесты выпуска для {out_path(rel)} дают номер {itog.release(src)}")
        t = text(src, "нет git", m.group(1))  # sha кода — из записи, не из живых модулей (№ 230 а)
        bad = itog.check_text(old) + itog.harj_check(src, old, rel)
    except OtdError as e:
        print(f"ОТКАЗ: {label}: {e}")
        return 1
    if bad:
        print(f"ОТКАЗ: {label}: " + "; ".join(bad))
        return 1
    if render.norm(old) != render.norm(t):
        print(f"ОТКАЗ: {out_path(rel)} расходится с пересборкой из источников (нужен --write)" + (" — закрытый отчёт менять нельзя: правка генератора изменила его текст" if closed else ""))
        return 1
    print(f"{label}: сверка ок")
    return 0


def cmd_check(root: Path = ROOT) -> int:
    try:
        live = itog.release(Src(root))
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    rc = check_report(root, live, False)
    for n in _closed_rels(root, live):
        rc |= check_report(root, n, True)
    if rc == 0:
        print("сверка ок")
    return rc


def cmd_known(root: Path = ROOT) -> int:
    """Известный ответ: подменённое число и «N из 12» не совпадающее с таблицей ловятся; в модулях отчёта нет вписанных чисел; последняя строка реестра главнее."""
    try:
        t = text(Src(root), "нет git")
    except OtdError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    m = re.search(r"\| (\d,\d{4}) \|", t)
    n = re.search(r"достигнуто (\d+) из", t)
    if not m or not n:
        print("ОТКАЗ: в отчёте не найдено число для подмены")
        return 1
    if render.norm(t.replace(m.group(0), "| 9,9999 |", 1)) == render.norm(t):
        print("ОТКАЗ: подмена числа не ловится")
        return 1
    if itog.check_text(t) or not itog.check_text(t.replace(f"достигнуто {n.group(1)} из", f"достигнуто {int(n.group(1)) + 1} из", 1)):
        print("ОТКАЗ: «достигнуто N из 12» не сверяется с таблицей")
        return 1
    rows = [{"объект": "T4C10H1.F", "вердикт": "воспроизведено", "примечание": ""}, {"объект": "T4C10H1.F", "вердикт": "не воспроизведено", "примечание": ""}]
    if "иной вердикт: 1" not in status.cycle_status(rows, 10)[0] or "ждёт" not in status.cycle_status(rows, 11)[0]:
        print("ОТКАЗ: статус цикла не из последней строки реестра")
        return 1
    if "## (и1)" in t:
        for what, mut in r11chk.mutants(t) + r11chk.mutants_k1(t):
            if mut == t or not itog.check_text(mut):
                print(f"ОТКАЗ: мутант выпуска R11 не ловится: {what}")
                return 1
        if len(r11chk.mutants_k1(t)) != 4:
            print("ОТКАЗ: мутантов раздела K1s меньше четырёх (нет строки для подмены)")
            return 1
    bad_line = r11chk.known_line(t, itog.check_text) if "## (и1в) " in t else None
    if bad_line:
        print(f"ОТКАЗ: {bad_line}")
        return 1
    rm = itog.release_mutant(t)
    if rm == t or not itog.check_text(rm):
        print("ОТКАЗ: литерал номера выпуска «текущий FIX R<n>» не сверяется с заголовком")
        return 1
    lit = []
    for p in sorted(Path(__file__).parent.glob("*.py")):
        if p.name not in ("known.py", "known_root.py"):
            lit += [f"{p.name}: {x}" for x in re.findall(r"(?:текущий|выпуск) FIX R\d+", p.read_text(encoding="utf-8"))]
    if lit:
        print(f"ОТКАЗ: в модулях генератора номер выпуска вписан литералом: {lit[:3]}")
        return 1
    typed = []
    for mod in MODS:
        typed += re.findall(r"(?<![\w.`/-])0,\d{3,}(?![\w])", (Path(__file__).parent / f"{mod}.py").read_text(encoding="utf-8"))
    if typed:
        print(f"ОТКАЗ: в модулях генератора вписанные числа: {typed[:3]}")
        return 1
    print("известный ответ ок: подмена числа и несовпадение N с таблицей ловятся; статус цикла — из последней строки реестра; вписанных чисел нет")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": lambda: cmd_write(), "--check": lambda: cmd_check(), "--check-known": cmd_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: {GEN_NEW} (неизвестный аргумент: {argv})", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
