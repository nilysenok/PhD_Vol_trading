"""Раздел 6: ступень h5 `LAD.XG5.XL6.К1` (лист h5): критерий В2, сравнение с действующей и точной версиями, независимая проверка, готовность к заморозке."""
from __future__ import annotations

import json

from . import itog_s6b as S6B
from . import itog_text as T
from .itog_base import Data, dec, intf, md_table, pct
from .itog_s0 import row_of, version_id

H5 = "h5/"
REF = {"I5K1": "UPR8.XG5.I5 (КЛ1)", "D1K1": "T2S2.D1 (КЛ1)"}
WIN = {"dev": "dev", "full": "full (основное)", "full_strict": "full (строгое)", "y2019": "2019", "y2022_2025": "2022–2025"}


def autonum(s: str) -> str:
    try:
        x = float(s)
    except ValueError:
        return s
    return intf(x) if x == int(x) and abs(x) >= 1 else dec(x, 4)


def b2_block(D: Data) -> list[str]:
    rows = [[r["item"], autonum(r["recomputed"]), autonum(r["recorded"]) if r["recorded"] else "",
             T.yes_no(T.truthy(r["match"])) if r["match"] else ""] for r in D.table(H5 + "h5_b2.csv")]
    out = md_table(["показатель", "пересчёт из рядов", "запись критерия", "совпало"], rows)
    out += ["", "Версии лестницы, отвергнутые по этому критерию, и выбранная:", ""]
    out += [f"- {r['kind']}: {r['text']}" for r in D.table(H5 + "h5_b2_reject.csv")]
    return out


def dm_block(D: Data) -> list[str]:
    ver = version_id(D, row_of(D, "cur", 5))
    rows = []
    for r in D.table(H5 + "h5_dm.csv"):
        x = D.num(r, "rel_pct")
        rows.append([REF.get(r["ref"], r["ref"]), WIN.get(r["window"], r["window"]), D.i(r, "n_rows"), D.d(r, "m17_a"), D.d(r, "m17_b"), D.pc(r, "rel_pct", 3, True),
                     D.d(r, "dm_hln", 3), D.p(r, "p1"), D.p(r, "p_two"), T.vs_word(x) if x is not None else "?", r.get("note", "")])
    head = ["база", "окно", "строк", f"М17 {ver}", "М17 базы", "разница, %", "DM (HLN; положительная — ступень лучше)", "p одност. (ступень лучше)", "p двуст.", "ступень", "примечание"]
    return md_table(head, rows)


def verify_block(D: Data) -> list[str]:
    vf = D.table(H5 + "h5_verify.csv")
    by = {}
    for r in vf:
        by.setdefault(r["kind"], []).append(r)
    verdict = by["verdict"][0]["text"] if by.get("verdict") else D.gap(H5 + "h5_verify.csv", "нет строки verdict")
    head = by["head"][0]["text"] if by.get("head") else D.gap(H5 + "h5_verify.csv", "нет строки head")
    secs = list(dict.fromkeys(r["section"] for r in by.get("block", [])))
    out = [f"Вердикт проверяющего: **{verdict}**.", "", head, "", "Что проверено (разделы `VERIFY_H5.md`): " + "; ".join(secs) + ".", "",
           "Числа автора и проверяющего (первый раздел проверки, дословно):", ""]
    out += [r["text"] for r in by.get("table", [])]
    out += ["", "Что не проверено (дословно):", ""] + [r["text"] for r in by.get("notchecked", [])]
    return out


def readiness_block(D: Data) -> list[str]:
    got = D.table(H5 + "h5_gotovnost.csv")
    ready = [r for r in got if r["status"] == "выполнено"]
    left = [r for r in got if r["status"] != "выполнено"]
    out = md_table(["шаг", "что", "статус", "основание"], [[r["step"], r["what"], r["status"], r["evidence"]] for r in got])
    out += ["", f"Готово: шаги {', '.join(r['step'] for r in ready)} из {len(got)}. Остаётся дирижёру основной линии: шаги {', '.join(r['step'] for r in left)}."]
    return out


def package_block(D: Data) -> list[str]:
    s = {r["key"]: r["value"] for r in D.table(H5 + "h5_summary.csv")}
    sha = D.table(H5 + "h5_sha.csv")
    p = D.base / "h5/ZAMOROZKA.json"
    z = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    role = z.get("role_proposal", {})
    out = [f"- Регистрации версии раньше результата: {sum(r['ok'] == '1' for r in D.table(H5 + 'h5_reestr.csv'))} из {len(D.table(H5 + 'h5_reestr.csv'))}.",
           f"- Файлов с sha256 в пакете: {len(sha)}, из них найдено {sum(r['status'] == 'есть' for r in sha)}; файлов кода по замыканию импортов: {s.get('closure_n_files', '?')}.",
           f"- Версия xgboost: {s.get('xgboost_version', '?')}; побитная воспроизводимость зависит от версии и от файла порядка строк `{s.get('x0_order_path', '?')}`.",
           f"- Обучений за dev: {s.get('trainings_dev', '?')}; различных обучений за full: {s.get('trainings_full_distinct', '?')}; деревьев в среднем: {autonum(s.get('trees_mean', ''))}.",
           "- Предложение ролей к заморозке: " + "; ".join(f"{k}: {v}" for k, v in role.items()) + "."]
    return out


def section6(D: Data) -> list[str]:
    ver = version_id(D, row_of(D, "cur", 5))
    f19, g19 = D.num(D.one("spec/S2_2019.csv", spec="cur", h=5), "M17_2019"), D.goal("test2019", 5)
    out = [f"## 6. Ступень h5 {ver}", "", "### 6.1. Критерий В2 (ворота, бумаги, годы, кризис)", ""] + b2_block(D)
    out += ["", f"Цель теста 2019: факт {dec(f19)} против {dec(g19, 3)} — {T.reach(f19, g19)} ({pct(T.dev_pct(f19, g19), 2, True)})." if f19 and g19 else ""]
    out += ["", "В2 обеих версий рядом (оба ряда — один код критерия, база K2·К1, dev):", ""] + S6B.b2_pair_table(D) + [""] + S6B.b2_outside(D)
    out += ["", "Пороги критерия В2 и версии, отвергнутые по нему, — в карточке (`KARTOCHKA_XL6K1.md`, раздел 8)."]
    out += ["", "### 6.2. Сравнение с действующей простой и с точной версией (КЛ1)", ""] + dm_block(D) + ["", S6B.dm_sentence(D)]
    lines, sets = S6B.input_sets(D)
    out += ["", "Наборы входов:", ""] + lines + [""] + sets
    out += ["", "### 6.3. Независимая проверка", ""] + verify_block(D)
    out += ["", "### 6.4. Готовность к заморозке", ""] + readiness_block(D) + [""] + package_block(D) + ["", S6B.snap_line(D), "", S6B.outside_line(D)]
    out += ["", "### 6.5. 2019 год: четыре ряда и цель теста 2019", ""] + S6B.y2019_block(D)
    out += ["", "### 6.6. Что нужно в коде выпуска для id `LAD.*`", ""] + S6B.release_block(D)
    return out
