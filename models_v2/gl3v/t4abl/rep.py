"""Р8-ABL, лист ABL-10: отчёт `ABL.md` (таблица п. 11 блока Ж-324: исходная сложность, новая, QLIKE до и после, значимость, затраты, решение) и таблица `ABL_TABLE.csv`.

  python3 -W ignore -m models_v2.gl3v.t4abl.rep --write   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4abl.rep --check   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. Все числа — из единиц dev (`T4ABLH{h}.unit_h{h}_O.pkl`), снимков значимости (`T4ABLH{h}.sig_h{h}.json`) и реестра; в текст генератора число не вписывается; sha кода и карточки в шапке — из ЗАПИСИ регистрации
в реестре, не из живого модуля (№ 230 а). Закрытая проверка не читает живой FIX и не зависит от последующих строк реестра (классы № 178, 215): N — по своим строкам `reg.n_own`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4abl import full as FU, ioabl as IOA, judge as J, ladder as LD, reg as RG

DOC = RG.DOC
MD, CSV = DOC / "ABL.md", DOC / "ABL_TABLE.csv"
HNAME = {1: "h = 1 (HGT)", 5: "h = 5 (F5s)", 22: "h = 22 (HS22ss)"}
DEV_END = "dev 2017–2021"


class Refusal(Exception):
    """Отказ отчёта: нет единицы, снимка или записи регистрации."""


def reg_shas(path: Path = reestr.REESTR) -> dict:
    rows = [r for r in reestr.read(path) if r["kind"] == "reg" and r["id"] == "T4ABLH1.BASE" or (r["kind"] == "reg" and r["id"] == "T4ABLH1.BASE.full")]
    d = {r["scope"]: r for r in rows}
    if "dev" not in d or "full" not in d:
        raise Refusal("нет записи регистрации T4ABLH1.BASE (dev или full)")
    return dict(code=d["dev"]["code_sha"], params_dev=d["dev"]["params_sha"], params_full=d["full"]["params_sha"], time_dev=d["dev"]["time"], time_full=d["full"]["time"], n_own=RG.n_own(path))


def collect(out: Path = IOA.OUT) -> tuple:
    units, sigs = {}, {}
    for h in LD.HS:
        if not IOA.unit_path(h, out).exists() or not FU.sig_path(h, out).exists():
            raise Refusal(f"h{h}: нет единицы dev или снимка значимости")
        units[h], sigs[h] = IOA.load(h, out), json.loads(FU.sig_path(h, out).read_text(encoding="utf-8"))
    return units, sigs


def flat(units: dict, sigs: dict) -> pd.DataFrame:
    rows = []
    for h in LD.HS:
        u, sg = units[h], sigs[h]
        st, base = sg["strongest"], sg["rows"]["BASE"]
        for vid in LD.ids(h):
            v, s = LD.VARIANTS[h][vid], sg["rows"][vid]
            r = u["rows"].get(vid)
            cx = LD.complexity(h, vid, len(u["joint"]) if vid == "JOINT" else 0)
            cb = LD.complexity(h, "BASE")
            sv, sb = s["by_base"][st], base["by_base"][st]
            dc = r["dev_class"] if r else "опора"
            fin = J.final_decision(dc, s["gate"]["ok"]) if r else "опора"
            rows.append(dict(h=h, id=vid, role=v["role"], slot=v["slot"], text=v["text"], atoms=cx["n_atoms"], atoms_b=cb["n_atoms"], leaves=cx["n_leaf"], leaves_b=cb["n_leaf"], layers=cx["n_layer"], layers_b=cb["n_layer"],
                             inputs=cx.get("n_inputs"), inputs_b=cb.get("n_inputs"), m17_dev=u["scores"][vid]["m17"], m17_dev_b=u["scores"]["BASE"]["m17"],
                             loss_pct=r["simp"]["loss_pct"] if r else None, upper90=r["simp"]["upper90_pct"] if r else None, pass42=bool(r["simp"]["pass"]) if r else None,
                             worst_year=r["rob"]["worst_year"] if r else None, n_tick_ok=r["rob"]["n_tick_ok"] if r else None, crisis2020=r["rob"]["crisis"]["2020-02…04"] if r else None,
                             rob_ok=bool(r["rob"]["ok"]) if r else None, crisis2022=s["rob_full"]["crisis"]["2022-02…03"],
                             m17_full=sv["m17"], m17_full_b=sb["m17"], m17_oos=sv["m17_oos"], m17_oos_b=sb["m17_oos"], strongest=st, base_id=sv["base_id"],
                             p_full=sv["p_holm"], p_full_b=sb["p_holm"], status=s["full_status"], status_b=base["full_status"], p_oos=sv["p_holm_oos"], p_oos_b=sb["p_holm_oos"],
                             oos_yes=s["oos_yes"], oos_yes_b=base["oos_yes"], gate_ok=s["gate"]["ok"], degraded=", ".join(s["gate"]["degraded"]), time_s=u["times"][vid], dev_class=dc, final=fin))
    return pd.DataFrame(rows)


def f(x, n=4) -> str:
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{n}f}"


def p(x) -> str:
    return "—" if x is None or x != x else (f"{x:.1e}" if x < 1e-3 else f"{x:.4f}")


def md(df: pd.DataFrame) -> str:
    return tabulate(df.values.tolist(), headers=list(df.columns), tablefmt="pipe", disable_numparse=True)


def cx_str(r, b: bool = False) -> str:
    k = "_b" if b else ""
    s = f"{r['atoms' + k]} ({r['leaves' + k]} мод. + {r['layers' + k]} сл.)"
    return s + (f", вх. {int(r['inputs' + k])}" if r["inputs" + k] == r["inputs" + k] and r["inputs" + k] is not None else "")


def table11(d: pd.DataFrame, h: int) -> str:
    t = d[(d["h"] == h) & (d["role"] != "base")]
    rows = [[r["id"], r["text"], cx_str(t.iloc[0] if False else r, True), cx_str(r), f"{r['m17_dev_b']:.4f} → {r['m17_dev']:.4f}", f"{r['loss_pct']:+.3f} / {r['upper90']:+.3f}", "да" if r["pass42"] else "нет",
             f"{p(r['p_full_b'])} → {p(r['p_full'])}", f"{p(r['p_oos_b'])} → {p(r['p_oos'])}", f"{r['time_s']:.1f}", r["final"] + ("" if r["dev_class"] != J.CAND else " (ждёт независимого воспроизведения)")] for _, r in t.iterrows()]
    return md(pd.DataFrame(rows, columns=["вариант", "что выключено", "сложность до", "сложность после", "М17 dev до → после", "(42): потеря % / граница 90 %", "(42) пройден", "p Холма full до → после", "p Холма 2022–2025 до → после",
                                          "счёт, с", "решение"]))


def table_rob(d: pd.DataFrame, h: int) -> str:
    t = d[(d["h"] == h) & (d["role"] != "base")]
    rows = [[r["id"], f"{r['worst_year']:+.2f}", f"{int(r['n_tick_ok'])} из 17", f"{r['crisis2020']:+.2f}", f(r["crisis2022"], 2), "да" if r["rob_ok"] else "нет"] for _, r in t.iterrows()]
    return md(pd.DataFrame(rows, columns=["вариант", "худший год dev, %", "бумаг с потерей ≤ 2 %", "кризис 02–04.2020, %", "кризис 02–03.2022 (full, справочно), %", "устойчив (критерии 2, 3)"]))


def table_full(d: pd.DataFrame, h: int) -> str:
    t = d[d["h"] == h]
    rows = [[r["id"], f(r["m17_full_b"] if r["id"] == "BASE" else r["m17_full"]), f(r["m17_oos"]), p(r["p_full"]), r["status"], p(r["p_oos"]), "подтверждена" if r["oos_yes"] else "не подтверждена",
             "да" if r["gate_ok"] else "нет: " + r["degraded"]] for _, r in t.iterrows()]
    return md(pd.DataFrame(rows, columns=["вариант", "М17 full", "М17 2022–2025", "p Холма full", "статус full", "p Холма 2022–2025", "статус 2022–2025", "ворота (131) пройдены"]))


def tree_text() -> str:
    L = ["- **h1, HGT** = ln HH½ + деревья LightGBM (≤ 400 × 7 листьев, переоценка 1 января, правило R) над 14 входами: рычаг G4 (r1, r5, r22, rn1, rn5, rn22), объём G5 (vol22, vol250), состав дня G2 (neg_sh, morn_sh, even_sh, bv_rv, rskew), ℓ5 = ln P5½ − ln HH½.",
         "  - HH½ = ½ ln B0 + ½ ln LIN. B0 = D1 над L (слои C4 над LightGBM `T3c5.F2f`); LIN = поправка C7 (блоки M10) над HAR-J FINAL + КЛ1 с каналами L (тот же LightGBM) и X (`T2S5.S1`).",
         "  - P5½ (в ℓ5) = ½ ln F⁰ (HAR-C h5 + КЛ1) + ½ ln L (`T3S2.R2` + КЛ1).",
         "- **h5, F5s** = ⅔ (½ ln F⁰ + ½ ln L[`T3S4.h5.S1` + КЛ1]) + ⅓ ln HH½(d).",
         "- **h22, HS22ss** = ⅔ M22 + ⅓ P5½s(d); M22 = ½ ln X[`T2S4.Kc`] + ½ ln L[`T3c3.F3`]; P5½s = ½ ln F⁰ + ½ ln L[`T3S4.h5.S1` + КЛ1].",
         "- Повторяющиеся компоненты: LightGBM h1 (L) входит и в B0, и в LIN; HH½ входит в h1 (опора), h5; P5½ входит в ℓ5 (h1), h5 (в F5s — вариант `S4.S1`), h22; F⁰ (HAR-C h5) и L h5 — внутри каждого P5½."]
    return "\n".join(L)


def conclusions(d: pd.DataFrame, units: dict) -> str:
    out = []
    for h in LD.HS:
        t = d[(d["h"] == h) & (d["role"] != "base")]
        need = [r["id"] for _, r in t.iterrows() if r["role"] != "joint" and r["final"] == J.NEED]
        cand = [r["id"] for _, r in t.iterrows() if r["final"] == J.CAND]
        robf = [r["id"] for _, r in t.iterrows() if r["final"] == J.ROBUST_FAIL]
        sigf = [r["id"] for _, r in t.iterrows() if r["final"] == J.SIG_FAIL]
        out.append(f"- **{HNAME[h]}.** Необходимы (выключение не проходит (42)): {', '.join(need) or 'нет'}. Кандидаты на исключение (проходят (42), устойчивость и ворота значимости; независимое воспроизведение не выполнено): {', '.join(cand) or 'нет'}. "
                   f"Не приняты по устойчивости: {', '.join(robf) or 'нет'}. Не приняты по значимости: {', '.join(sigf) or 'нет'}.")
    out.append(f"- Состав JOINT (h1): {', '.join(units[1]['joint']) or 'пусто'}.")
    return "\n".join(out)


def dups_text(units: dict) -> str:
    L = ["**Входы деревьев h1 (корреляция по строкам, центрированным по бумаге; |ρ| > 0.9; цели не используются):** " + ("; ".join(f"{a} и {b}: {r:+.3f}" for a, b, r in units[1]["xcorr"]) or "нет пар"), ""]
    for h in LD.HS:
        pos = [(a, b, r) for a, b, r in units[h]["dups"] if r > 0]
        neg = [(a, b, r) for a, b, r in units[h]["dups"] if r < 0]
        L.append(f"- h{h}, дубли вкладов (ρ > {J.DUP}): " + ("; ".join(f"{a} ~ {b}: {r:+.3f}" for a, b, r in pos) or "нет") + f". Зеркальные пары (ρ < −{J.DUP}, структурные: два выключения одной разности двух компонент): "
                 + ("; ".join(f"{a} ~ {b}: {r:+.3f}" for a, b, r in neg) or "нет") + ".")
    return "\n".join(L)


def text(d: pd.DataFrame, units: dict, sigs: dict, sh: dict) -> str:
    L = ["# Абляция гибрида R11 (лист Р8-ABL, Ж-324 п. 11): необходимость компонент HGT (h1), F5s (h5), HS22ss (h22), шкала О", "",
         f"Статус: **исследовательский результат**; {DEV_END} — выбор по (42), full 2017–2025 и 2022–2025 — справочно и ворота значимости; все числа SBER и панели — потолок. Карточка `T4/ABL/ABL_CARD.md` зарегистрирована до счёта "
         f"({sh['time_dev']} dev, {sh['time_full']} full); N цикла (пары dev без BASE) = {sh['n_own']}; code_sha {sh['code'][:12]}, params_sha dev {sh['params_dev'][:12]}, full {sh['params_full'][:12]} (из записи регистрации). "
         f"Опора сравнения — релиз R11 (BASE: HGT, F5s, HS22ss), сильнейшая самостоятельная по М17 full: " + "; ".join(f"h{h} — {sigs[h]['strongest']}" for h in LD.HS) + ". Независимая проверка не выполнена: все решения «кандидат» ждут её (критерий 5 п. 11).", "",
         "↺ отступления и оговорки (раскрыты до выводов):",
         "(1) Автор кода и тестировщик — один исполнитель; независимая проверка — отдельным листом.",
         "(2) **Пробный счёт dev до регистрации.** Код и пороги отлаживались запусками dev (h5, h22, h1); числа dev видны до регистрации, поэтому класс «исследовательская, после просмотра» ((114)): первая цифра — потолок. "
         "Пороги карточки (годы 1 %, бумаги 2 % и 14 из 17, кризис 1 %, дубли 0,95 / 0,9) заданы в коде до первого счёта и после просмотра не менялись; состав вариантов после просмотра не менялся.",
         "(3) Опора — релиз R11 (HGT, F5s, HS22ss), а не точные F5c и HS22s; на dev они различаются не более чем на 0,07 % (`C12_DEV.md`), (42) относительно BASE.",
         "(4) Значимость — DM (HLN) к трём точным самостоятельным версиям снимка R10 (`STAT/INPUTS/final_FIX.json`); Холм — основное семейство m = 9: шесть p других горизонтов — из `STAT/R10_ZNACH.csv`, три p горизонта заменены p варианта; "
         "статус full — p Холма и p бутстрапа (сильнейшая база), 2022–2025 — p Холма DM < 0,05. Выпуск R11 в таблицах R10 не отражён; у h1 в R10 гибрид — HG, поэтому BASE здесь пересчитан.",
         "(5) Время обучения самостоятельных моделей не измерено (`STAT/SLOZHNOST_V2.csv`: измерителя нет); «счёт, с» — время самой абляции из сохранённых компонент (для вариантов h1 с деревьями — обучение деревьев всех лет).",
         "(6) JOINT — единственная совместная проба по правилу карточки (без перебора составов). Совместное исключение компонент h5, h22 из разных слотов не проверялось (отдельный цикл, если появятся кандидаты из разных слотов).",
         "(7) Full и 2022–2025 считаются для всех вариантов, зарегистрированных до счёта, в решение входят только как ворота значимости; кризис 2022 вне окна выбора — справочно; кризис 2020 — «историческая стресс-проверка (изученный период)».", "",
         "## 1. Итог: какие компоненты необходимы", "", conclusions(d, units), "",
         "Решения «кандидат» — **не выпуск**: упрощение выпускается отдельным листом после независимого воспроизведения и по решению интегратора; сильнейшая и упрощённая версии хранятся отдельно (п. 11).", "",
         "## 2. Дерево компонент", "", tree_text(), ""]
    for h in LD.HS:
        L += [f"## 3.{LD.HS.index(h) + 1}. {HNAME[h]}: таблица п. 11 (М17 dev; сложность — атомы: самостоятельные модели + корректирующие слои, входы деревьев)", "", table11(d, h), "",
              f"Устойчивость (критерии 2–3), {HNAME[h]}:", "", table_rob(d, h), "",
              f"Значимость против сильнейшей самостоятельной ({sigs[h]['strongest']}) и ворота (131), {HNAME[h]} (BASE — опора):", "", table_full(d, h), ""]
    L += ["## 4. Дубли", "", dups_text(units), "", f"Критерии и пороги — `ABL_CARD.md`; таблица всех столбцов — `ABL_TABLE.csv`; проверка — `python3 -W ignore -m models_v2.gl3v.t4abl.rep --check`."]
    return "\n".join(L) + "\n"


def build(out: Path = IOA.OUT, path: Path = reestr.REESTR) -> tuple:
    units, sigs = collect(out)
    d = flat(units, sigs)
    return text(d, units, sigs, reg_shas(path)), d.to_csv(index=False)


def write_new(path: Path, s: str) -> str:
    if path.exists():
        if path.read_text(encoding="utf-8") == s:
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    path.write_text(s, encoding="utf-8")
    return "записан"


def check(out: Path = IOA.OUT, path: Path = reestr.REESTR) -> list:
    t, c = build(out, path)
    return [f"{p.name} ≠ пересборке" for p, s in ((MD, t), (CSV, c)) if not p.exists() or p.read_text(encoding="utf-8") != s]


def main(a: list) -> int:
    if a == ["--write"]:
        t, c = build()
        print(MD.name, write_new(MD, t), CSV.name, write_new(CSV, c))
        return 0
    if a == ["--check"]:
        bad = check()
        print("check:", "ок" if not bad else "; ".join(bad))
        return int(bool(bad))
    raise SystemExit(__doc__ + f"\nнеизвестные аргументы {a}: отказ без записи")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
