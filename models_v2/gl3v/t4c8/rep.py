"""Р6-K8E, K8-5: отчёт `C8_DEV.md` (счёт dev цикла 8, шкала О) и таблицы `C8_R1.csv`, `C8_SIMP.csv`, `C8_YEARS.csv`, `C8_TICK.csv`, `C8_RFIT.csv`; full — `rep_full.py` (`C8_FULL*`).

  python3 -W ignore -m models_v2.gl3v.t4c8.rep --write [dev|full]   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4c8.rep --check [dev|full]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. R1 (а)–(е) пересчитывается здесь заново по рядам единиц (`rep_dec`, `t4c2/rule.py`), решение сверяется с итогом бегуна: расхождение — отказ.
Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок. N Холма — 72 (обе серии, (118)). FIX не выпускается (выпуск R8 — интегратор)."""
from __future__ import annotations

import hashlib
import sys

import pandas as pd

from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c8 import ladder as LD, rep_dec as RD, rep_tab as T, run_io as IO

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C8"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
BASE = {1: "D1 над L (`T4C4K.F`, единица цикла 5)", 5: "C7 ANC (якорь над HAR-C + КЛ1, единица цикла 7)", 22: "LightGBM `T3c3.F3` = L (КЛ0, единица цикла 5)"}
PEEK = "исследовательская, после просмотра dev-диагностики (толкование (114)): точка видна до регистрации, первая цифра — потолок"
ML_ONLY = "смешивание ML-каналов; эконометрическая часть h22 вклада не показала"


def sha12(h: int) -> str:
    return hashlib.sha256(IO.unit_path(h).read_bytes()).hexdigest()[:12]


def vs_l(u: dict) -> str:
    """h5: итог цикла против LightGBM L на dev — отдельной строкой (карточка разд. 3): М17, разность %, p DM."""
    r = T.vs_series(u, u["col"]["ll"])
    return f"Гибрид против L (`T3S2.R2` + КЛ1) на dev: М17 F {r['m17_alt']:.4f}, L {r['m17_base']:.4f}, {100 * r['adv']:+.2f} % (плюс — F лучше), p DM {r['p_dm']:.3f}."


def verdict(h: int, u: dict, a: dict) -> str:
    d, m = a["dec"], {k: v["m17"] for k, v in u["scores"].items()}
    f = d["f"]
    if f == "B0":
        txt = f"ни одна ступень не принята: **F ≡ B0** ({BASE[h]}), М17 dev {m['B0']:.4f}; строки лестницы справочные."
    else:
        mark = f" **Пометка: {PEEK}.**" if f in T.FIX_NOTE.values() else ""
        way = ("путь «улучшение»: R1 (а)–(е) против B0" + ("; путь упрощения (42) против ANC пройден целиком" if h == 5 and len(d["passers"]) == 3 else "")) if d["path"] == "улучшение" \
            else "путь «упрощение» (42): против ANC"
        txt = (f"**принят F = {f}** ({way}); М17 dev {m[f]:.4f} против B0 {m['B0']:.4f} ({100 * (1 - m[f] / m['B0']):+.2f} %). "
               f"Точная по (92): **{d['exact']}**; простая: **{d['simple']}**.{mark}")
    c2 = u["c2"]
    k2 = (f" к2 (19 перестановок блоками по 22): p = {c2['p']:.3f}, не хуже F — {c2['n_le']} из 19; к2 в (а)–(е) не входит, печатается рядом"
          + ("; **p к2 ≥ 0,10: при строгом чтении «p < 0,10» контроль к2 не пройден** (ступень принята по R1 (а)–(е), как в C7)." if c2["p"] >= 0.10 - 1e-12 else ".") if c2 else " к2 не считался (F ≡ B0).")
    return f"**Итог.** {txt}{k2} к1 (`C1k`) М17 dev {m['C1k']:.4f}. Ориентир цели {GOAL[h]:.3f} — решение только по full."


def remarks(h: int, u: dict, a: dict) -> list:
    d, rows, out = a["dec"], a["rows"], []
    if h == 1 and d["s1"] == "HH½":
        out.append("Равный пул гибридов; обучаемый вес пользы не показал (HH не принят: R1 против B0 не пройдена). HHi над принятым S1′ не принят.")
    if h == 22 and d["s1"] in ("P22", "M22"):
        hk = rows.get("HK22")
        out.append(ML_ONLY + "." if (hk is None or not hk["pass"]) else "HK22 (якорь к HAR-C h22) принят: эконометрическая часть вклад показала.")
        out.append("Риск переноса (просмотр, не для выбора): X `T2S2.K3` на full хуже L (ARH8 разд. 5); решение — только dev (70).")
        m = {k: v["m17"] for k, v in u["scores"].items()}
        if m["P22"] > m["B0"]:
            out.append(f"Наблюдение: P22 (якорь L → M, w ∈ [0, 1], процедура R с оператором S_i) на dev хуже B0 на {100 * (m['P22'] / m['B0'] - 1):.2f} % (М17 {m['P22']:.4f} против {m['B0']:.4f}), "
                       f"хотя w = 1 без S_i даёт M22 ({m['M22']:.4f}); ожидание карточки — P22 ≈ M22. Причина не расследована: код `t4c8` заморожен ((118)), правка — новым листом.")
    if h == 5 and d["f"] == "P5½":
        out.append("P5½ в (114) не названа, но оракул F⁰ → L (ARH8 разд. 2.2) видел dev до регистрации: первая цифра — потолок. Плацебо P5½p использует устаревший L на 252 сессии и заметно слабее F⁰: контроль (е) пройден легко.")
    return out


def md_h(h: int, u: dict, a: dict, ph: dict, n: dict) -> list:
    d, rows = a["dec"], a["rows"]
    r1 = T.r1_table(h, rows, ph)
    sers = ["B0", "F", *rows]
    out = [f"## h = {h}", "", verdict(h, u, a), "", f"Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31. Пар dev в реестре: {len(LD.registered(h))}. Хэш единицы: {sha12(h)}.", "",
           f"### {h}.1 База B0 = {BASE[h]}; М17 dev рядов цикла", T.md(pd.DataFrame([{"ряд": k, "М17": v["m17"], "D1": v["d1"]} for k, v in u["scores"].items()]), 4), "",
           f"### {h}.2 R1 (а)–(е), p = 0,10: adv — преимущество к базе; (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) зерно 42, (е) контроли карточки; p_holm_72 — Холм m = {n['всего']}, справочно",
           T.md(r1, 4), "", T.ctl_lines(rows), ""]
    k = 3
    if h == 5:
        out += [f"### {h}.{k} Путь упрощения (42)/(87) против ANC: ANC → ANC-L → ANC-Ly → P5½ до первого непрошедшего (потеря ≤ 0,5 %, верхняя граница 90 % ≤ 1,0 %); отрицательная потеря — ступень точнее ANC",
                T.md(T.simp_table(a["simp"], rows), 4), "", f"Простая версия — последний прошедший: {d['simple']}; точная по (92) — наименьшая М17 dev среди принятых процедурой (улучшение R1 или (42)): {d['exact']}. {vs_l(u)}", ""]
        k += 1
    out += [*[x + " " for x in remarks(h, u, a)], "", f"### {h}.{k} По годам (М17 года, dev)", T.md(T.years_table(u, sers), 4), "",
            f"### {h}.{k + 1} По бумагам (QLIKE dev): B0, F, разность %", T.md(T.tick_table(u), 4), "",
            f"### {h}.{k + 2} Диагностика `RFit` (процедура R, w по годам; по месяцам — `C8_RFIT.csv`): θ = 0 — право отказа", T.md(T.rfit_summary(T.rfit_rows(u)), 3), ""]
    return out


def outputs(out_dir=IO.OUT) -> dict:
    us = {h: T.load_unit(h, out_dir) for h in LD.HS}
    res = {h: RD.accepted_by_rules(us[h]) for h in LD.HS}
    for h in LD.HS:
        if res[h]["dec"]["f"] != us[h]["f_name"]:
            raise RuntimeError(f"h{h}: решение по R1 ({res[h]['dec']['f']}) ≠ итог бегуна ({us[h]['f_name']})")
    n = T.n_dev()
    ph = T.holm_all({h: res[h]["rows"] for h in LD.HS}, n["всего"])
    acc = {h: res[h]["dec"]["f"] for h in LD.HS}
    pmin = min(ph.values())
    body = ["# Гибрид (команда 4), цикл 8, h = 1, 5, 22: счёт dev на шкале О (якорь между рядами, пулы без параметров, путь упрощения (42))", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние ((70)); карточки `C8_CARD_h{{1,5,22}}.md`; пары зарегистрированы до счёта: {n['первая']} + {n['.r2']} (`.r2`, (118)), "
            f"N Холма = {n['всего']}. Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено); все числа SBER — потолок. Принято на dev: "
            + ", ".join(f"h{h}: {f}" for h, f in acc.items() if f != "B0") + (". " if any(f != "B0" for f in acc.values()) else "ничего. ")
            + "Точки HH½ (h1) и M22 (h22) — " + PEEK + f". Принятие — по R1 (p = 0,10, (70)); по Холму m = {n['всего']} наименьший p_holm_72 среди девяти ступеней — {pmin:.3f}"
            + (" (ни одна ступень не значима по Холму)" if pmin >= 0.05 else "") + ". FIX не выпускается: выпуск R8 — интегратор после независимой проверки.", ""]
    for h in LD.HS:
        body += md_h(h, us[h], res[h], ph, n)
    cat = lambda f: pd.concat([f(h) for h in LD.HS])  # noqa: E731
    return {"C8_DEV.md": "\n".join(body) + "\n", "C8_R1.csv": cat(lambda h: T.r1_table(h, res[h]["rows"], ph)).to_csv(index=False),
            "C8_SIMP.csv": T.simp_table(res[5]["simp"], res[5]["rows"]).to_csv(index=False), "C8_YEARS.csv": cat(lambda h: T.years_table(us[h], ["B0", "F"])).to_csv(index=False),
            "C8_TICK.csv": cat(lambda h: T.tick_table(us[h])).to_csv(index=False), "C8_RFIT.csv": cat(lambda h: T.rfit_rows(us[h])).to_csv(index=False)}


def sync(out: dict, check: bool, doc=DOC) -> list:
    """check — только чтение; иначе пишет новые файлы, существующий с иным содержимым — в список расхождений (перезаписи нет)."""
    bad = []
    for name, s in out.items():
        p = doc / name
        old = p.read_text(encoding="utf-8") if p.exists() else None
        if old is None and not check:
            p.write_text(s, encoding="utf-8")
        elif old != s:
            bad.append(name)
    return bad


def main(argv: list) -> None:
    from models_v2.gl3v.t4c8 import rep_full

    flags = [a for a in argv if a.startswith("-")]
    rest = [a for a in argv if not a.startswith("-")]
    if len(flags) != 1 or flags[0] not in ("--write", "--check") or len(rest) > 1 or (rest and rest[0] not in ("dev", "full")):
        raise SystemExit(__doc__)
    part, chk = (rest[0] if rest else None), flags[0] == "--check"
    out = {}
    for k, fn in {"dev": outputs, "full": lambda: rep_full.outputs(chk)}.items():
        if part in (None, k):
            out.update(fn())
    bad = sync(out, chk)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
