"""Таблица 3 (а) прогресс циклов гибрида C1–C7 и (б) ступени ANC h5 и LIN h1 цикла 7 (Ж-318 п. 6)."""

from __future__ import annotations

import re

from .render import Section
from .src import DASH, P, OtdError, Src, fmt, fp, need, num, release
from .t1 import roles

T4 = P + "T4/"
# цикл -> файлы правила R1 (по одному на группу горизонтов); C2 разложен по горизонтам
CYCLES = {1: ["C1/C1_R1.csv"], 2: ["C2/C2H1_R1.csv", "C2/C2_R1.csv", "C2/C2H22_R1.csv"], 3: ["C3/C3_R1.csv"],
          4: ["C4/C4_R1.csv"], 5: ["C5/C5_R1.csv"], 6: ["C6/C6_R1.csv"]}
C7_R1, C7_DEV, C7_FULL = T4 + "C7/C7_R1.csv", T4 + "C7/C7_DEV.md", T4 + "C7/C7_FULL.md"
C7_STATS, C7_RFIT = T4 + "C7/C7_FULL_STATS.csv", T4 + "C7/C7_RFIT.csv"
C8_R1, C8_DEV = T4 + "C8/C8_R1.csv", T4 + "C8/C8_DEV.md"
F_FIX5 = P + "FIX/FIX_h5.json"
COLS_A = ["Цикл", "h", "Шкала", "Метрика dev", "Строк правила R1", "Что проверялось", "Что принято", "Принято ступеней",
          "F dev до", "F dev после", "Примечание", "Источник"]


def _scale(src: Src, n: int, g: list) -> str:
    if "scale" in g[0]:
        return g[0]["scale"]
    m = re.search(r"на шкале ([ОС])", src.text(T4 + f"C{n}/C{n}_DEV.md").split("\n")[0])
    return m.group(1) if m else DASH


def _group(rows: list) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault((r.get("scale", ""), r["h"]), []).append(r)
    return out


def _cycle_rows(src: Src, n: int, f: str) -> list:
    rows = src.csv(T4 + f)
    met = "m17" if "m17_base" in rows[0] else "d1"
    out = []
    for (_, h), g in _group(rows).items():
        acc = [r for r in g if r["accepted"] == "True"]
        before = g[0][f"{met}_base"]
        after = acc[-1][f"{met}_alt"] if acc else before
        names = ", ".join(r["name"] + ("" if r["role"] in ("cand", "step") else f" ({r['role']})") for r in g)
        out.append([f"C{n}", h, _scale(src, n, g), "М17" if met == "m17" else "D1", str(len(g)), names,
                    ", ".join(r["name"] for r in acc) or "ничего", str(len(acc)), fmt(before), fmt(after),
                    "F ≡ B0 (ступени не приняты)" if not acc else "", T4 + f])
    return out


def c7_outcome(src: Src, h: int) -> dict:
    """Итог цикла 7 по h из `C7_DEV.md` («**Итог.**» раздела h): принятая ступень, F dev, B0 dev, текст."""
    lines = src.lines(C7_DEV)
    i = next((k for k, ln in enumerate(lines) if re.match(rf"## h = {h}\b", ln)), None)
    j = next((k for k in range((i or 0) + 1, len(lines)) if lines[k].startswith("**Итог.**")), None) if i is not None else None
    if j is None:
        raise OtdError(f"C7_DEV.md: нет «Итог» раздела h = {h}")
    t = lines[j]
    acc = re.search(r"принята ступень (\w+)", t)
    f = re.search(r"М17 dev ([0-9.]+)", t)
    b0 = re.search(r"против B0 ([0-9.]+)", t)
    if not f:
        raise OtdError(f"C7_DEV.md h={h}: в итоге нет М17 dev")
    return {"acc": acc.group(1) if acc else None, "F": fmt(f.group(1)), "B0": fmt((b0 or f).group(1)), "line": j + 1,
            "text": t.replace("**Итог.**", "").split("; Λ")[0].strip()}


def c8_outcome(src: Src, h: int) -> dict:
    """Итог цикла 8 по h из `C8_DEV.md` («**Итог.**» раздела h): принятая ступень F, М17 dev F и B0, текст (до «Точная по (92)»)."""
    lines = src.lines(C8_DEV)
    i = next((k for k, ln in enumerate(lines) if re.match(rf"## h = {h}\b", ln)), None)
    j = next((k for k in range((i or 0) + 1, len(lines)) if lines[k].startswith("**Итог.**")), None) if i is not None else None
    if j is None:
        raise OtdError(f"C8_DEV.md: нет «Итог» раздела h = {h}")
    t = lines[j]
    acc = re.search(r"принят F = ([^\s*]+)\*\*", t)
    v = re.search(r"М17 dev ([0-9.]+) против B0 ([0-9.]+)", t)
    if not v:
        raise OtdError(f"C8_DEV.md h={h}: в итоге нет «М17 dev … против B0 …»")
    return {"acc": acc.group(1) if acc else None, "F": fmt(v.group(1)), "B0": fmt(v.group(2)), "line": j + 1,
            "text": t.replace("**Итог.**", "").split(" Точная по")[0].strip()}


def cn_outcome(src: Src, n: int, h: int) -> dict:
    """Итог цикла n (8–10) по h из `C<n>_DEV.md` («**Итог.**» раздела h): принятая ступень F, М17 dev F и B0 (если назван), текст (до «Точная по»)."""
    lines = src.lines(T4 + f"C{n}/C{n}_DEV.md")
    i = next((k for k, ln in enumerate(lines) if re.match(rf"## h = {h}\b", ln)), None)
    j = next((k for k in range((i or 0) + 1, len(lines)) if lines[k].startswith("**Итог.**")), None) if i is not None else None
    if j is None:
        raise OtdError(f"C{n}_DEV.md: нет «Итог» раздела h = {h}")
    t = lines[j]
    acc = re.search(r"принят F = ([^\s*]+)\*\*", t)
    v = re.search(r"М17 dev ([0-9.]+) против B0 ([0-9.]+)", t)
    one = re.search(r"М17 dev ([0-9.]+)", t)
    f, b0 = (v.group(1), v.group(2)) if v else ((one.group(1),) * 2 if one else (None, None))
    return {"acc": acc.group(1) if acc else None, "F": fmt(f), "B0": fmt(b0), "line": j + 1,
            "text": t.replace("**Итог.**", "").split(" Точная по")[0].strip()}


def _release_cycles(src: Src) -> str:
    """Какие циклы вошли в выпуск FIX: номер выпуска и каналы — из манифестов, не литералом. Для R10 — прежняя формулировка (закрытый отчёт не меняется)."""
    rel = release(src)
    if rel <= 10:
        return f"в выпуск FIX R{rel} входят цикл 10 (h1: HG) и цикл 9 (h5, h22); в R{rel - 1} на h1 был цикл 8"
    got = []
    for h in (1, 5, 22):
        hy = src.json(P + f"FIX/FIX_h{h}.json").get("hybrid") or {}
        m = re.match(r"T4C(\d+)H", hy.get("id", ""))
        if not m:
            raise OtdError(f"FIX_h{h}.json: у канала гибрида нет номера цикла (id {hy.get('id')!r})")
        got.append(f"h{h} — цикл {m.group(1)} ({hy['stage']})")
    return f"в выпуск FIX R{rel} входят каналы: {'; '.join(got)} (номера циклов — из блока `hybrid` манифестов; цикл 11 и позже — раздел (в2))"


def cycles(src: Src) -> Section:
    rows = []
    for n in range(1, 7):
        for f in CYCLES[n]:
            rows += _cycle_rows(src, n, f)
    r1 = src.csv(C7_R1)
    for h in (1, 5, 22):
        o = c7_outcome(src, h)
        g = [r for r in r1 if r["h"] == str(h)]
        pas = ", ".join(r["name"] for r in g if r["accepted"] == "True")
        note = f"R1 против F⁰ прошли: {pas or 'никто'}. " + o["text"]
        rows.append(["C7", str(h), "О", "М17", str(len(g)), ", ".join(r["name"] + ("" if r["role"] == "step" else f" ({r['role']})") for r in g),
                     o["acc"] or "ничего", "1" if o["acc"] else "0", o["B0"], o["F"], note, f"{C7_R1}; {C7_DEV}:{o['line']}"])
    for n in (8, 9, 10):  # циклы 8–10 (введены с выпуска R9) одним правилом (R1 «pass» против B0; итог раздела h в `C<n>_DEV.md`)
        rn = src.csv(T4 + f"C{n}/C{n}_R1.csv")
        for h in (1, 5, 22):
            o = cn_outcome(src, n, h)
            g = [r for r in rn if r["h"] == str(h)]
            if not g and n == 8:
                raise OtdError(f"C8_R1.csv: нет строк h = {h}")
            pas = ", ".join(r["name"] for r in g if r["pass"] == "True")
            rows.append([f"C{n}", str(h), "О", "М17", str(len(g)), ", ".join(r["name"] for r in g) or DASH, o["acc"] or "ничего", "1" if o["acc"] else "0", o["B0"], o["F"],
                         (f"R1 (а)–(е) против B0 прошли: {pas or 'никто'}. " if g else "кандидатов на ступень нет. ") + o["text"], f"{T4}C{n}/C{n}_R1.csv; {T4}C{n}/C{n}_DEV.md:{o['line']}"])
    return Section("(а) Прогресс циклов гибрида C1–C10 по горизонтам",
                   COLS_A, rows, key=3, tag="(а) циклы",
                   note="F dev до — М17 (в цикле 1 — D1) базы первой строки правила R1 группы; после — результат последней принятой ступени. "
                        "Шкалы С и О не сопоставимы: сравнивать только внутри строки. Цикл 7: «до» — B0 (ворота замены), «после» — F по итогу `C7_DEV.md`; "
                        f"циклы 8–10: «до» — B0, «после» — принятый F по итогу `C<n>_DEV.md`, «Что принято» — F цикла; {_release_cycles(src)}. Статус независимой проверки циклов в этой таблице не печатается: он берётся из реестра `VERIFY_STATUS_ITOG.csv` (отчёт владельцу, раздел (в3)).")


COLS_B = ["Ступень", "h", "Статус на dev", "М17 dev ступени", "М17 dev базы R1 (F⁰)", "М17 dev B0 (ворота замены)", "Δ dev к F⁰, % (плюс — лучше)",
          "p по R1 (DM, dev)", "Лет лучше (dev)", "Бумаг лучше (dev)", "М17 full ступени", "М17 full базы (B0)", "Δ full, % (плюс — лучше)",
          "p DM full", "p бутстрапа full", "p Холма full", "Лет лучше (full)", "Бумаг лучше (full)", "Доля отказов θ = 0", "Источник"]


def anc_lin(src: Src) -> Section:
    r1, fs, rf, fx = src.csv(C7_R1), src.csv(C7_STATS), src.csv(C7_RFIT), src.json(F_FIX5)
    full_txt = src.text(C7_FULL)
    rows = []
    for name, h in (("ANC", 5), ("LIN", 1)):
        r = need(r1, "C7_R1", name=name, h=h)
        o = c7_outcome(src, h)
        taken = o["acc"] == name
        status = "принята на dev" if taken else ("прошла R1 против F⁰, но не прошла ворота замены против B0: не принята" if r["accepted"] == "True" else "не принята")
        th = need(rf, "C7_RFIT", run=name, h=h)
        theta = f"{fmt(num(th['theta0_share']) * 100, 1)} % ({th['active']} активных месяцев из {th['months']})"
        if taken:
            if h != 5:
                raise OtdError("C7: полный расчёт принятой ступени задан только для h = 5 (ANC)")
            st = need(fs, "C7_FULL_STATS", h=h, base="H")
            hc = roles(fx, "HAR-C", 5)["rec"]  # база цикла 7 — HAR-C манифеста; B0 гибрида h5 в выпусках R9 и позже — гибрид цикла 8, не ANC: сверка ANC с B0 манифеста снята
            if abs(num(st["m17_base"]) - hc["m17_full_cal"]) > 6e-5:
                raise OtdError("C7_FULL_STATS (база H) не совпала с HAR-C манифеста FIX h5")
            full = [fmt(st["m17_F"]), fmt(st["m17_base"]), fmt(st["adv_pct"], 3), fp(st["p_nw"]), fp(st["p_boot"]), fp(st["p_holm"]),
                    f"{st['years_better']} из {st['n_years']}", f"{st['n_better']} (хуже: {st['n_worse']})"]
        else:
            if "full для непринятых ступеней не считался" not in full_txt:
                raise OtdError("C7_FULL.md: нет пометки, что full для непринятых ступеней не считался")
            full = ["не считалось (ступень не принята, full — только принятое на dev)"] + [DASH] * 7
        rows.append([name, str(h), status, fmt(r["m17_alt"]), fmt(r["m17_base"]), o["B0"], fmt(num(r["adv"]) * 100, 3), fp(r["p_dm"]),
                     r["years_better"], r["tickers_better"], *full, theta, f"{C7_R1}; {C7_DEV}:{o['line']}; {C7_RFIT}; {C7_STATS}; {F_FIX5}"])
    return Section("(б) Ступени ANC (h = 5) и LIN (h = 1) цикла 7: dev и full",
                   COLS_B, rows, key=2, tag="(б) ANC и LIN",
                   note="Δ dev — преимущество ступени к базе правила R1 (F⁰ — ядро: HAR-J + КЛ1 на h1, HAR-C + КЛ1 на h5); p по R1 — односторонний DM на dev. "
                        "На full — только принятое на dev: Δ, p DM, p бутстрапа, p Холма — против B0 (резерв HAR-C); окно dev — 2018–2021, 17 бумаг. "
                        "Доля отказов θ = 0 — доля активных месяцев, где процедура R выбрала нулевую поправку (право отказа; `C7_RFIT.csv`).")
