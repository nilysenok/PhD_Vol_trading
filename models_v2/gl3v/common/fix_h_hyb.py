"""Р7-FIX8 / Р7-R9: канал гибрида в манифесте FIX — три горизонта; толкования (114), (118), (120), (122), (124). Заменяет `fix_h_s7` (R7: h5 = C7 ANC).

Выпуск R12 (Р9-R12, (134)): канал (точная) не меняется; блок `hybrid.simple` — у всех трёх h: простая версия гибрида — кандидат абляции `T4/ABL`, выбранный правилом (134)
(`fix_h_abl`: наибольшее сокращение атомов, при равенстве наименьшая потеря dev, ворота (131) да; ряд — `T4ABLH<h>.full_h<h>.parquet`, столбец `lnf_<id>`, база — `lnf_BASE` = простая версия R11:
h1 — HGT, h5 — F5s, h22 — HS22ss). Вердикт — строка реестра `ABL h<h> <id>`; нет строки — отказ. Прежние простые R11 (F5s, HS22ss) остаются базой абляции, отдельным блоком не хранятся.
Выпуск R11 (Р8-R11, (131)): h1 — цикл 12, HGT = деревья LightGBM над HH½ с входом ℓ5 = ln P5½ − ln HH½ (проверен, `VERIFY_C12`; HGT принят правилом R1 против HG, в R10 h1 был HG цикла 10); h5 — цикл 9, F5c = ⅔ ln P5½ + ⅓ ln HH½; h22 — цикл 9, HS22 = ⅔ ln M22 + ⅓ ln P5½.
Роль «простая» гибрида — блок `hybrid.simple` (только h5 и h22): h5 — F5s (цикл 12, упрощение (42) против F5c), h22 — HS22ss (цикл 12, против HS22); у h1 простой нет (HGMb не принята правилом 3, HGT принят). Точная и рекомендованная канала — сам канал (F5c, HS22, HGT).
Выпуск R10: h1 — цикл 10, HG = деревья LightGBM над HH½ (проверен, `VERIFY_C10`; (125): HG входит в R10; в R9 h1 был HH½ цикла 8); h5 — цикл 9, F5c = ⅔ ln P5½ + ⅓ ln HH½; h22 — цикл 9, HS22 = ⅔ ln M22 + ⅓ ln P5½.
Все пулы цикла 9 — без параметров, принятые на dev (`t4c8/run_full.py`, `t4c9/full9.py`). Ряд full — `T4C<c>H<h>.F.full_h<h>.parquet` (2017–2025, ключи FIX), dev-единица — `T4C<c>H<h>.unit_h<h>_O.pkl`.
Гибрид не версия самостоятельной модели, поэтому в `versions` его нет: блок `hybrid` манифеста FIX_h<h>.json.

Блок называет ряд и столбцы сам (`frame`): потребители (`stat`, `cov`, `tab3`, `dx5`, `otd`) читают файл и столбцы из манифеста, констант id канала у них нет (одно определение канала).
`frame.forecast` — ln F гибрида, `frame.base` — ln базы B0 (h1 — D1 над L, цикл 4; h5 — P5½ цикла 8; h22 — M22 цикла 8), `frame.ref` — справочный ряд (только если он есть в файле ряда).
Статус независимой проверки канала — реестр вердиктов `VERIFY_STATUS_ITOG.csv` (обе строки: full и dev-единица); нет строки — вердикт отчёта проверяющего с отображением слов `fix_h_ver.MAP`; нет и его — «ждёт проверки (R9)».
Версии без вердикта «воспроизведено» / «с замечаниями» в канал не включаются: блок отказывает (`problems`), заморозка не пишется.
"""
from __future__ import annotations

import hashlib

from ..m7z import frz
from . import fix_h_abl as ABL
from . import fix_h_src as S
from . import fix_h_ver as V

T4 = S.DATA / "T4"
HS = (1, 5, 22)
LAST = 2025
CYCLE = {1: 12, 5: 9, 22: 9}  # цикл, из которого взят канал горизонта в выпуске R11 (h1 — HGT цикла 12, h5 и h22 — цикл 9, как в R9 и R10)
RECIPE = {1: "HGT", 5: "F5c", 22: "HS22"}
FORM = {1: "ln HH½ + Σ η f_k(x̃) (HGT: деревья LightGBM gamma над HH½, init_score = ln HH½, 13 входов HG + ℓ5 = ln P5½ − ln HH½ — всего 14 столбцов в кадре, число деревьев ∈ {0; 50; 100; 200; 400} под процедурой R; HH½ = ½ ln B0 + ½ ln LIN — гибрид h1 цикла 8)",
        5: "⅔ ln P5½ + ⅓ ln HH½ (P5½ = ½ ln F⁰ + ½ ln L — гибрид горизонта 5 цикла 8, HH½ — гибрид горизонта 1 цикла 8 на дату d; пул без параметров)",
        22: "⅔ ln M22 + ⅓ ln P5½ (M22 = ½ ln X + ½ ln L — гибрид горизонта 22 цикла 8, P5½ — гибрид горизонта 5 цикла 8 на дату d; пул без параметров)"}
BASE = {1: ("lb0", "B0 = HG (гибрид h1 цикла 10, `T4C10H1.F`; в ряду цикла 12 совпадает с HG побитно)"), 5: ("lb0", "B0 = P5½ (гибрид h5 цикла 8, `T4C8H5.F`)"), 22: ("lb0", "B0 = M22 (гибрид h22 цикла 8, `T4C8H22.F`)")}
REF = {}  # справочные ряды R8 (h5: резерв HAR-C) в рядах цикла 9 отсутствуют; блок `frame.ref` не пишется
SPECIAL = {1: "принята по R1 на dev (114), исследовательская, после просмотра dev-диагностики Р7-ARH12: точка HGT и вход ℓ5 (выбран из 6 вариантов) известны до регистрации; первая цифра — потолок; контроль к1 вырожден (ℓ5 ≡ 0 ≡ HG), вклад ℓ5 доказывают к2 и сдвиг 252 (VERIFY_C12)",
           5: "принята по R1 на dev (114), исследовательская, после просмотра dev-диагностики Р7-ARH9: точка F5c известна до счёта; на full F5c хуже B0 — оговорка (122), выбор только по dev (70)",
           22: "принята по R1 на dev (114), исследовательская, после просмотра dev-диагностики Р7-ARH9: точка HS22 известна до счёта; смесь прогнозов разных горизонтов (прогноз горизонта 22 из горизонта 5 на дату d), оговорка проверки (122)"}
DOCS = {1: ("docs/otchety/gl3v/T4/C12/C12_DEV_V2.md", "docs/otchety/gl3v/T4/C12/C12_FULL_V2.md", "docs/otchety/gl3v/T4/C12/C12_FULL_V2.csv"),
        5: ("docs/otchety/gl3v/T4/C9/C9_DEV.md", "docs/otchety/gl3v/T4/C9/C9_FULL.md", "docs/otchety/gl3v/T4/C9/C9_FULL.csv"),
        22: ("docs/otchety/gl3v/T4/C9/C9_DEV.md", "docs/otchety/gl3v/T4/C9/C9_FULL.md", "docs/otchety/gl3v/T4/C9/C9_FULL.csv")}
R11_FORM = {1: "HGT (канал h1, `T4C12H1.F`): " + FORM[1],  # база абляции R12 — рецепты R11: h1 — HGT, h5 — F5s, h22 — HS22ss
            5: "F5s = ⅔ (½ ln F⁰ + ½ ln L[`T3S4.h5.S1`, КЛ1]) + ⅓ ln HH½(d) (простая версия R11, упрощение (42) против F5c)",
            22: "HS22ss = ⅔ (½ ln X[`T2S4.Kc`, КЛ0] + ½ ln L[`T3c3.F3`]) + ⅓ ln P5½s(d), P5½s = ½ ln F⁰ + ½ ln L[`T3S4.h5.S1`] (простая версия R11, упрощение (42) против HS22)"}
BASE_SIMPLE = {1: "B0 = HGT (канал h1, `T4C12H1.F`; столбец lnf_BASE ряда абляции)", 5: "B0 = F5s (простая версия R11, `T4C12H5.F5s`; столбец lnf_BASE ряда абляции; точная h5 — F5c)",
               22: "B0 = HS22ss (простая версия R11, `T4C12H22.HS22ss`; столбец lnf_BASE ряда абляции; точная h22 — HS22)"}
ABL_DOCS = ("docs/otchety/gl3v/T4/ABL/ABL.md", "docs/otchety/gl3v/T4/ABL/ABL_TABLE.csv", "docs/otchety/gl3v/VERIFY_ABL.md")
VERIFIED = {1: ("VERIFY_C12.md", "HGT: ряды dev и full побитно (потоки 1 и 2), полный пересчёт 39 488 строк; к1 вырожден (≡ HG) — замечание проверки, вклад ℓ5 — к2 и сдвиг 252", "воспроизведено с замечаниями"),
            5: ("VERIFY_C9.md", "F5c: ряды dev и full побитно; М17 full хуже B0 — оговорка проверки", "воспроизведено с замечаниями"),
            22: ("VERIFY_C9.md", "HS22: ряды dev и full побитно; смесь прогнозов разных целей — оговорка проверки", "воспроизведено с замечаниями")}
OK = ("воспроизведено", "с замечаниями")


def prefix(h: int, simple: bool = False) -> str:
    return f"T4ABLH{h}" if simple else f"T4C{CYCLE[h]}H{h}"  # простая версия R12 — ряд абляции `T4ABLH<h>` (`fix_h_abl`)


def sname(h: int, simple: bool = False) -> str:
    """Имя ряда в id: у канала — `F`, у простой версии R12 — выбранный правилом (134) кандидат абляции (`A_L`, `HH_B`, `P_F0`)."""
    return (ABL.select(h) or {"id": "—"})["id"] if simple else "F"


def files(h: int, simple: bool = False) -> tuple:
    """(ряд full, единица dev) канала h (или его простой версии: файл абляции с рядами всех вариантов)."""
    if simple:
        return T4 / f"{prefix(h, True)}.full_h{h}.parquet", T4 / f"{prefix(h, True)}.unit_h{h}_O.pkl"
    return T4 / f"{prefix(h)}.{sname(h)}.full_h{h}.parquet", T4 / f"{prefix(h)}.unit_h{h}_O.pkl"


def ids(h: int, simple: bool = False) -> tuple:
    return (f"ABL h{h} {sname(h, True)}",) if simple else (f"{prefix(h)}.F.full_h{h}", f"{prefix(h)}.unit_h{h}_O")


def verify(h: int, rows: list | None = None, simple: bool = False) -> dict:
    """Реестр вердиктов (у канала — обе строки: full и dev-единица; у простой версии — строка `ABL h<h> <id>`) → отчёт проверяющего (с отображением слов `fix_h_ver.MAP`) → «ждёт проверки (R9)»."""
    if simple:
        return ABL.verify(h, sname(h, True), rows)  # запасного отчёта нет: без строки реестра блок отказывает
    st = V.registry_status(V.read_registry() if rows is None else rows, ids(h, simple))
    if st is None:
        doc, txt, word = VERIFIED[h]
        st = {"status": V.MAP[word], "refs": [f"{doc}: {prefix(h)} ({RECIPE[h]}): {txt} — {word}"]}
    return st


def frame_spec(h: int, simple: bool = False) -> dict:
    base = ("lnf_BASE", BASE_SIMPLE[h]) if simple else BASE[h]
    spec = {"file": frz.rel(files(h, simple)[0]), "target": "y", "forecast": f"lnf_{sname(h, True)}" if simple else "lnf", "log": True, "base": {"col": base[0], "label": base[1]}}
    if h in REF:
        spec["ref"] = {"col": REF[h][0], "label": REF[h][1]}
    return spec


def frame(b: dict, which: str = "f", last: int = LAST, root=S.ROOT):
    """Кадр (date, ticker, rv, f) канала по блоку `hybrid`: `which` — «f» (гибрид), «base» (B0) или «ref» (справочный); f = exp(ln F), строки после `last` не материализуются, годы 2017–`last`. `which = "ref"` при отсутствии `frame.ref` — None (опорной строки нет; Р7-R9b, (125) Б3)."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    fr = b["frame"]
    if which not in ("f", "base") and which not in fr:
        return None  # опорного ряда у канала нет (R9: h5 — цикл 9, резерв по (67) — F последнего цикла): строка не печатается
    col = fr["forecast"] if which == "f" else fr[which]["col"]
    d = pd.read_parquet(root / fr["file"], columns=["date", "ticker", fr["target"], col], filters=[("date", "<=", pd.Timestamp(f"{last}-12-31"))])
    out = pd.DataFrame({"date": pd.to_datetime(d["date"]), "ticker": d["ticker"], "rv": d[fr["target"]].to_numpy(), "f": np.exp(d[col].to_numpy()) if fr["log"] else d[col].to_numpy()})
    return out[out["date"].dt.year.between(2017, last)].reset_index(drop=True)


def label(b: dict) -> str:
    """Подпись канала для таблиц (по (47): гибрид принят на dev — не резерв)."""
    return f"{b['id']}: {b['stage']} = {b['form']}; ключи FIX; {b['special']}"


def _numbers(h: int, fr: dict | None = None, simple: bool = False) -> dict:
    """М17 dev / full гибрида и базы B0 из ряда (`stat.core`, окна STAT: dev t⁺ ≤ 2021, full 2017–2025); обучения нет. `fr` — описание канала из замороженного манифеста (`--check`), иначе из кода."""
    from ..common import m17  # noqa: PLC0415
    from ..stat import core  # noqa: PLC0415

    b = {"frame": fr or frame_spec(h, simple)}
    new, old = [frame(b, "f")], [frame(b, "base")]
    out = {}
    for w in ("dev", "full"):
        L = core.pair_losses(new, old, h, w)
        q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
        out |= {f"m17_{w}": float(q["a"]), f"m17_{w}_b0": float(q["b"]), f"n_rows_{w}": int(len(L))}
    out["source"] = f"пересчёт из ряда {b['frame']['file']} (f = exp(lnf); окна STAT: dev t⁺ ≤ 2021, full 2017–2025); обучения нет"
    return out


def _code_group(h: int, simple: bool = False) -> dict:
    fs = sorted((S.ROOT / f"models_v2/gl3v/{'t4abl' if simple else f't4c{CYCLE[h]}'}").glob("*.py"))
    return {frz.rel(f): frz.sha_of(f) for f in S.closure(fs)}


def _simple_text(h: int, sel: dict) -> tuple:
    r = sel["row"]
    prov = ABL.provenance(h, sel)
    form = f"{R11_FORM[h]}; вариант абляции {sel['id']}: {r['text']}"
    special = (f"упрощение по правилу (134) из кандидатов `VERIFY_ABL`, поодиночке (совместное исключение не принято): сокращение атомов {r['atoms_b']} → {r['atoms']}, потеря М17 dev {float(r['loss_pct']):+.3f} % "
               f"против базы абляции; ворота (131) {'да' if prov['gate']['ok'] else 'нет'}" + (" (формально: база не подтверждена, статус сохранён)" if prov["gate"]["vacuous"] else "")
               + "; исследовательская, после просмотра dev (114): первая цифра — потолок")
    return form, special


def _one(h: int, simple: bool) -> dict:
    """Блок канала (`simple = False`) или его простой версии R12 (`hybrid.simple`); `problems` — причины отказа заморозки."""
    c, nm = prefix(h, simple), sname(h, simple)
    sel = ABL.select(h) if simple else None
    if simple and sel is None:
        return {"id": f"{c}.{nm}", "h": h, "problems": [f"правило (134) не нашло кандидата абляции для h{h}"]}
    pr = [f"нет файла {frz.rel(p)}" for p in files(h, simple) if not p.exists()]
    if pr:
        return {"id": f"{c}.{nm}", "h": h, "problems": pr}
    code, ver = _code_group(h, simple), verify(h, None, simple)
    if ver["status"] not in OK:
        return {"id": f"{c}.{nm}", "h": h, "problems": [f"нет вердикта «воспроизведено» / «с замечаниями» для {'простой версии' if simple else 'канала'} {c}.{nm} в реестре ({ver['status']})"]}
    r = nm if simple else RECIPE[h]
    special, form = _simple_text(h, sel) if simple else (SPECIAL[h], FORM[h])
    dec = (f"(134): простая версия гибрида выбрана правилом из кандидатов абляции (`fix_h_abl`); канал (точная) не меняется; full посчитан для всех вариантов, зарегистрированных до счёта, выбор — только по dev; пары зарегистрированы до счёта — {special}" if simple else
           f"(114), (122): по правилу R1 на dev принята ступень {r} — {special}; full посчитан только для принятого, повторный выбор по full запрещён (Ж-315 п. 17); пары зарегистрированы до счёта")
    out = {"id": f"{c}.{nm}", "h": h, "stage": r, "form": form, "special": special, "kl": "KL0", "role": "hybrid_simple" if simple else "hybrid", "model": "Гибрид", "decision": dec,
           "numbers": _numbers(h, None, simple), "frame": frame_spec(h, simple), "series": {frz.rel(p): frz.sha_of(p) for p in files(h, simple)}, "docs": list(ABL_DOCS if simple else DOCS[h]),
           "registry": [f"ABL h{h} {nm}", f"{c}.{nm}"] if simple else [f"{c}.{nm}", f"{c}.{r}", f"{c}.{nm}.full"], "verify": ver,
           "code": code, "code_sha": hashlib.sha256("".join(k + x for k, x in sorted(code.items())).encode()).hexdigest(), "problems": []}
    if simple:
        out["selection"] = ABL.provenance(h, sel)
    return out


def block(h: int) -> dict:
    """Блок `hybrid` для h (канал + вложенный `simple` по правилу (134), R12); `problems` — причины отказа заморозки (в том числе простой версии)."""
    b = _one(h, False)
    if h in HS:
        s = _one(h, True)
        b["simple"] = s
        b["problems"] = list(b["problems"]) + [f"простая версия: {x}" for x in s["problems"]]
    return b


def _check_one(b: dict, h: int, tag: str) -> tuple:
    red = [f"{tag} {b['id']}: ряд {f} изменён или отсутствует" for f, s in b["series"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
    if not red:
        now = _numbers(h, b["frame"])  # канал и столбцы — из манифеста: правка кода после заморозки не меняет проверку закрытого выпуска (класс № 178)
        red += [f"{tag} {b['id']}: {k} {now[k]:.10f} ≠ манифест {b['numbers'][k]:.10f}" for k in ("m17_dev", "m17_full", "m17_dev_b0", "m17_full_b0") if abs(now[k] - b["numbers"][k]) > 1e-12]
    ch = [f for f, s in b["code"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
    return red, ([f"код {tag} {b['id']} изменён после заморозки: {', '.join(ch[:5])}" + (" …" if len(ch) > 5 else "")] if ch else [])


def check(fz: dict, h: int) -> tuple:
    """(красные, предупреждения) по блоку `hybrid` замороженного манифеста (и по вложенному `simple`, R11): sha рядов и числа — красные, код — предупреждение."""
    b = fz.get("hybrid")
    if not b:
        return [f"h{h}: в манифесте нет блока hybrid (канал гибрида, выпуск R8 и позже)"], []
    red, warn = _check_one(b, h, "гибрид")
    if b.get("simple"):
        r2, w2 = _check_one(b["simple"], h, "гибрид (простая)")
        sel = b["simple"].get("selection")
        if sel and (not (S.ROOT / sel["table"]).exists() or hashlib.sha256((S.ROOT / sel["table"]).read_bytes()).hexdigest() != sel["table_sha"]):
            r2.append(f"гибрид (простая) {b['simple']['id']}: таблица выбора {sel['table']} изменена после заморозки (правило (134))")
        red, warn = red + r2, warn + w2
    elif (rel := fz.get("release", 0)) >= 11 and h in ((5, 22) if rel == 11 else HS):
        red.append(f"h{h}: в манифесте R{rel} нет блока hybrid.simple")
    return red, warn
