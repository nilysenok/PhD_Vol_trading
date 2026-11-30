"""Р7-FIX8 / Р7-R9: канал гибрида в манифесте FIX — три горизонта; толкования (114), (118), (120), (122), (124). Заменяет `fix_h_s7` (R7: h5 = C7 ANC).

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
from . import fix_h_src as S
from . import fix_h_ver as V

T4 = S.DATA / "T4"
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
SIMPLE = {5: {"cycle": 12, "recipe": "F5s", "id": "F5s", "base": ("lb0", "B0 = F5c (точная h5, `T4C9H5.F`; в ряду цикла 12 столбец lb0)"),
              "form": "⅔ (½ ln F⁰ + ½ ln L[`T3S4.h5.S1`, КЛ1]) + ⅓ ln HH½(d): упрощение (42) против F5c — одно зерно L и 15 входов вместо трёх зёрен и 23 входов у `T3S2.R2`",
              "special": "упрощение по (42) на dev: потеря М17 0,0556 % к F5c при границе 0,384 % — прошла (VERIFY_C12); на full F5s лучше F5c (−0,378 %), на dev хуже (+0,056 %): оба эффекта ниже MDE; цель 0,600 не достигнута"},
          22: {"cycle": 12, "recipe": "HS22ss", "id": "HS22ss", "base": ("lb0", "B0 = HS22 (точная h22, `T4C9H22.F`; в ряду цикла 12 столбец lb0)"),
               "form": "⅔ (½ ln X[`T2S4.Kc`, КЛ0] + ½ ln L[`T3c3.F3`]) + ⅓ ln P5½s(d), P5½s = ½ ln F⁰ + ½ ln L[`T3S4.h5.S1`] — вход h5 того же выпуска (упрощение (42), шаг 8)",
               "special": "упрощение по (42) на dev: потеря М17 0,0668 % к HS22s при границе 0,2586 % — прошла (VERIFY_C12); на full HS22s и HS22ss хуже B0 = HS22 на 0,051 % и 0,056 % (на dev HS22s точнее на 0,072 %: выигрыш выбора вне окна выбора обратился); эффекты ниже MDE"}}
VERIFIED = {1: ("VERIFY_C12.md", "HGT: ряды dev и full побитно (потоки 1 и 2), полный пересчёт 39 488 строк; к1 вырожден (≡ HG) — замечание проверки, вклад ℓ5 — к2 и сдвиг 252", "воспроизведено с замечаниями"),
            5: ("VERIFY_C9.md", "F5c: ряды dev и full побитно; М17 full хуже B0 — оговорка проверки", "воспроизведено с замечаниями"),
            22: ("VERIFY_C9.md", "HS22: ряды dev и full побитно; смесь прогнозов разных целей — оговорка проверки", "воспроизведено с замечаниями")}
OK = ("воспроизведено", "с замечаниями")


def prefix(h: int, simple: bool = False) -> str:
    return f"T4C{SIMPLE[h]['cycle'] if simple else CYCLE[h]}H{h}"


def sname(h: int, simple: bool = False) -> str:
    """Имя ряда в id: у канала — `F`, у простой версии R11 — её рецепт (`F5s`, `HS22ss`)."""
    return SIMPLE[h]["id"] if simple else "F"


def files(h: int, simple: bool = False) -> tuple:
    """(ряд full, единица dev) канала h (или его простой версии)."""
    return T4 / f"{prefix(h, simple)}.{sname(h, simple)}.full_h{h}.parquet", T4 / f"{prefix(h, simple)}.unit_h{h}_O.pkl"


def ids(h: int, simple: bool = False) -> tuple:
    return f"{prefix(h, simple)}.{sname(h, simple)}.full_h{h}", f"{prefix(h, simple)}.unit_h{h}_O"


def verify(h: int, rows: list | None = None, simple: bool = False) -> dict:
    """Реестр вердиктов (обе строки: full и dev-единица) → отчёт проверяющего (с отображением слов `fix_h_ver.MAP`) → «ждёт проверки (R9)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, ids(h, simple))
    if st is None and simple:
        return V.pending(ids(h, True))  # у простой версии запасного отчёта нет: без строки реестра блок отказывает
    if st is None:
        doc, txt, word = VERIFIED[h]
        st = {"status": V.MAP[word], "refs": [f"{doc}: {prefix(h)} ({RECIPE[h]}): {txt} — {word}"]}
    return st


def frame_spec(h: int, simple: bool = False) -> dict:
    base = SIMPLE[h]["base"] if simple else BASE[h]
    spec = {"file": frz.rel(files(h, simple)[0]), "target": "y", "forecast": "lnf", "log": True, "base": {"col": base[0], "label": base[1]}}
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
    fs = sorted((S.ROOT / f"models_v2/gl3v/t4c{SIMPLE[h]['cycle'] if simple else CYCLE[h]}").glob("*.py"))
    return {frz.rel(f): frz.sha_of(f) for f in S.closure(fs)}


def _one(h: int, simple: bool) -> dict:
    """Блок канала (`simple = False`) или его простой версии R11 (`hybrid.simple`); `problems` — причины отказа заморозки."""
    c, nm = prefix(h, simple), sname(h, simple)
    pr = [f"нет файла {frz.rel(p)}" for p in files(h, simple) if not p.exists()]
    if pr:
        return {"id": f"{c}.{nm}", "h": h, "problems": pr}
    code, ver = _code_group(h, simple), verify(h, None, simple)
    if ver["status"] not in OK:
        return {"id": f"{c}.{nm}", "h": h, "problems": [f"нет вердикта «воспроизведено» / «с замечаниями» для {'простой версии' if simple else 'канала'} {c}.{nm} в реестре ({ver['status']})"]}
    sp = SIMPLE[h] if simple else None
    r = sp["recipe"] if simple else RECIPE[h]
    special, form = (sp["special"], sp["form"]) if simple else (SPECIAL[h], FORM[h])
    dec = (f"(131), (42): упрощение {r} принято на dev по (42); роль «простая» гибрида; full посчитан только для принятого, повторный выбор по full запрещён (Ж-315 п. 17); пары зарегистрированы до счёта — {special}" if simple else
           f"(114), (122): по правилу R1 на dev принята ступень {r} — {special}; full посчитан только для принятого, повторный выбор по full запрещён (Ж-315 п. 17); пары зарегистрированы до счёта")
    return {"id": f"{c}.{nm}", "h": h, "stage": r, "form": form, "special": special, "kl": "KL0", "role": "hybrid_simple" if simple else "hybrid", "model": "Гибрид", "decision": dec,
            "numbers": _numbers(h, None, simple), "frame": frame_spec(h, simple), "series": {frz.rel(p): frz.sha_of(p) for p in files(h, simple)}, "docs": list(DOCS[h]),
            "registry": [f"{c}.{nm}", f"{c}.{r}", f"{c}.{nm}.full"], "verify": ver,
            "code": code, "code_sha": hashlib.sha256("".join(k + x for k, x in sorted(code.items())).encode()).hexdigest(), "problems": []}


def block(h: int) -> dict:
    """Блок `hybrid` для h (канал; у h5 и h22 — вложенный `simple`, R11); `problems` — причины отказа заморозки (в том числе простой версии)."""
    b = _one(h, False)
    if h in SIMPLE:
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
        red, warn = red + r2, warn + w2
    elif fz.get("release", 0) >= 11 and h in SIMPLE:
        red.append(f"h{h}: в манифесте R11 нет блока hybrid.simple")
    return red, warn
