"""Р7-FIX8: канал гибрида в манифесте FIX — цикл 8 (C8), три горизонта; толкования (114), (118), (120). Заменяет `fix_h_s7` (R7: h5 = C7 ANC).

Принятые на dev ступени — пулы без параметров (`t4c8/run_full.py`): h1 HH½ = ½ ln B0 + ½ ln LIN, h5 P5½ = ½ ln F⁰ + ½ ln L, h22 M22 = ½ ln X + ½ ln L. Ряд full — `T4C8H<h>.F.full_h<h>.parquet` (2017–2025, ключи FIX),
dev-единица — `T4C8H<h>.unit_h<h>_O.pkl`. Гибрид не версия самостоятельной модели, поэтому в `versions` его нет: блок `hybrid` манифеста FIX_h<h>.json.

Блок называет ряд и столбцы сам (`frame`): потребители (`stat`, `cov`, `tab3`, `dx5`) читают файл и столбцы из манифеста, констант id канала у них нет (одно определение канала).
`frame.forecast` — ln F гибрида, `frame.base` — ln базы B0 (h1 — D1 над L, цикл 4; h5 — C7 ANC; h22 — резерв LightGBM T3c3.F3), `frame.ref` — справочный ряд (h5: резерв HAR-C + КЛ1, (47), (109)).
"""
from __future__ import annotations

import hashlib

from ..m7z import frz
from . import fix_h_src as S
from . import fix_h_ver as V

T4 = S.DATA / "T4"
LAST = 2025
RECIPE = {1: "HH½", 5: "P5½", 22: "M22"}
FORM = {1: "½ ln B0 + ½ ln LIN (B0 = D1 над L, LIN = C7 над HAR-J FINAL + КЛ1)", 5: "½ ln F⁰ + ½ ln L (F⁰ = HAR-C + КЛ1, L = LightGBM T3S2.R2 + КЛ1)", 22: "½ ln X + ½ ln L (X = XGBoost T2S2.K3, L = LightGBM T3c3.F3)"}
BASE = {1: ("lb0", "B0 = D1 над L (`T4C4K.F`, цикл 4)"), 5: ("lanc", "B0 = C7 ANC (цикл 7)"), 22: ("lb0", "B0 = резерв LightGBM `T3c3.F3`, КЛ0")}
REF = {5: ("lf0", "резерв HAR-C + КЛ1 (`T1-C3B-HARC-F`), справочно: не достижение гибрида (47)")}
SPECIAL = {1: "исследовательская, после просмотра (114): точка HH½ известна до счёта", 5: "принята по R1 на dev (114); B0 h5 = C7 ANC, не HAR-C",
           22: "исследовательская, после просмотра (114): точка M22 известна до счёта; «смешивание ML-каналов, эконометрическая часть вклада не показала» (114), (120)"}
DOCS = ("docs/otchety/gl3v/T4/C8/C8_DEV.md", "docs/otchety/gl3v/T4/C8/C8_FULL.md", "docs/otchety/gl3v/T4/C8/C8_FULL.csv")
VERIFIED = ("VERIFY_C8.md", "ряды dev и full побитно (ln F), М17 до 2e-16, DM и статусы воспроизведены; мутант d+1 пойман", "воспроизведено")


def files(h: int) -> tuple:
    """(ряд full, единица dev) канала h."""
    return T4 / f"T4C8H{h}.F.full_h{h}.parquet", T4 / f"T4C8H{h}.unit_h{h}_O.pkl"


def ids(h: int) -> tuple:
    return f"T4C8H{h}.F.full_h{h}", f"T4C8H{h}.unit_h{h}_O"


def verify(h: int, rows: list | None = None) -> dict:
    """Реестр вердиктов (обе строки: full и dev-единица) → отчёт `VERIFY_C8.md` (с отображением слов `fix_h_ver.MAP`) → «ждёт проверки (R8)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, ids(h))
    if st is None:
        doc, txt, word = VERIFIED
        st = {"status": V.MAP[word], "refs": [f"{doc}: T4C8H{h} ({RECIPE[h]}): {txt} — {word}"]}
    return st


def frame_spec(h: int) -> dict:
    spec = {"file": frz.rel(files(h)[0]), "target": "y", "forecast": "lnf", "log": True, "base": {"col": BASE[h][0], "label": BASE[h][1]}}
    if h in REF:
        spec["ref"] = {"col": REF[h][0], "label": REF[h][1]}
    return spec


def frame(b: dict, which: str = "f", last: int = LAST, root=S.ROOT):
    """Кадр (date, ticker, rv, f) канала по блоку `hybrid`: `which` — «f» (гибрид), «base» (B0) или «ref» (справочный); f = exp(ln F), строки после `last` не материализуются, годы 2017–`last`."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    fr = b["frame"]
    col = fr["forecast"] if which == "f" else fr[which]["col"]
    d = pd.read_parquet(root / fr["file"], columns=["date", "ticker", fr["target"], col], filters=[("date", "<=", pd.Timestamp(f"{last}-12-31"))])
    out = pd.DataFrame({"date": pd.to_datetime(d["date"]), "ticker": d["ticker"], "rv": d[fr["target"]].to_numpy(), "f": np.exp(d[col].to_numpy()) if fr["log"] else d[col].to_numpy()})
    return out[out["date"].dt.year.between(2017, last)].reset_index(drop=True)


def label(b: dict) -> str:
    """Подпись канала для таблиц (по (47): гибрид принят на dev — не резерв)."""
    return f"{b['id']}: {b['stage']} = {b['form']}; ключи FIX; {b['special']}"


def _numbers(h: int) -> dict:
    """М17 dev / full гибрида и базы B0 из ряда (`stat.core`, окна STAT: dev t⁺ ≤ 2021, full 2017–2025); обучения нет."""
    from ..common import m17  # noqa: PLC0415
    from ..stat import core  # noqa: PLC0415

    b = {"frame": frame_spec(h)}
    new, old = [frame(b, "f")], [frame(b, "base")]
    out = {}
    for w in ("dev", "full"):
        L = core.pair_losses(new, old, h, w)
        q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
        out |= {f"m17_{w}": float(q["a"]), f"m17_{w}_b0": float(q["b"]), f"n_rows_{w}": int(len(L))}
    out["source"] = f"пересчёт из ряда {b['frame']['file']} (f = exp(lnf); окна STAT: dev t⁺ ≤ 2021, full 2017–2025); обучения нет"
    return out


def _code_group() -> dict:
    fs = sorted((S.ROOT / "models_v2/gl3v/t4c8").glob("*.py"))
    return {frz.rel(f): frz.sha_of(f) for f in S.closure(fs)}


def block(h: int) -> dict:
    """Блок `hybrid` для h; `problems` — причины отказа заморозки."""
    pr = [f"нет файла {frz.rel(p)}" for p in files(h) if not p.exists()]
    if pr:
        return {"id": f"T4C8H{h}.F", "h": h, "problems": pr}
    code = _code_group()
    return {"id": f"T4C8H{h}.F", "h": h, "stage": RECIPE[h], "form": FORM[h], "special": SPECIAL[h], "kl": "KL0", "role": "hybrid", "model": "Гибрид",
            "decision": f"(114): по правилу R1 на dev принята ступень {RECIPE[h]} — {SPECIAL[h]}; full посчитан только для принятого, повторный выбор по full запрещён (Ж-315 п. 17); (118): пары перерегистрированы с суффиксом .r2",
            "numbers": _numbers(h), "frame": frame_spec(h), "series": {frz.rel(p): frz.sha_of(p) for p in files(h)}, "docs": list(DOCS),
            "registry": [f"T4C8H{h}.F", f"T4C8H{h}.{RECIPE[h]}", f"T4C8H{h}.F.full"], "verify": verify(h),
            "code": code, "code_sha": hashlib.sha256("".join(k + x for k, x in sorted(code.items())).encode()).hexdigest(), "problems": []}


def check(fz: dict, h: int) -> tuple:
    """(красные, предупреждения) по блоку `hybrid` замороженного манифеста: sha рядов и числа — красные, код — предупреждение."""
    b = fz.get("hybrid")
    if not b:
        return [f"h{h}: в манифесте нет блока hybrid (канал гибрида C8, выпуск R8)"], []
    red = [f"гибрид {b['id']}: ряд {f} изменён или отсутствует" for f, s in b["series"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
    if not red:
        now = _numbers(h)
        red += [f"гибрид {b['id']}: {k} {now[k]:.10f} ≠ манифест {b['numbers'][k]:.10f}" for k in ("m17_dev", "m17_full", "m17_dev_b0", "m17_full_b0") if abs(now[k] - b["numbers"][k]) > 1e-12]
    ch = [f for f, s in b["code"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
    return red, ([f"код гибрида {b['id']} изменён после заморозки: {', '.join(ch[:5])}" + (" …" if len(ch) > 5 else "")] if ch else [])
