"""Р5-FIXR7: канал гибрида в манифесте FIX, толкование (109). h = 5 — C7 ANC (якорь w·ℓ над HAR-C + КЛ1), принят на dev; резерв HAR-C остаётся справочной строкой («резерв, не достижение гибрида» (47)).

Гибрид — не версия самостоятельной модели, поэтому в `versions` его нет (потребители версий не меняются): блок `hybrid` манифеста FIX_h<h>.json.
Поля: id и КЛ канала, sha рядов (файл full pkl, единица dev pkl, parquet `stat.c7h5`), М17 dev / full гибрида и резерва B0 (пересчёт из ряда, обучения нет), sha кода замыкания `t4c7` + `stat/c7h5.py`,
ссылки на отчёты принятия и регистрации. Каналы h = 1 и h = 22 манифест не меняет (h1 — ряд `T4C4K.full_h1`, h22 — резерв цикла 4 вне манифеста).
"""
from __future__ import annotations

import hashlib

from ..m7z import frz
from . import fix_h_src as S

ID = "T4C7H5.ANC"
KL = "KL1"  # КЛ ядра B0 (HAR-C + КЛ1); поверх ядра Λ = КЛ0 (вклад калибровки 0, C7_DEV.md разд. h = 5)
T4 = S.DATA / "T4"
FILES = {5: (T4 / "T4C7H5.full_h5_O.pkl", T4 / "T4C7H5.unit_h5_O.pkl", T4 / "T4C7H5.ANC.full_h5.parquet")}
DOCS = ("docs/otchety/gl3v/T4/C7/C7_DEV.md", "docs/otchety/gl3v/T4/C7/C7_FULL.md", "docs/otchety/gl3v/T4/C7/C7_CMP.md", "docs/otchety/gl3v/T4/C7/C7_CARD_h5.md")
DECISION = ("(109): по правилу выбора на dev гибрид h5 = ступень ANC (+0,69 % к B0, p DM 0,08, 3 года из 4, 14 бумаг из 17, контроль пройден; LIN и GBM над ANC не прошли); "
            "full 0,6166 против резерва HAR-C 0,6106 (хуже на 0,99 %, p DM 0,79) показан как есть, повторный выбор по full запрещён (Ж-315 п. 17); резерв HAR-C — справочная строка (47)")
PENDING = {"status": "ждёт проверки (106)", "refs": ["выпуск R7: повторная независимая проверка итоговых файлов (106) — `FIX/IZMENENO_R7.md`; числа — отчёты T4/C7 и пересчёт из ряда"]}


def _numbers(h: int) -> dict:
    """М17 dev / full гибрида и резерва B0 из parquet ряда (`stat.core`, окна как в STAT); никакого обучения."""
    import pandas as pd  # noqa: PLC0415

    from ..common import m17  # noqa: PLC0415
    from ..stat import core, tek_rows as T  # noqa: PLC0415

    d = pd.read_parquet(FILES[h][2])
    new = [d[["date", "ticker", "rv", "f"]]]
    old = [d.assign(f=d["f_B0"])[["date", "ticker", "rv", "f"]]]
    out = {}
    for w in ("dev", "full"):
        L = core.pair_losses(new, old, h, w)
        q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
        out |= {f"m17_{w}": float(q["a"]), f"m17_{w}_b0": float(q["b"]), f"n_rows_{w}": int(len(L))}
    out["source"] = f"пересчёт из ряда {frz.rel(FILES[h][2])} (окна STAT: dev t⁺ ≤ 2021, full 2017–2025); обучения нет"
    assert T.C7H5 == FILES[h][2]
    return out


def _code_group() -> dict:
    files = [p for p in sorted((S.ROOT / "models_v2/gl3v/t4c7").glob("*.py"))] + [S.ROOT / "models_v2/gl3v/stat/c7h5.py"]
    return {frz.rel(f): frz.sha_of(f) for f in S.closure(files)}


def block(h: int) -> dict | None:
    """Блок `hybrid` для h (None — канал гибрида вне манифеста); `problems` — причины отказа заморозки."""
    if h not in FILES:
        return None
    pr = [f"нет файла {frz.rel(p)}" for p in FILES[h] if not p.exists()]
    if pr:
        return {"id": ID, "h": h, "problems": pr}
    code = _code_group()
    return {"id": ID, "h": h, "kl": KL, "role": "hybrid", "model": "Гибрид", "decision": DECISION, "numbers": _numbers(h),
            "series": {frz.rel(p): frz.sha_of(p) for p in FILES[h]}, "docs": list(DOCS), "registry": [f"T4C7H{h}.ANC", f"T4C7H{h}.F", f"T4C7H{h}.F.full"], "verify": PENDING,
            "code": code, "code_sha": hashlib.sha256("".join(k + x for k, x in sorted(code.items())).encode()).hexdigest(), "problems": []}


def check(fz: dict, h: int) -> tuple:
    """(красные, предупреждения) по блоку `hybrid` замороженного манифеста: sha рядов и числа — красные, код — предупреждение."""
    b = fz.get("hybrid")
    if h not in FILES:
        return ([f"h{h}: в манифесте блок hybrid, которого выпуск R7 не предусматривает"] if b else []), []
    if not b:
        return [f"h{h}: в манифесте нет блока hybrid (канал гибрида, выпуск R7)"], []
    red = [f"гибрид {b['id']}: ряд {f} изменён или отсутствует" for f, s in b["series"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
    if not red:
        now = _numbers(h)
        red += [f"гибрид {b['id']}: {k} {now[k]:.10f} ≠ манифест {b['numbers'][k]:.10f}" for k in ("m17_dev", "m17_full", "m17_dev_b0", "m17_full_b0") if abs(now[k] - b["numbers"][k]) > 1e-12]
    ch = [f for f, s in b["code"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
    return red, ([f"код гибрида {b['id']} изменён после заморозки: {', '.join(ch[:5])}" + (" …" if len(ch) > 5 else "")] if ch else [])
