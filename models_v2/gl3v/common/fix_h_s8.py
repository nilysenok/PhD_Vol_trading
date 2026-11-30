"""Р7-FIX8: версии выпуска FIX R8 в манифестах — упрощения S5 (HAR-J h1), S3 (XGBoost h1), S4 (XGBoost h22), L5 (LightGBM h5); решения (42), (116), (119).

Новые версии: `T1S5.h1.Z.K1E1` (HAR-J h1: σ̂²/2 внутри модели + общий коэффициент у ln RV^w + ln RV^m, слоя КЛ нет), `T2S3.S1` (XGBoost h1: 120 деревьев без ранней остановки, одно зерно 42, КЛ1),
`T2S4.Kc` (XGBoost h22: глубина 3 и одно зерно, КЛ0), `T3S3.h5.S1` (LightGBM h5: одно зерно 42 поверх `T3S2.R2`, КЛ1). Числа — пересчёт из сохранённых рядов (обучения нет), КЛ каждой версии — её собственная,
выбранная на dev (`decision`-файлы); для версий с добавкой full (T2S3, T3S3) — `files_by_window` (dev-файл и добавка 2022–2025 склеиваются по строкам, как у `T3S2.R2` в `fix_h_s2`).

Статус независимой проверки: реестр вердиктов `VERIFY_STATUS_ITOG.csv` (пишет дирижёр) главнее; нет строки — вердикт отчёта проверяющего (`VERIFIED`) с явным отображением слов
(«подтверждена» → «воспроизведено», «подтверждена с оговорками» → «с замечаниями», `fix_h_ver.MAP`); нет и его — «ждёт проверки (R8)». У `T3S3.h5.S1` отчётной строки в `VERIFIED` нет (идёт повторная проверка
листа Р7-VB6b): статус «ждёт проверки (R8)» до строки в реестре.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_s2 as S2
from . import fix_h_src as S
from . import fix_h_ver as V

KEYS = ["date", "ticker", "rv", "f"]
# (документ проверяющего, строка, слово вердикта в документе): слово отображается через `fix_h_ver.MAP`
VERIFIED = {
    "T1S5.h1.Z.K1E1": (("VERIFY_S5.md", "T1S5.h1.Z.K1E1 dev / full: ряд побитно (max |Δ ln F| 2,7e-14), М17, потеря (42) совпали; замечание к тексту — нет подстановки RV ≤ 0 (п. 6.1)", "воспроизведено"),),
    "T2S3.S1": (("VERIFY_B6.md", "XGBoost h1 S1 (T2S3.S1): ряд побитно, утечек нет; решение (42) верно по правилу, но хрупко (зависит от зерна и КЛ1; выигрыш — «больше свежих пар»)", "подтверждена с оговорками"),),
    "T2S4.Kc": (("VERIFY_B6.md", "XGBoost h22 Kc (T2S4.Kc): ряд побитно (n_jobs 4 и 1), (42) и роли воспроизведены, утечек нет", "подтверждена"),),
}  # T3S3.h5.S1 — намеренно без строки: ждёт реестра (Р7-VB6b)
IDS = ("T1S5.h1.Z.K1E1", "T2S3.S1", "T2S4.Kc", "T3S3.h5.S1")


def verify(sid: str, rows: list | None = None) -> dict:
    """Статус независимой проверки версии: реестр → отчёт проверяющего (с отображением слов) → «ждёт проверки (R8)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, (sid,))
    if st is None and sid in VERIFIED:
        got = [(doc, txt, V.MAP[word]) for doc, txt, word in VERIFIED[sid]]
        st = {"status": max((g[2] for g in got), key=V.RANK.get), "refs": [f"{d}: {t} — {w}" for d, t, w in got]}
    st = st or V.pending((sid,))
    return {"raw": st, "kl": st, "required": st}


def _checks(frames: list, h: int, kl: str, windows=("dev", "full")) -> dict:
    return S2._checks(frames, h, kl, windows)


def _t1s5_z(h: int):
    """T1S5.h1.Z.K1E1 (КЛ0, слоя калибровки нет): оба окна — из ряда full (как `T1S4` в `fix_h_s4`); файл dev хранится в манифесте и сверяется по sha."""
    import pandas as pd  # noqa: PLC0415

    from ..kal import evalu  # noqa: PLC0415
    from ..t1s5 import spec as T  # noqa: PLC0415

    files = [T.series_path("Z.K1E1", "KL0", "dev"), T.series_path("Z.K1E1", "KL0", "full")]  # горизонт — в константе модуля (H = 1)
    d = pd.read_parquet(files[1])[KEYS]
    L = evalu.pair_L([d], [d])
    return {w: evalu.check(L, h, w) for w in ("dev", "full")}, files, 4, "пересчёт из ряда T1s5.Z.K1E1.KL0.full.h1 (КЛ0: σ̂²/2 внутри модели, слоя КЛ нет)", {}


def _t2s3_s1(h: int):
    import pandas as pd  # noqa: PLC0415

    from ..stat import series as sser  # noqa: PLC0415
    from ..t2s3 import spec as T  # noqa: PLC0415

    dev, add = T.files("S1", "dev", (42,)), T.files("S1", "add", (42,))
    fr = {"dev": [sser.read_frame(p) for p in dev], "full": [pd.concat([sser.read_frame(a), sser.read_frame(b)], ignore_index=True) for a, b in zip(dev, add)]}
    res = {w: _checks(fr[w], h, "KL1", (w,))[w] for w in ("dev", "full")}
    fbw = {"dev": [[frz.rel(a)] for a in dev], "full": [[frz.rel(a), frz.rel(b)] for a, b in zip(dev, add)]}
    return res, dev + add, 234, "пересчёт из рядов T2S3.S1 h1 (зерно 42, dev + добавка 2022–2025, КЛ1 — `kal.calc` по закрытым парам)", {"files_by_window": fbw}


def _t2s4_kc(h: int):
    from ..stat import series as sser  # noqa: PLC0415
    from ..t2s4 import spec as T  # noqa: PLC0415

    files = T.files("Kc")
    return _checks([sser.read_frame(p) for p in files], h, "KL0"), files, 1, "пересчёт из ряда T2S4.Kc h22 (зерно 42, 2017–2025, КЛ0)", {}


def _t3s3_s1(h: int):
    import pandas as pd  # noqa: PLC0415

    from ..stat import series as sser  # noqa: PLC0415
    from ..t3s3 import spec as T  # noqa: PLC0415

    dev, add = T.files("S1", "dev", (42,)), T.files("S1", "add", (42,))
    fr = {"dev": [sser.read_frame(p) for p in dev], "full": [pd.concat([sser.read_frame(a), sser.read_frame(b)], ignore_index=True) for a, b in zip(dev, add)]}
    res = {w: _checks(fr[w], h, "KL1", (w,))[w] for w in ("dev", "full")}
    fbw = {"dev": [[frz.rel(a)] for a in dev], "full": [[frz.rel(a), frz.rel(b)] for a, b in zip(dev, add)]}
    return res, dev + add, 23, "пересчёт из рядов T3S3.h5.S1 (зерно 42, dev + добавка 2022–2025, КЛ1 — `kal.calc` по закрытым парам)", {"files_by_window": fbw}


NEW = {("T1S5.h1.Z.K1E1", 1): _t1s5_z, ("T2S3.S1", 1): _t2s3_s1, ("T2S4.Kc", 22): _t2s4_kc, ("T3S3.h5.S1", 5): _t3s3_s1}


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42) о принятии версии по файлу решений листа: `T1/S5/decision.json` (шаг лестницы с `passed`), `T2/S3`, `T2/S4` (`decisions.json`), `T3/S3/S3_DECISIONS.json` (`accepted` по `id`)."""
    docs = Path(docs)
    if sid.startswith("T1S5."):
        p = docs / "T1/S5/decision.json"
        name = sid.split(".", 2)[2]
        return p.exists() and any(s.get("cand") == name and s.get("passed") is True for s in json.loads(p.read_text(encoding="utf-8")).get(f"h{h}", {}).get("steps", []))
    p = docs / {"T2S3.": "T2/S3/decisions.json", "T2S4.": "T2/S4/decisions.json", "T3S3.": "T3/S3/S3_DECISIONS.json"}[sid[:5]]
    name = sid.rsplit(".", 1)[1]
    return p.exists() and any(d["id"] == name and d["accepted"] is True for d in json.loads(p.read_text(encoding="utf-8"))["decisions"])
