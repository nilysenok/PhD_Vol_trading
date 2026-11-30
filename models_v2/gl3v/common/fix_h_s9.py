"""Р7-R9: версии выпуска FIX R9 в манифестах — HAR-J h22 (`T1c10.J1b`, справочно `T1c10.J1a`), HAR-J h5 (`T1S7.h5.Z.E2P6`, прежняя рекомендованная `T1c10.E1`),
XGBoost h1 (`T2S5.S1`), XGBoost h5 (`T2S5.K2`), LightGBM h5 (`T3S4.h5.S1`); решения (42), (122), (123), (124).

Числа — пересчёт из сохранённых рядов (обучения нет); КЛ каждой версии — её собственная, выбранная на dev (файлы решений листов). Версии с добавкой full (T2S5, T3S4) — `files_by_window`
(dev-файл и добавка 2022–2025 склеиваются по строкам, как у `T2S3.S1` в `fix_h_s8`). Статус независимой проверки — только реестр вердиктов `VERIFY_STATUS_ITOG.csv` (последняя строка объекта главнее);
строки реестра пишет дирижёр; без строки версия получает «ждёт проверки (R9)» и в рекомендованные не проходит (проверка «воспроизведено» / «с замечаниями» у рекомендованной обязательна, `fix_h.plan`).
Слова реестра («воспроизведено», «воспроизведено с замечаниями») отображаются на слова манифеста через `fix_h_ver.MAP`.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_s2 as S2
from . import fix_h_src as S
from . import fix_h_ver as V

KEYS = ["date", "ticker", "rv", "f"]
PENDING = "ждёт проверки (R9)"
# id версии -> объекты реестра (dev и full): `fix_h_ver._id_in` ищет каждую подстроку в ячейке «объект»; нужны обе строки
REG_IDS = {"T1c10.J1b": ("T1c10.J1b.KL0 dev", "T1c10.J1b.KL0 full"), "T1c10.J1a": ("T1c10.J1a.KL0 dev", "T1c10.J1a.KL0 full"),
           "T1c10.E1": ("T1c10.E1.KL1 dev", "T1c10.E1.KL1 full"), "T1S7.h5.Z.E2P6": ("T1S7.h5.Z.E2P6 КЛ1 dev", "T1S7.h5.Z.E2P6 КЛ1 full"),  # (125) Б2: строки реестра с id серии манифеста; прежние строки «T1S7.Z.E2P6» остаются историей
           "T2S5.S1": ("T2S5.S1 dev", "T2S5.S1 full"), "T2S5.K2": ("T2S5.K2 dev", "T2S5.K2 full"), "T3S4.h5.S1": ("T3S4.h5.S1 dev", "T3S4.h5.S1 full")}
IDS = tuple(REG_IDS)
DECISIONS = {"T1c10.": "T1/C10/decision.json", "T1S7.": "T1/S7/decision.json", "T2S5.": "T2/S5/decisions_h{h}.json", "T3S4.": "T3/S4/decisions.json"}


def verify(sid: str, rows: list | None = None) -> dict:
    """Статус независимой проверки версии R9: реестр (обе строки — dev и full) → «ждёт проверки (R9)»."""
    st = V.registry_status(V.read_registry() if rows is None else rows, REG_IDS[sid])
    st = st or {"status": PENDING, "refs": [f"нет строк в {V.REGISTRY.name} для: {', '.join(REG_IDS[sid])}; числа — пересчёт из рядов"]}
    return {"raw": st, "kl": st, "required": st}


def _t1c10_j(name: str):
    """T1c10.J1a / J1b h22 (КЛ0, слоя калибровки нет): оба окна — из ряда full (как `T1s5.Z.K1E1` в `fix_h_s8`); файл dev хранится в манифесте и сверяется по sha."""
    def run(h: int):
        from ..stat import series as sser  # noqa: PLC0415

        files = [S.DATA / "T1" / f"T1c10.{name}.KL0.dev.h{h}.parquet", S.DATA / "T1" / f"T1c10.{name}.KL0.full.h{h}.parquet"]
        return S2._checks([sser.read_frame(files[1])], h, "KL0"), files, 21, f"пересчёт из ряда T1c10.{name}.KL0.full.h{h} (КЛ0: слоя калибровки нет; 4 наклона + 17 свободных членов)", {}
    return run


def _cal_file(files: list, h: int, n: int, src: str):
    """Версия с КЛ1 в файле ряда (столбец `c` — множитель КЛ1): сырой ряд full = f / c, как у `T1S4.*` в `fix_h_s4`."""
    import pandas as pd  # noqa: PLC0415

    from ..kal import evalu  # noqa: PLC0415

    cal = pd.read_parquet(files[2])
    L = evalu.pair_L([cal.assign(f=cal["f"] / cal["c"])[KEYS]], [cal[KEYS]])
    return {w: evalu.check(L, h, w) for w in ("dev", "full")}, files, n, src, {}


def _t1c10_e1(h: int):
    T = S.DATA / "T1"
    files = [T / "T1c10.E1.KL0.dev.h5.parquet", T / "T1c10.E1.KL1.dev.h5.parquet", T / "T1c10.E1.KL1.full.h5.parquet"]
    return _cal_file(files, h, 20, "пересчёт из ряда T1c10.E1.KL1.full.h5 (сырой f = f / c; 3 наклона + 17 свободных членов, КЛ1 — слой сверх них)")


def _t1s7_z(h: int):
    T = S.DATA / "T1"
    files = [T / "T1S7.h5.Z.E2P6.KL0.dev.parquet", T / "T1S7.h5.Z.E2P6.KL1.dev.parquet", T / "T1S7.h5.Z.E2P6.KL1.full.parquet"]
    return _cal_file(files, h, 8, "пересчёт из ряда T1S7.h5.Z.E2P6.KL1.full (сырой f = f / c; 2 наклона + 6 групповых свободных членов, КЛ1 — слой сверх них)")


def _two_stage(dev: list, add: list, h: int, n: int, src: str):
    """XGBoost / LightGBM: ряд dev (2017–2021) + добавка full (2022–2025) по зёрнам, КЛ1 — `kal.calc` по закрытым парам (как `T2S3.S1`)."""
    import pandas as pd  # noqa: PLC0415

    from ..stat import series as sser  # noqa: PLC0415

    fr = {"dev": [sser.read_frame(p) for p in dev], "full": [pd.concat([sser.read_frame(a), sser.read_frame(b)], ignore_index=True) for a, b in zip(dev, add)]}
    res = {w: S2._checks(fr[w], h, "KL1", (w,))[w] for w in ("dev", "full")}
    fbw = {"dev": [[frz.rel(a)] for a in dev], "full": [[frz.rel(a), frz.rel(b)] for a, b in zip(dev, add)]}
    return res, dev + add, n, src, {"files_by_window": fbw}


def _t2s5(k: str, seeds: tuple, n: int):
    def run(hh: int):
        T = S.DATA / "T2"
        dev, add = [T / f"T2S5.{k}_h{hh}_dev_s{s}.parquet" for s in seeds], [T / f"T2S5.{k}_h{hh}_add_s{s}.parquet" for s in seeds]
        return _two_stage(dev, add, hh, n, f"пересчёт из рядов T2S5.{k} h{hh} (зёрна {', '.join(map(str, seeds))}, dev + добавка 2022–2025, КЛ1 — `kal.calc` по закрытым парам)")
    return run


def _t3s4_s1(h: int):
    T = S.DATA / "T3"
    dev, add = [T / "T3S4.h5.S1.h5.s42.parquet"], [T / "T3S4.h5.S1.full.h5.s42.parquet"]
    return _two_stage(dev, add, h, 15, "пересчёт из рядов T3S4.h5.S1 (зерно 42, dev + добавка 2022–2025, КЛ1 — `kal.calc` по закрытым парам; 15 признаков)")


NEW = {("T1c10.J1b", 22): _t1c10_j("J1b"), ("T1c10.J1a", 22): _t1c10_j("J1a"), ("T1c10.E1", 5): _t1c10_e1, ("T1S7.h5.Z.E2P6", 5): _t1s7_z,
       ("T2S5.S1", 1): _t2s5("S1", (42,), 234), ("T2S5.K2", 5): _t2s5("K2", (42, 43, 44), 7), ("T3S4.h5.S1", 5): _t3s4_s1}


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42) о принятии версии R9: `T1/C10/decision.json` (шаги `j1`, `h5`), `T1/S7/decision.json` (шаги h5 по имени `Z.E2P6`), `T2/S5/decisions_h<h>.json`, `T3/S4/decisions.json` (`accepted` по `id`)."""
    docs = Path(docs)
    pre = sid[:6] if sid.startswith("T1c10.") else sid[:5]
    p = docs / DECISIONS[pre].format(h=h)
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    if sid.startswith("T1c10."):
        steps = (d["j1"] if h == 22 else d["h5"])["steps"]
        return any(s.get("cand") == sid.split(".")[1] and s.get("passed") is True for s in steps)
    if sid.startswith("T1S7."):
        return any(s.get("cand") == sid.split(".", 2)[2] and s.get("passed") is True and s.get("accepted") is True for s in d.get(f"h{h}", {}).get("steps", []))
    return any(x["id"] == sid.rsplit(".", 1)[1] and x["accepted"] is True for x in d["decisions"])
