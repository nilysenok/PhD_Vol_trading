"""Р5-FIXV: версии упрощения S2 в манифестах FIX (толкования (91), (92), (95)) и ссылки на решения (42) по отчётам S2.

Новые версии: `T1S2.R1` (HAR-J h1), `T2S2.D1` (XGBoost h5), `T2S2.K3` (XGBoost h22), `T3S2.R2` (LightGBM h5). Числа — пересчёт из сохранённых рядов (обучения нет),
КЛ каждой версии — её собственная (выбрана на dev, Р5-VERS подтвердил). Независимая проверка — `VERIFY_R5S.md` (замечания 1–2 учтены в ролях). Для ряда с добавкой full
(`T3S2.R2`: dev-файлы + файлы 2022–2025) и full-файла LightGBM h22 манифест хранит `files_by_window` (список файлов на зерно, склеиваются по строкам).
"""
from __future__ import annotations

import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_src as S

KEYS = ["date", "ticker", "rv", "f"]
VERIFY_R5S = "VERIFY_R5S.md"
F3_FULL = ("T3c3.F3", 22)  # класс № 225 (г): full-файл версии не был перечислен в манифесте


def _checks(frames: list, h: int, kl: str, windows=("dev", "full")) -> dict:
    """М17 и D1 версии (с КЛ kl) против её КЛ0 в окнах; КЛ — `kal.calc` по закрытым парам (`stat.series.calibrate_raw`), как у US.L4."""
    from ..kal import evalu  # noqa: PLC0415
    from ..stat import series as sser  # noqa: PLC0415

    L = evalu.pair_L(frames, frames if kl == "KL0" else sser.calibrate_raw(frames, h, kl))
    return {w: evalu.check(L, h, w) for w in windows}


def _t1s2_r1(h: int):
    """T1S2.R1 + КЛ1 (h = 1): сырой ряд full = f / c, как у T1S.S1 в `fix_h_r4`."""
    import pandas as pd  # noqa: PLC0415

    from ..kal import evalu  # noqa: PLC0415
    from ..t1s2 import s2_spec as T  # noqa: PLC0415

    files = [T.series_path("R1", "KL0", "dev", h), T.series_path("R1", "KL1", "dev", h), T.series_path("R1", "KL1", "full", h)]
    cal = pd.read_parquet(files[2])
    L = evalu.pair_L([cal.assign(f=cal["f"] / cal["c"])[KEYS]], [cal[KEYS]])
    return {w: evalu.check(L, h, w) for w in ("dev", "full")}, files, 4, "пересчёт из ряда T1s2.R1.KL1.full.h1 (сырой f = f / c)", {}


def _t2s2(k: str, kl: str):
    def run(h: int):
        from ..stat import series as sser  # noqa: PLC0415
        from ..t2s2 import spec as T  # noqa: PLC0415

        files = T.paths(k, h)
        fr = [sser.read_frame(p) for p in files]
        n = 1 if (k, h) == ("K3", 22) else 8  # входы по `S2_FULL.md`: K3 h22 — F1 (`rv_m0`), D1 h5 — F8
        return _checks(fr, h, kl), files, n, f"пересчёт из рядов T2S2.{k} h{h} (3 зерна, КЛ {kl} — `kal.calc` по закрытым парам)", {}
    return run


def _t3s2_r2(h: int):
    import pandas as pd  # noqa: PLC0415

    from ..stat import series as sser  # noqa: PLC0415
    from ..t3s2 import spec as T  # noqa: PLC0415

    dev, add = T.paths("R2", "dev"), T.paths("R2", "full")
    fr = {"dev": [sser.read_frame(p) for p in dev], "full": [pd.concat([sser.read_frame(a), sser.read_frame(b)], ignore_index=True) for a, b in zip(dev, add)]}
    res = {w: _checks(fr[w], h, "KL1", (w,))[w] for w in ("dev", "full")}
    fbw = {"dev": [[frz.rel(a)] for a in dev], "full": [[frz.rel(a), frz.rel(b)] for a, b in zip(dev, add)]}
    return res, dev + add, 23, "пересчёт из рядов T3S2.R2 h5 (3 зерна, dev + добавка 2022–2025, КЛ1 — `kal.calc` по закрытым парам)", {"files_by_window": fbw}


NEW = {("T1S2.R1", 1): _t1s2_r1, ("T2S2.D1", 5): _t2s2("D1", "KL1"), ("T2S2.K3", 22): _t2s2("K3", "KL0"), ("T3S2.R2", 5): _t3s2_r2}
VERIFIED = {"T1S2.R1": (VERIFY_R5S, "T1S2.R1 h1 (КЛ1) | 0,3744 | 0,37445 | Δ 0 — воспроизведено (разд. 1–2); (95)"),
            "T2S2.D1": (VERIFY_R5S, "T2S2.D1 h5 (КЛ1) | 0,6239 | 0,6239 | Δ 0 — воспроизведено (разд. 1–2); (95)"),
            "T2S2.K3": (VERIFY_R5S, "T2S2.K3 h22 (КЛ0) | 1,0494 | 1,0494 | Δ 0 — воспроизведено (разд. 1–3); (95)"),
            "T3S2.R2": (VERIFY_R5S, "T3S2.R2 h5 (КЛ1, dev + full-часть) | 0,6357 | 0,6357 | Δ 0 — воспроизведено (разд. 1–2); (95)")}


def verify(sid: str) -> dict:
    """Статус независимой проверки версий S2: «воспроизведено» — решение (42) и М17 full совпали с авторскими (`VERIFY_R5S.md`). У T1S.S1, US.L4 статус «ждёт проверки» не менялся (вне листа)."""
    doc, txt = VERIFIED[sid]
    st = {"status": "воспроизведено", "refs": [f"{doc}: {txt}"]}
    return {"raw": st, "kl": st, "required": st}


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42) о принятии версии S2 по отчётам листов: `decision.json` (T1S2), раздел горизонта в `S2_DEV.md` (T2S2), `S2_DECISIONS.json` (T3S2)."""
    docs, name = Path(docs), sid.split(".", 1)[1]
    if sid.startswith("T1S2."):
        p = docs / "T1/S2/decision.json"
        return p.exists() and any(s.get("cand") == name and s.get("passed") is True for s in json.loads(p.read_text(encoding="utf-8")).get(f"h{h}", {}).get("steps", []))
    if sid.startswith("T3S2."):
        p = docs / "T3/S2/S2_DECISIONS.json"
        return p.exists() and any(d["id"] == name and d["accepted"] for d in json.loads(p.read_text(encoding="utf-8"))["decisions"])
    p, cur = docs / "T2/S2/S2_DEV.md", None
    for ln in (p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        if ln.startswith("## "):
            cur = ln.split(" h")[-1].split()[0] if " h" in ln else None
        if cur == str(h) and ln.startswith(f"| {sid} |") and "принята (а и б)" in ln:
            return True
    return False


def extend_series(h: int, vs: list) -> None:
    """Класс № 225 (г): у версии `T3c3.F3` h22 — full-файл рядом с dev-файлом; окна читают каждое свой файл (`files_by_window`)."""
    full = S.DATA / "T3/T3c3.F3.full.h22.s0.parquet"
    for v in vs:
        if (v["series_id"], h) == F3_FULL and full.exists():
            dev = [p for p in v["series"] if p != frz.rel(full)]
            v["series"] = {p: v["series"][p] for p in dev} | {frz.rel(full): frz.sha_of(full)}
            v["files_by_window"] = {"dev": [[p] for p in dev], "full": [[frz.rel(full)]]}
