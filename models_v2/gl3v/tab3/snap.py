"""Снимок входов (класс № 178): `--write` читает живой FIX один раз и пишет `TAB3_SNAPSHOT.json` с sha; `--check` работает только по снимку."""
from __future__ import annotations

import json
import re

from . import load, spec

VERSION = "tab3-snap-1"
KEEP = ("model", "series_id", "kl", "role", "recommended", "m17_full_cal", "m17_full_raw", "n_inputs", "team")


def _version(v: dict) -> dict:
    out = {k: v.get(k) for k in KEEP}
    out["roles"] = v["r4"]["roles"] if v.get("r4") else []
    out["h"] = v["h"]
    out["files"] = [load.rel(p) for p in load.version_files(v)]
    if v["series_id"].startswith(("T2S2.", "T3S2.")):  # Р5-FIXV: версии S2 без KAL-файла КЛ или с файлами по окнам — кадры по пути `stat.series` (КЛ по закрытым парам)
        fbw = v.get("files_by_window")
        out["s2"] = {k: v.get(k) for k in ("series_id", "kl", "h", "series", "files_by_window")}
        if fbw:
            out["files"] = sorted({p for g in fbw["full"] for p in g})
    if v["series_id"].startswith("US.") and v["kl"] != "KL0":  # калиброванного файла нет: КЛ по закрытым парам на сохранённых зёрнах (`us.sel`)
        out["calib"] = {"k": v["series_id"].split(".", 1)[1], "kl": v["kl"]}
    return out


def _hyb(d: dict, h: int) -> dict:
    """Канал гибрида h — блок `hybrid` манифеста FIX_h<h>.json (выпуск R8, (114)): файл и столбцы описаны блоком (`frame`: цель `y`, ln F гибрида, ln базы B0, справочный ряд), констант id нет."""
    hb = d.get("hybrid")
    if not hb or "frame" not in hb:
        raise SystemExit(f"FIX_h{h}.json: нет блока hybrid с описанием канала (`frame`): выпуск R8")
    pq = [p for p in hb["series"] if p.endswith(".parquet")]
    if not pq:
        raise SystemExit(f"FIX_h{h}.json: в блоке hybrid нет parquet-ряда гибрида")
    return {"status": "готов", "id": hb["id"], "stage": hb["stage"], "kl": hb["kl"], "files": pq, "frame": hb["frame"], "label": hb["special"],
            "m17_full": hb["numbers"]["m17_full"], "m17_full_b0": hb["numbers"]["m17_full_b0"]}


def _hyb_res() -> dict:
    """Резерв гибрида на h = 5, 22 из итога цикла 4 (`C4_FULL.md`): модель и её М17 full шкалы О; не вписывается константой (толкование (67))."""
    text = spec.C4_FULL_MD.read_text(encoding="utf-8")
    out = {}
    for part in re.split(r"^## h = ", text, flags=re.M)[1:]:
        h = part.split("\n", 1)[0].strip()
        m = re.search(r"\*\*резерв = ([\w\-]+) \(B0.*?М17 full шкалы О ([0-9.]+)", part, flags=re.S)
        if m:
            out[h] = {"model": m.group(1), "m17": float(m.group(2))}
    if set(out) != {"5", "22"}:
        raise SystemExit(f"{spec.C4_FULL_MD.name}: резерв найден для h = {sorted(out)}, ожидается 5 и 22")
    return out


def build() -> dict:
    """Собрать снимок из живых FIX и файлов; sha всех входов."""
    fix, inputs, hyb = {}, {}, {}
    for h in spec.HS:
        p = spec.DOCS / f"FIX/FIX_h{h}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        hyb[h] = _hyb(d, h)
        vs = [_version(dict(v, h=h)) for v in d["versions"]]
        fix[str(h)] = {"file": load.rel(p), "file_sha": load.sha(p), "commit": d.get("commit"), "versions": vs}  # sha FIX — справка, не вход --check
    m7 = {f"{m}|{h}": load.m7_files(m, h) for m in spec.M7_FILES for h in spec.HS}
    files = {f for h in fix.values() for v in h["versions"] for f in v["files"]} | {f for fs in m7.values() for f in fs} | {f for b in hyb.values() for f in b["files"]}
    for f in sorted(files):
        inputs[f] = load.sha(spec.ROOT / f)
    for k, p in spec.INPUT_TABLES.items():
        if p.exists():
            inputs[load.rel(p)] = load.sha(p)
    inputs[load.rel(spec.C4_FULL_MD)] = load.sha(spec.C4_FULL_MD)
    return {"v": VERSION, "fix": fix, "m7": m7, "hyb_h1": hyb[1], "hyb_h5": hyb[5], "hyb_h22": hyb[22], "hyb_res": _hyb_res(), "inputs": inputs}


def write(snap: dict) -> None:
    spec.SNAPSHOT.write_text(json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def read() -> dict:
    return json.loads(spec.SNAPSHOT.read_text(encoding="utf-8"))


def verify(snap: dict) -> list:
    """Входы изменились после `--write`: список сообщений с именем файла (пусто — снимок актуален)."""
    bad = []
    for rel, s in snap["inputs"].items():
        p = spec.ROOT / rel
        if not p.exists():
            bad.append(f"вход пропал: {rel}")
        elif load.sha(p) != s:
            bad.append(f"вход изменён после --write: {rel}")
    return bad


def pick(snap: dict, model: str, h: int) -> dict | None:
    """Рекомендованная версия модели на горизонте (одна на все метрики); нет — None."""
    got = [v for v in snap["fix"][str(h)]["versions"] if v["model"] == model and v["recommended"]]
    return got[0] if got else None


def hybrid_reserve(snap: dict, h: int) -> dict | None:
    """h = 22: резерв гибрида — рекомендованная версия модели, названной в итоге цикла 4 (`snap['hyb_res']`: h22 LightGBM; (47), (67)); h = 5 — справочно, гибрид h5 с выпуска R7 — C7 ANC."""
    name = snap["hyb_res"][str(h)]["model"]
    got = [v for v in snap["fix"][str(h)]["versions"] if v["model"] == name and v["recommended"]]
    return got[0] if got else None
