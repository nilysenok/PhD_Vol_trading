"""Снимок входов (класс № 178): `--write` читает живой FIX один раз и пишет `TAB3_SNAPSHOT.json` с sha; `--check` работает только по снимку."""
from __future__ import annotations

import json

from . import load, spec

VERSION = "tab3-snap-1"
KEEP = ("model", "series_id", "kl", "role", "recommended", "m17_full_cal", "m17_full_raw", "n_inputs", "team")


def _version(v: dict) -> dict:
    out = {k: v.get(k) for k in KEEP}
    out["roles"] = v["r4"]["roles"] if v.get("r4") else []
    out["numbers"] = {"m17_dev": (v.get("numbers") or {}).get("m17_dev")}  # М17 dev версии — для «сильнейшей по dev» в слайдах и сводке (Р7-SVOD10)
    out["h"] = v["h"]
    out["files"] = [load.rel(p) for p in load.version_files(v)]
    fbw = v.get("files_by_window")
    if fbw or v["series_id"].startswith(("T2S2.", "T3S2.")):  # Р5-FIXV, R8: версии с файлами по окнам (S2, S3, S4, T3c3.F3) или S2 без KAL-файла КЛ — кадры по пути `stat.series` (КЛ по закрытым парам)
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


def build() -> dict:
    """Собрать снимок из живых FIX и файлов; sha всех входов."""
    fix, inputs, hyb = {}, {}, {}
    for h in spec.HS:
        p = spec.DOCS / f"FIX/FIX_h{h}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        hyb[h] = _hyb(d, h)
        vs = [_version(dict(v, h=h)) for v in d["versions"]]
        fix[str(h)] = {"file": load.rel(p), "file_sha": load.sha(p), "commit": d.get("commit"), "release": d.get("release"), "versions": vs}  # release — номер выпуска из манифеста (Р7-SVOD10)  # sha FIX — справка, не вход --check
    m7 = {f"{m}|{h}": load.m7_files(m, h) for m in spec.M7_FILES for h in spec.HS}
    files = {f for h in fix.values() for v in h["versions"] for f in v["files"]} | {f for fs in m7.values() for f in fs} | {f for b in hyb.values() for f in b["files"]}
    for f in sorted(files):
        inputs[f] = load.sha(spec.ROOT / f)
    for k, p in spec.INPUT_TABLES.items():
        if p.exists():
            inputs[load.rel(p)] = load.sha(p)
    return {"v": VERSION, "fix": fix, "m7": m7, "hyb_h1": hyb[1], "hyb_h5": hyb[5], "hyb_h22": hyb[22], "inputs": inputs}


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


def normalized(snap: dict) -> dict:
    """Снимок после записи и чтения (json): так сравниваются «записанный» и «собранный заново»."""
    return json.loads(json.dumps(snap, ensure_ascii=False, sort_keys=True))


def diff(a: dict, b: dict, path: str = "") -> list:
    """Пути, по которым снимки различаются (первые отличия, не больше 8): имя ключа — в сообщении `--check`."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += [f"{path}/{k}: нет в записанном"] if k not in a else [f"{path}/{k}: нет в пересборке"] if k not in b else diff(a[k], b[k], f"{path}/{k}")
        return out[:8]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
        return out[:8]
    return [] if a == b else [f"{path}: записано {str(a)[:60]!r}, пересобрано {str(b)[:60]!r}"]


def exact(snap: dict, model: str, h: int) -> dict | None:
    """Точная версия модели на горизонте (сильнейшая по М17 dev, толкование (126)): роль `exact` манифеста (R14: гибрид рядом с HAR-J показывается с ней)."""
    vs = [v for v in snap["fix"][str(h)]["versions"] if v["model"] == model]
    got = [v for v in vs if "exact" in v["roles"]] or [v for v in vs if v["role"] == "exact"]
    return got[0] if got else None


def pick(snap: dict, model: str, h: int) -> dict | None:
    """Рекомендованная версия модели на горизонте (одна на все метрики); нет — None."""
    got = [v for v in snap["fix"][str(h)]["versions"] if v["model"] == model and v["recommended"]]
    return got[0] if got else None
