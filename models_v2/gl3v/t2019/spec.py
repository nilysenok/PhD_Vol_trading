"""Тест 2019 (лист Р4-T2019): выбор версий из манифестов FIX, идентификаторы, хэши. Только чтение; параметры моделей не подбираются."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from . import ids

ROOT =Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/otchety/gl3v/TAB/T2019"
SPEC_MD = DOC / "T2019_SPEC.md"
FIX_DIR = ROOT / "docs/otchety/gl3v/FIX"
OUT_DATA = ROOT / "data/regen/gl3v/T2019"
YEAR = 2019
TRAIN_END = pd.Timestamp("2018-12-31")  # последняя дата цели t⁺ в обучении шага 2019
HS = (1, 5, 22)
CODE = {"HAR-J": "HARJ", "HAR-C": "HARC", "XGBoost": "XGB", "LightGBM": "LGB"}  # HAR-C — отдельная точная версия h = 5 в манифесте FIX
M7_ROWS = (("GJR-GARCH", "GJR", "gjrz"), ("LSTM", "LSTM", "lstm"), ("GRU", "GRU", "gru"))  # (подпись, код, ключ ряда в m17_series)
ORDER = ("Гибрид", "LightGBM", "XGBoost", "HAR-J", "HAR-C", "LSTM", "GRU", "GJR-GARCH")  # порядок строк как в табл. 3.5 диссертации
TEAM, CYCLE = "T2019", "T2019"


REF_DIR, REF_SUFFIX = "arhiv", "_c16f76d8"  # манифесты до переиздания по (59), (61) (FIX_R4B): справочные строки
SNAP_NAME = "T2019_FIX_SNAP.json"  # снимок единиц и sha манифестов; `--check` читает его, а не живой FIX


def fix_manifest(h: int, fix_dir: Path = FIX_DIR, suffix: str = "") -> dict:
    return json.loads((Path(fix_dir) / f"FIX_h{h}{suffix}.json").read_text(encoding="utf-8"))


def _tag(exact: bool, rec: bool) -> str:
    return "both" if exact and rec else ("exact" if exact else "rec")


def fix_versions(h: int, fix_dir: Path = FIX_DIR, suffix: str = "") -> list:
    """Версии h: роль `exact` и `recommended`; один и тот же ряд (файлы + КЛ) — одна запись с тегом both.
    Запись: id, model, tag, kl, series_id, series (список путей манифеста), n_inputs, m17_full (число манифеста)."""
    got: dict = {}
    for v in fix_manifest(h, fix_dir, suffix)["versions"]:
        if v["model"] not in CODE or not (v["role"] == "exact" or v.get("recommended")):
            continue
        key = (v["model"], tuple(v["series"]), v["kl"])
        e = got.setdefault(key, {"v": v, "exact": False, "rec": False})
        e["exact"] |= v["role"] == "exact"
        e["rec"] |= bool(v.get("recommended"))
    out = []
    for (model, _, _), e in got.items():
        v = e["v"]
        tag = _tag(e["exact"], e["rec"])
        out.append({"id": f"T2019.{CODE[model]}.{tag}", "model": model, "tag": tag, "kl": v["kl"], "series_id": v["series_id"],
                    "series": list(v["series"]), "n_inputs": v["n_inputs"], "m17_full": v["numbers"]["m17_full"], "h": h,
                    **({"files_by_window": v["files_by_window"]} if v.get("files_by_window") else {})})  # Р5-FIXV2: файлы по окнам (T3S2.R2: dev + добавка склеиваются на зерно)
    rel = fix_manifest(h, fix_dir).get("release") if not suffix and Path(fix_dir) == FIX_DIR else None
    if rel:  # (105): под id уже стоит другой ряд — id с суффиксом выпуска FIX
        out = ids.rename(out, ids.history(fix_dir), int(rel))
    return sorted(out, key=lambda r: (ORDER.index(r["model"]), r["tag"]))


HYB_SPEC_MD = DOC / "T2019_HYB_SPEC.md"
HYB_ID, RES_ID = "T2019.HYB.d1", "T2019.HYB.res"
RES_SRC = {5: ("T2019.HARC.both", "HAR-C"), 22: ("T2019.LGB.both", "LightGBM")}  # резерв по (63); совпадает с `t4c4.t2019h.RESERVE` (тест)


def res_src(fix_dir: Path = FIX_DIR) -> dict:
    """Резерв по (63): модель — `RES_SRC` (h5 — HAR-C, h22 — LightGBM), id единицы — точная версия модели в манифесте выпуска (тег `both` или `exact`).
    R13: у LightGBM h22 рекомендованной стала простая версия, id точной сменился `T2019.LGB.both` → `T2019.LGB.exact`; константа `RES_SRC` — выпуск R12. Нет единственной точной — id из `RES_SRC`."""
    out = {}
    for h, (i, m) in RES_SRC.items():
        c = [v["id"] for v in fix_versions(h, fix_dir) if v["model"] == m and v["tag"] in ("both", "exact")]
        out[h] = (c[0] if len(c) == 1 else i, m)
    return out


def hyb_units(fix_dir: Path = FIX_DIR) -> list:
    """Гибрид: h1 — D1 над B0 = L (`src` hyb, считается); h5, h22 — резерв (`src` res, копия ряда `res_id`, не считается и не регистрируется)."""
    base = {"model": "Гибрид", "n_inputs": None, "m17_full": None, "series": []}
    out = [{**base, "id": HYB_ID, "tag": "hyb", "h": 1, "src": "hyb", "kl": "D1 над L", "series_id": "D1(T3c5.F2f)"}]
    return out + [{**base, "id": RES_ID, "tag": "res", "h": h, "src": "res", "kl": "резерв", "series_id": f"резерв = {m}", "res_id": i, "res_name": m}
                  for h, (i, m) in res_src(fix_dir).items()]


def all_units(fix_dir: Path = FIX_DIR) -> list:
    """Все единицы расчёта: версии FIX, три ряда M7 и гибрид; запись: id, model, tag, h, src ('fix' | 'm7' | 'hyb' | 'res'), ..."""
    units = [{**v, "src": "fix"} for h in HS for v in fix_versions(h, fix_dir)]
    for name, code, key in M7_ROWS:
        units += [{"id": f"T2019.{code}", "model": name, "tag": "m7", "h": h, "src": "m7", "key": key, "kl": "KL0",
                   "series_id": f"M7-{code}", "series": [], "n_inputs": None, "m17_full": None} for h in HS]
    return units + hyb_units(fix_dir)


def ref_units(fix_dir: Path = FIX_DIR) -> list:
    """Прежние версии (манифесты до (59)), которых нет среди текущих (модель, h, id ряда, КЛ): справочные строки `tag = ref` (была точной) или `refr` (была рекомендованной), id и регистрация прежние.
    Прежняя `rec`, совпавшая рядом с текущей `both`, отдельной строки не получает. Нет архива — пусто."""
    arh = Path(fix_dir) / REF_DIR
    if not all((arh / f"FIX_h{h}{REF_SUFFIX}.json").exists() for h in HS):
        return []
    cur = {(h, v["model"], v["series_id"], v["kl"]) for h in HS for v in fix_versions(h, fix_dir)}  # ряд — по id (Р5-FIXR6): список файлов манифеста дополняется (full-файл версии)
    ids = {(v["id"], h) for h in HS for v in fix_versions(h, fix_dir)}
    out = []
    for h in HS:
        for v in fix_versions(h, arh, REF_SUFFIX):
            if (h, v["model"], v["series_id"], v["kl"]) in cur:
                continue
            if (v["id"], h) in ids:
                raise ValueError(f"справочная {v['id']} h={h} совпала по id с текущей версией")
            out.append({**v, "tag": "ref" if v["tag"] == "exact" else "refr", "was": v["tag"], "src": "fix"})  # refr — прежняя рекомендованная, заменённая новым выпуском FIX (Р5-FIXR6)
    return out


def units_all(fix_dir: Path = FIX_DIR) -> list:
    """Единицы `--write`: текущие версии FIX, три ряда M7 и справочные прежние."""
    return all_units(fix_dir) + ref_units(fix_dir)


def snapshot(units: list, fix_dir: Path = FIX_DIR) -> dict:
    """Снимок входов `--write`: sha манифестов FIX, список единиц, sha списка (защита от ручной правки)."""
    man = {str(h): _sha(Path(fix_dir, f"FIX_h{h}.json").read_bytes()) for h in HS}
    rel = {str(h): fix_manifest(h, fix_dir).get("release") for h in HS}  # R13: номер выпуска FIX, из которого собран снимок (свежесть, `stale`)
    return {"manifests_sha256": man, "releases": rel, "units": units, "units_sha256": _sha(json.dumps(units, sort_keys=True).encode())}


def stale(doc: Path, fix_dir: Path = FIX_DIR) -> list:
    """Свежесть снимка (класс № 178 наоборот: живой выход по устаревшему снимку остаётся зелёным): замечания, если манифесты FIX
    другого выпуска или переизданы после `--write` (sha манифестов снимка ≠ живых). Нет снимка — пусто (об этом говорит `load_snapshot`)."""
    p = Path(doc) / SNAP_NAME
    if not p.exists():
        return []
    s = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for h in HS:
        live_rel, snap_rel = fix_manifest(h, fix_dir).get("release"), (s.get("releases") or {}).get(str(h))
        live_sha, snap_sha = _sha(Path(fix_dir, f"FIX_h{h}.json").read_bytes()), (s.get("manifests_sha256") or {}).get(str(h))
        if snap_sha != live_sha or snap_rel != live_rel:
            out.append(f"{SNAP_NAME}: снимок не того выпуска FIX (h{h}: выпуск снимка {snap_rel if snap_rel is not None else 'не записан'}, живой {live_rel}"
                       f"{'; манифест переиздан' if snap_rel == live_rel else ''}): сначала t2019 --write")
    return out


def save_snapshot(doc: Path, units: list, fix_dir: Path = FIX_DIR) -> None:
    (Path(doc) / SNAP_NAME).write_text(json.dumps(snapshot(units, fix_dir), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load_snapshot(doc: Path) -> list | None:
    """Единицы из снимка; нет файла — None; sha списка не сошёлся — ValueError."""
    p = Path(doc) / SNAP_NAME
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    if _sha(json.dumps(s["units"], sort_keys=True).encode()) != s["units_sha256"]:
        raise ValueError(f"{SNAP_NAME}: sha списка единиц не сошёлся (снимок правили руками)")
    return s["units"]


def _sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def params_sha(fix_dir: Path = FIX_DIR) -> str:
    """sha256 спецификации и манифестов FIX (меняется, если манифесты переизданы)."""
    return _sha(SPEC_MD.read_bytes(), *(Path(fix_dir, f"FIX_h{h}.json").read_bytes() for h in HS))


def code_sha() -> str:
    d = Path(__file__).parent
    return _sha(*(f"{p.name}:".encode() + p.read_bytes() for p in sorted(d.glob("*.py"))))


def hyb_params_sha(fix_dir: Path = FIX_DIR) -> str:
    """sha256 спецификаций (тест 2019 и гибрид), манифеста FIX h1 и склада M10 (состояния D1)."""
    m10 = ROOT / "data/regen/gl3v/T4/C1_m10_tables.full.parquet"
    return _sha(SPEC_MD.read_bytes(), HYB_SPEC_MD.read_bytes(), Path(fix_dir, "FIX_h1.json").read_bytes(), m10.read_bytes())


def hyb_code_sha() -> str:
    """sha256 кода пакета `t2019` и модуля гибрида `t4c4/t2019h.py`."""
    return _sha(code_sha().encode(), (ROOT / "models_v2/gl3v/t4c4/t2019h.py").read_bytes())
