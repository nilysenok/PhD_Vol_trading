"""Отчётный прогон T2 (scope full): замороженная итоговая спецификация горизонта h, шаги 2017…2026, три зерна.

CLI: python3 -m models_v2.gl3v.t2.full --h {1,5,22} [--dec ФАЙЛ] [--dry-run]. Запускает дирижёр.
Спецификация — FREEZE из decisions_h<h>.r2.json (если есть), иначе из decisions_h<h>.json; id прогона = T2-FULL + суффикс файла решений
(`.r2`, `.r2a`) — разные спецификации не делят ряды. Регистрация (scope full) — до расчёта; готовые ряды продолжаются с диска, если их
спецификация та же. Ключи L0 full: D1/D2 по 2017–2025 и 2026 отдельной строкой (evalq.YEARS_D1, evalq.y2026).
--dry-run печатает спецификацию и число шагов и ничего не регистрирует и не считает. Порядок строк: до 2021 — как у оригинала, позже — по (дата, бумага).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2 import ctx as C, level, steps, store
from models_v2.gl3v.t2.spec import SEEDS, Spec

YEARS = tuple(range(2017, 2027))


def frozen(h: int, dec: str | None = None):
    """(спецификация, FREEZE, файл решений) горизонта h; отказ, если спецификации нет или она требует таблицу HP, которой для full нет."""
    cand = [Path(dec)] if dec else [store.OUT / f"decisions_h{h}.r2.json", store.OUT / f"decisions_h{h}.json"]
    src = next((c for c in cand if c.exists()), None)
    if src is None:
        raise SystemExit(f"h={h}: нет файла решений {[str(c) for c in cand]}")
    fz = json.loads(src.read_text()).get("FREEZE")
    if not fz:
        raise SystemExit(f"{src}: нет FREEZE — цепочка не завершена")
    sp = Spec(**fz["spec"])
    if sp.hp == "x4b":
        raise SystemExit(f"h={h}: спецификация с HP-таблицей X4b — для full нужен куб по годам 2022–2026, не предусмотрен")
    return sp, fz, src


def full_id(h: int, src: Path) -> str:
    return "T2-FULL" + src.stem.split(f"_h{h}", 1)[1]


def code_sha() -> str:
    return hashlib.sha256((steps.code_sha() + Path(__file__).read_text(encoding="utf-8")).encode()).hexdigest()


def plan(h: int, sp: Spec, fz: dict, src: Path) -> dict:
    id_ = full_id(h, src)
    return {"id": id_, "h": h, "scope": "full", "decisions": str(src), "last_id": fz["last_id"], "spec": sp.d(), "years": list(YEARS),
            "seeds": list(SEEDS), "steps": len(YEARS) * len(SEEDS),
            "outputs": [str(store.path(id_, h, s)) for s in SEEDS] + [str(store.OUT / f"FULL_h{h}{id_[7:]}.json")]}


def register(id_: str, h: int, sp: Spec, fz: dict) -> None:
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == id_ and r["h"] == str(h)]
    if rows:
        if rows[0]["code_sha"] != code_sha():
            raise RuntimeError(f"{id_} h={h}: код изменён после регистрации — нужен новый id")
        return
    reestr.register(id_, "T2", "1", "full", code_sha(), sp.sha(seeds=list(SEEDS), scope="full", years=list(YEARS), spec_sha=fz["spec_sha"]),
                    note=f"FULL: итоговая спецификация h={h} ({fz['last_id']}), 2017–2026, 3 зерна", h=h)


def compute(id_: str, h: int, sp: Spec) -> None:
    cx = None
    for seed in SEEDS:
        if store.path(id_, h, seed).exists():
            old = json.loads(store.meta_path(id_, h).read_text()).get("spec")
            if old != sp.d():
                raise RuntimeError(f"{id_} h={h}: готовый ряд другой спецификации {old} ≠ {sp.d()}")
            continue
        cx = cx or C.Ctx(h, sp.feat, sp.extra, sp.cols8, scope="full")
        t0 = time.time()
        df = steps.run_config(cx, sp, seed, years=YEARS)
        if sp.level != "S0":
            df = level.apply(cx, sp, seed, df, sp.level, YEARS)
        store.save(id_, h, seed, df, code_sha(), sp.d(), time.time() - t0)
        print(f"[{time.strftime('%H:%M:%S')}] h={h} {id_} seed={seed} {time.time() - t0:.0f}s trees={df.groupby('step')['trees'].first().tolist()}", flush=True)


def keys_l0(id_: str, h: int) -> dict:
    """Ключи L0 full по зёрнам и среднее: D1, D2 (2017–2025), Y2026 (строки 2026), по годам."""
    out = {}
    for s in SEEDS:
        d = pd.read_parquet(store.path(id_, h, s)).rename(columns={"y": "rv", "F": "f"})
        L = evalq.align({"m": d[["date", "ticker", "rv", "f"]]})
        out[str(s)] = {"D1": float(evalq.d1(L, ["m"])["m"]), "D2": float(evalq.d2(L, ["m"])["m"]), "Y2026": float(evalq.y2026(L, ["m"])["m"]),
                       "years": {str(int(y)): float(v) for y, v in evalq.by_year(L, ["m"])["m"].items()}, "n_2026": int((L["year"] == 2026).sum())}
    out["mean"] = {k: float(np.mean([out[str(s)][k] for s in SEEDS])) for k in ("D1", "D2", "Y2026")}
    return out  # ключи — строки (json sort_keys не сортирует смесь str/int)


def finish(id_: str, h: int, src: Path) -> dict:
    """Без пересчёта: ряды сохранены этой регистрацией (sha кода в мете = в реестре); пишет JSON и строку res.
    Текущий sha full.py ≠ зарегистрированному, если исправлена запись итога — расхождение раскрывается в JSON."""
    reg = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == id_ and r["h"] == str(h)]
    if not reg:
        raise SystemExit(f"{id_} h={h}: нет строки reg")
    meta = json.loads(store.meta_path(id_, h).read_text())
    if meta["code_sha"] != reg[0]["code_sha"] or not store.exists(id_, h):
        raise SystemExit(f"{id_} h={h}: ряды получены не этой регистрацией (meta {meta['code_sha'][:8]} ≠ reg {reg[0]['code_sha'][:8]}) или не все")
    fix = None if code_sha() == reg[0]["code_sha"] else {"series_code_sha": meta["code_sha"], "current_code_sha": code_sha(),
                                                          "what": "ряды посчитаны кодом series_code_sha; исправлена только запись итога (ключи JSON — строки) и добавлен --finish"}
    return _write(id_, h, src, keys_l0(id_, h), fix)


def _write(id_: str, h: int, src: Path, k: dict, fix: dict | None) -> dict:
    out = store.OUT / f"FULL_h{h}{id_[7:]}.json"
    out.write_text(json.dumps({"id": id_, "h": h, "decisions": str(src), "keys": k, "code_fix": fix}, indent=1, sort_keys=True))
    if not any(r["kind"] == "res" and r["id"] == id_ and r["h"] == str(h) for r in reestr.read()):
        reestr.record(id_, k["mean"]["D1"], h=h)
    print(f"h={h} {id_} D1(2017–2025)={k['mean']['D1']:.5f} D2={k['mean']['D2']:.5f} Y2026={k['mean']['Y2026']:.5f}", flush=True)
    return k


def run(h: int, dec: str | None, dry: bool, fin: bool = False) -> int:
    sp, fz, src = frozen(h, dec)
    pl = plan(h, sp, fz, src)
    print(json.dumps(pl, ensure_ascii=False, indent=1))
    if dry:
        print("dry-run: ничего не зарегистрировано и не посчитано")
        return 0
    id_ = pl["id"]
    if fin:
        finish(id_, h, src)
        return 0
    register(id_, h, sp, fz)
    compute(id_, h, sp)
    _write(id_, h, src, keys_l0(id_, h), None)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--dec", default=None, help="файл решений с FREEZE (по умолчанию decisions_h<h>.r2.json, иначе decisions_h<h>.json)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finish", action="store_true", help="без пересчёта: проверить сохранённые ряды, записать JSON и res")
    a = ap.parse_args()
    return run(a.h, a.dec, a.dry_run, a.finish)


if __name__ == "__main__":
    raise SystemExit(main())
