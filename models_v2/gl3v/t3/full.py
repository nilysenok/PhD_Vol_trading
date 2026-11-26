"""Отчётный прогон T3 (LightGBM, scope full): замороженная итоговая спецификация F горизонта h, шаги 2017…2026, три зерна.

CLI: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.full --h {1,5,22} [--hp-ext median] [--dry-run]. Запускает дирижёр.
Спецификация — `fstage.final_spec(h)` (цепочка принятых ступеней + S4 + K); ничего не подбирается на full. Регистрация (id T3-FULL, scope full)
— до расчёта; готовые ряды продолжаются с диска (отказ перезаписи — в eng.run). Ключи L0 full: D1/D2 по 2017–2025 и 2026 отдельной строкой.
Если в F есть HP по годам (S4), на шагах 2022…2026 таблицы нет: без `--hp-ext median` запуск отказывает; с ним HP шага ≥ 2022 — покомпонентная
медиана (s4.med_hp) выборов 2018–2021 (только dev, будущее не читается). --dry-run печатает спецификацию и число шагов и ничего не пишет и не считает.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr, wf
from models_v2.gl3v.t3 import core, eng, fstage, keys, post, s4, stage

ID = "T3-FULL"
YEARS = wf.STEPS["full"]
SEEDS = stage.SEEDS3
CODE = eng.code_sha(eng.__file__, core.__file__, post.__file__, stage.__file__, s4.__file__, fstage.__file__, keys.__file__, __file__)


def frozen(h: int, hp_ext: str | None):
    """(спецификация для шагов 2017…2026, K, вариант S4). Отказ: HP по годам есть, а правила для 2022+ не названо."""
    spec, kind, v4 = fstage.final_spec(h)
    spec = json.loads(json.dumps(spec))
    if spec["hp_by_year"]:
        if hp_ext != "median":
            raise SystemExit(f"h={h}: в F есть HP по годам ({v4}), для шагов 2022…2026 таблицы нет — нужен явный --hp-ext median (медиана выборов 2018–2021)")
        med = s4.med_hp([spec["hp_by_year"][str(Y)] for Y in range(2018, 2022)])
        spec["hp_by_year"].update({str(Y): med for Y in range(2022, 2027)})
    return spec, kind, v4


def plan(h: int, spec: dict, kind, v4, hp_ext) -> dict:
    return {"id": ID, "h": h, "scope": "full", "spec": spec, "K": kind, "S4": v4, "hp_ext": hp_ext, "years": list(YEARS), "seeds": list(SEEDS),
            "steps": len(YEARS) * len(SEEDS), "outputs": [str(eng.OUT / f"{ID}.h{h}.s{s}.parquet") for s in SEEDS] + [str(stage.DOC / f"FULL_h{h}.json")]}


def key_of(spec: dict, kind, h: int) -> str:
    return eng.spec_sha({"full": spec, "k": kind, "years": list(YEARS)}, h, SEEDS)


def register(h: int, spec: dict, kind, v4) -> None:
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == ID and r["h"] == str(h)]
    if rows:
        keys.check_cached(reestr.read(), ID, h, key_of(spec, kind, h), CODE)  # повтор после прерывания: ключ и код те же
        return
    reestr.register(ID, "T3", "1", "full", CODE, key_of(spec, kind, h), f"FULL: F h={h} (S4={v4}, K={kind}), 2017–2026, 3 зерна", h=h)


def compute(h: int, spec: dict, kind) -> None:
    for seed in SEEDS:
        if (eng.OUT / f"{ID}.h{h}.s{seed}.parquet").exists():
            continue
        t0 = time.time()
        eng.run(ID, spec, h, seed, years=YEARS, kind=kind, scope="full")
        print(f"[{time.strftime('%H:%M:%S')}] h={h} {ID} seed={seed} {time.time() - t0:.0f}s", flush=True)


def keys_l0(h: int) -> dict:
    """Ключи L0 full по зёрнам и среднее: D1, D2 (2017–2025), Y2026, по годам."""
    out = {}  # ключи — только строки (json sort_keys не сравнивает str и int)
    for s in SEEDS:
        L = evalq.align({"m": pd.read_parquet(eng.OUT / f"{ID}.h{h}.s{s}.parquet")})
        out[str(s)] = {"D1": float(evalq.d1(L, ["m"])["m"]), "D2": float(evalq.d2(L, ["m"])["m"]), "Y2026": float(evalq.y2026(L, ["m"])["m"]),
                       "years": {str(int(y)): float(v) for y, v in evalq.by_year(L, ["m"])["m"].items()}, "n_2026": int((L["year"] == 2026).sum())}
    out["mean"] = {k: float(np.mean([out[str(s)][k] for s in SEEDS])) for k in ("D1", "D2", "Y2026")}
    return out


def finish(h: int, hp_ext: str | None) -> int:
    """Без пересчёта: проверить, что сохранённые ряды получены регистрацией (ключ спецификации и данных), записать FULL_h*.json и строку res."""
    spec, kind, v4 = frozen(h, hp_ext)
    reg = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == ID and r["h"] == str(h)]
    if not reg or reg[0]["params_sha"] != key_of(spec, kind, h):
        raise SystemExit(f"h={h}: регистрации нет или ключ (спецификация, зёрна, HP, данные) не совпал — ряды не этой регистрации")
    if not keys.json_matches(eng.OUT, ID, h, SEEDS, spec, kind):
        raise SystemExit(f"h={h}: спецификация в JSON рядов не совпала с ожидаемой")
    same = reg[0]["code_sha"] == CODE
    print(f"h={h}: ключ совпал; code_sha реестра {reg[0]['code_sha'][:8]}, сейчас {CODE[:8]} — " + ("тот же" if same else "ИЗМЕНЁН: исправлена только запись итога (full.py, ключи JSON строками)"))
    k = keys_l0(h)
    out = {"id": ID, "h": h, "spec": spec, "K": kind, "keys": k, "code_sha_reg": reg[0]["code_sha"], "code_sha_now": CODE, "finish_without_recompute": True}
    (stage.DOC / f"FULL_h{h}.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    if not any(r["kind"] == "res" and r["id"] == ID and r["h"] == str(h) for r in reestr.read()):
        reestr.record(ID, k["mean"]["D1"], h=h)
    print(f"h={h} FULL D1(2017–2025)={k['mean']['D1']:.5f} D2={k['mean']['D2']:.5f} Y2026={k['mean']['Y2026']:.5f}", flush=True)
    return 0


def run(h: int, hp_ext: str | None, dry: bool) -> int:
    spec, kind, v4 = frozen(h, hp_ext)
    print(json.dumps(plan(h, spec, kind, v4, hp_ext), ensure_ascii=False, indent=1, default=float))
    if dry:
        print("dry-run: ничего не зарегистрировано и не посчитано")
        return 0
    register(h, spec, kind, v4)
    compute(h, spec, kind)
    k = keys_l0(h)
    (stage.DOC / f"FULL_h{h}.json").write_text(json.dumps({"id": ID, "h": h, "spec": spec, "K": kind, "keys": k}, indent=1, sort_keys=True, default=float))
    if not any(r["kind"] == "res" and r["id"] == ID and r["h"] == str(h) for r in reestr.read()):
        reestr.record(ID, k["mean"]["D1"], h=h)
    print(f"h={h} FULL D1(2017–2025)={k['mean']['D1']:.5f} D2={k['mean']['D2']:.5f} Y2026={k['mean']['Y2026']:.5f}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True, choices=(1, 5, 22))
    ap.add_argument("--hp-ext", default=None, choices=("median",), help="HP шагов 2022…2026 при S4: медиана выборов 2018–2021")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finish", action="store_true", help="без пересчёта: проверить ключ, записать FULL_h*.json и res по сохранённым рядам")
    a = ap.parse_args()
    if a.finish:
        return finish(a.h, a.hp_ext)
    return run(a.h, a.hp_ext, a.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
