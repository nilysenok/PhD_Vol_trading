"""T3: ступени S0 (dart, 1 seed) и S1a (gbdt + ES, 3 seed) для одного h: регистрация ДО расчёта, расчёт, запись.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.run_s01 <h> <файл_таблицы_json>
Решающая метрика — D1 dev = среднее годовых QLIKE 2017–2021 (evalq.d1); для S1a — среднее D1 по 3 seed (и каждый seed отдельно).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3 import core

YEARS = range(2017, 2022)
SEEDS = (42, 43, 44)


def register(cfg: str, h: int, boosting: str, note: str) -> None:
    reestr.register(f"T3.{cfg}", "T3", "1", "dev", core.sha_file(Path(core.__file__)),
                    core.sha_params(core.make_params(h, boosting, 42)), note, h=h)


def main(h: int, out: Path) -> None:
    register("S0", h, "dart", "воспроизведение: dart, json, медиана, D-деление, 1 seed")
    register("S1a", h, "gbdt", "gbdt + ES(50) по l2(ln) на блоке Y-1, 3 seed 42-44")
    frames = {"S0": core.run_config(f"T3.S0", h, "dart", 42)["fc"]}
    es_trees = {}
    for s in SEEDS:
        r = core.run_config("T3.S1a", h, "gbdt", s)
        frames[f"S1a_s{s}"] = r["fc"]
        es_trees[s] = [(m["year"], m["best_iteration"]) for m in r["meta"]["steps"]]
    L = evalq.align(frames)
    names = list(frames)
    d1 = evalq.d1(L, names, years=YEARS)
    by = evalq.by_year(L, names).loc[list(YEARS)]
    s1a = [f"S1a_s{s}" for s in SEEDS]
    res = {"h": h, "n_rows": int(L["year"].isin(list(YEARS)).sum()), "D1": d1.to_dict(),
           "D1_S1a_mean_seeds": float(d1[s1a].mean()), "D1_S1a_seed_range_pct": float((d1[s1a].max() - d1[s1a].min()) / d1[s1a].mean() * 100),
           "by_year": {c: by[c].round(4).to_dict() for c in names}, "best_iteration": es_trees}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    reestr.record(f"T3.S0", float(d1["S0"]), h=h)
    reestr.record(f"T3.S1a", res["D1_S1a_mean_seeds"], h=h)
    print(json.dumps(res, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
