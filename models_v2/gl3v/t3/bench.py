"""Замер 10 задач (первый гейт карточки, разд. 0): время одного обучения шага для S0 (dart) и S1a (gbdt).

Ничего не сохраняется в репозитории и не оценивается (QLIKE не считается): это замер стоимости, не расчёт.
Запуск: python3 -m models_v2.gl3v.t3.bench <файл_json_для_результата>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from models_v2.gl3v.common import wf
from models_v2.gl3v.t3 import core

# (boosting, h, шаг Y): 6 × S1a (3 h × шаги 2017 и 2021), 4 × S0 (h5 × 2017, 2021; h1, h22 × 2021)
TASKS = [("gbdt", h, Y) for h in (5, 22, 1) for Y in (2017, 2021)] + \
        [("dart", 5, 2017), ("dart", 5, 2021), ("dart", 1, 2021), ("dart", 22, 2021)]


def main(out: Path) -> None:
    cache, res = {}, []
    for boosting, h, Y in TASKS:
        if h not in cache:
            cache[h] = core.prepare(h)
        pr, X, y, _ = cache[h]
        st = wf.split(pr, Y, mode="diss")
        m = core.fit_step(pr, X, y, st, boosting, h, 42)["meta"]
        res.append({"boosting": boosting, "h": h, "Y": Y, **{k: m[k] for k in
                    ("n_fit", "n_es", "n_trees", "best_iteration", "n_estimators", "wall_s", "cpu_s", "warnings")}})
        print(json.dumps(res[-1], ensure_ascii=False), flush=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
