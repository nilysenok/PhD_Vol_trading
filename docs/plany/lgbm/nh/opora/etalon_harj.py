"""Эталонный прогон движка HAR-J отдельным процессом (В25-OPORA, G9). Запуск из корня копии LightGBM:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj python3 docs/plany/lgbm/nh/opora/etalon_harj.py КАТАЛОГ

Вызываются только чистые функции движка: `load_panel("full")`, `forecast`, `run_test`, `series_sha`. Результат пишется в КАТАЛОГ (копия LightGBM), в копию HAR-J не пишется ничего.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_spec as S
from models_v2.gl3v.harj_k3 import k3_dvizhok as D

CELL = S.Kl("K14.L6250.J5-6-8-10-12.W62.U125", 0.625, (5, 6, 8, 10, 12), 62, 1.25)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p, sha = D.load_panel("full"), {}
    for h in (1, 5, 22):
        fr, _ = CD.forecast(p, CELL, h, "full")
        tf, _ = CD.run_test(p, CELL, h)
        fr.to_parquet(out / f"ETALON_h{h}.parquet", index=False)
        tf.to_parquet(out / f"ETALON_T2019_h{h}.parquet", index=False)
        sha[f"full_h{h}"], sha[f"test2019_h{h}"] = CD.series_sha(fr), CD.series_sha(tf)
        print(h, len(fr), len(tf), sha[f"full_h{h}"][:12], sha[f"test2019_h{h}"][:12], flush=True)
    (out / "ETALON_SHA.json").write_text(json.dumps(sha, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
