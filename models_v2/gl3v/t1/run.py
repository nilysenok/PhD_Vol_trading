"""T1: запуск цикла 1 (dev). python3 -m models_v2.gl3v.t1.run --a | --b"""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from models_v2.gl3v.t1 import cycle, perm, shapley

warnings.filterwarnings("ignore", message=".*matmul.*")


def main(argv: list) -> int:
    DOCS = cycle.DOCS
    DOCS.mkdir(parents=True, exist_ok=True)
    if "--a" in argv:
        tabs, chosen = [], {}
        for h in cycle.H3:
            t, ch, _ = cycle.phase_a(h)
            tabs.append(t)
            chosen[h] = ch
        pd.concat(tabs, ignore_index=True).to_csv(DOCS / "phaseA_stages.csv", index=False)
        (DOCS / "phaseA_chosen.json").write_text(json.dumps(chosen, indent=1))
        print(json.dumps(chosen))
    if "--b" in argv:
        chosen = {int(k): v for k, v in json.loads((DOCS / "phaseA_chosen.json").read_text()).items()}
        rows = []
        for h in cycle.H3:
            _, _, L = cycle.phase_a(h)
            rows.append(cycle.phase_b(h, chosen[h], cycle.ctrl_deltas(L, h, cycle.ev("K0", {}, h))))
        pd.concat(rows, ignore_index=True).to_csv(DOCS / "phaseB_chain.csv", index=False)
    if "--perm" in argv:
        perm.table().to_csv(DOCS / "controls_perm.csv", index=False)
    if "--c" in argv:
        b = pd.read_csv(DOCS / "phaseB_chain.csv")
        sh, yrs = [], []
        for h in cycle.H3:
            on = json.loads(b[(b["h"] == h) & (b["stage"] == "FINAL")]["variant"].iloc[0])
            df, frames = shapley.shapley(on, h)
            df["final_vs_K0"] = df.attrs["final"]
            sh.append(df)
            yrs.append(shapley.by_year(frames, list(on), h))
        pd.concat(sh).to_csv(DOCS / "phaseC_shapley.csv", index=False)
        pd.concat(yrs).to_csv(DOCS / "phaseC_years.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
