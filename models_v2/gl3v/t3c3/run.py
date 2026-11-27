"""T3, цикл 3: CLI расчёта и проверок. Расчёт: register <scope> → compute <scope> <seed> (по зерну) → finish <scope>.

OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.t3c3.run register dev | compute dev 42 | finish dev | --check-reg | --check-dev | --check-frozen
Неизвестная команда — отказ (rc 2) до любой записи. Проверки ничего не пишут.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c3 import fit

SERIES = {"dev": (("T3c3.NOES", "NOES"),), "full": (("T3c3.NOES.full", "NOES"), ("T3c3.F2base.full", "F2base"))}
USAGE = "register|compute|finish <dev|full> [seed]; --check-reg | --check-dev | --check-frozen"


def check_reg() -> int:
    """Каждый записанный ряд T3c3.* не старше своей регистрации; ряд без регистрации — отказ."""
    reg = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == "22" and r["id"].startswith("T3c3.")}
    bad = []
    for p in sorted(fit.OUT.glob("T3c3.*.h22.s*.parquet")):
        i = p.name.split(".h22.")[0]
        r = reg.get(i)
        if r is None or p.stat().st_mtime < datetime.fromisoformat(r["time"]).timestamp():
            bad.append(p.name)
    print(f"регистраций T3c3: {len(reg)}; рядов раньше регистрации или без неё: {bad if bad else 0}")
    return 1 if bad else 0


def check_series(scope: str) -> int:
    """n деревьев = n_json на всех шагах, fit совпадает с T3c2.M1 (n_fit, max_tp_fit), спецификация в JSON = ожидаемая."""
    n_json, bad, steps = fit.noes_spec()["ntrees"][0], [], 0
    for cfg, kind in SERIES[scope]:
        for s in fit.SEEDS:
            p = fit.OUT / f"{cfg}.h22.s{s}.json"
            if not p.exists():
                print(f"нет {p.name}")
                return 1
            m = json.loads(p.read_text())
            want = fit.noes_spec() if kind == "NOES" else fit.base_spec()
            if json.dumps(m["spec"], sort_keys=True) != json.dumps(want, sort_keys=True) or m["scope"] != scope:
                bad.append((cfg, s, "spec"))
            if kind != "NOES":
                continue
            if scope == "dev":
                ref = json.loads((fit.OUT / f"T3c2.M1.h22.s{s}.json").read_text())["steps"]
                for a, b in zip(m["steps"], ref):
                    steps += 1
                    if not (1 <= a["n_trees"] <= n_json == a["n_max"] and a["n_fit"] == b["n_fit"] and a["max_tp_fit"] == b["max_tp_fit"] and a["n_test"] == b["n_test"]):
                        bad.append((cfg, s, a["year"]))
            else:
                steps += len(m["steps"])
                bad += [(cfg, s, a["year"]) for a in m["steps"] if not 1 <= a["n_trees"] <= n_json == a["n_max"]]
    print(f"{scope}: шагов проверено {steps}, n_json {n_json}; отклонений: {bad if bad else 0}")
    return 1 if bad else 0


def check_frozen() -> int:
    """sha закрытых t3/*.py совпадает с записанным в JSON рядов при расчёте."""
    now, bad = fit.closed_sha(), []
    for p in sorted(fit.OUT.glob("T3c3.*.h22.s[0-9]*.json")):
        old = json.loads(p.read_text()).get("closed_sha", {})
        bad += [f"{p.name}:{k}" for k, v in old.items() if now.get(k) != v]
    print(f"закрытых файлов t3: {len(now)}; изменено после расчёта: {bad if bad else 0}")
    return 1 if bad else 0


def compute(scope: str, seed: int) -> None:
    for cfg, kind in SERIES[scope]:
        if not (fit.OUT / f"{cfg}.h22.s{seed}.parquet").exists():
            fit.run_series(cfg, kind, scope, seed)
            print(f"{cfg} seed={seed} готов", flush=True)


def main(a: list) -> int:
    if len(a) == 1 and a[0] == "--check-reg":
        return check_reg()
    if len(a) == 1 and a[0] == "--check-dev":
        return check_series("dev")
    if len(a) == 1 and a[0] == "--check-full":
        return check_series("full")
    if len(a) == 1 and a[0] == "--check-frozen":
        return check_frozen()
    if len(a) >= 2 and a[0] in ("register", "compute", "finish") and a[1] in SERIES:
        if a[0] == "register" and len(a) == 2:
            fit.register(a[1])
        elif a[0] == "compute" and len(a) == 3 and a[2].isdigit() and int(a[2]) in fit.SEEDS:
            compute(a[1], int(a[2]))
        elif a[0] == "finish" and len(a) == 2:
            fit.finish(a[1])
        else:
            print(USAGE)
            return 2
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
