"""CLI листа В15-S0. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root R MODE
MODE: --audit | --fit ВАРИАНТ --h H [--seed S] [--scheme P|D|E1] [--budget МИН] | --status | --known | --known-h5 | --score 22|5 [--scheme E1] | --noexcl
--audit — аудит 211 внешних признаков, запись `docs/plany/lgbm/s0/AUDIT_*.csv`; --fit — обучение недостающих шагов (rc 3 — повторить; h5: схема P = окно GF175 `fit5`, E1 = окно карточек `fit5e`);
--known — известные ответы h22 (ENS.K, печатный S0); --known-h5 — GF175, H5-7.SREZ и печатный S0 h5 (побитно); --noexcl — справочный прогон S0-0 h22 seed 42 без исключения пар IRAO;
`--gate`, `--full` и неизвестное — отказ (rc 2) без чтения и записи. Только dev (t⁺ ≤ 31.12.2021).
"""
from __future__ import annotations

import sys
from pathlib import Path

MODES = ("--audit", "--status", "--known", "--known-h5", "--noexcl")
VARIANTS = ("S0-0", "S0-1", "S0-2", "S0-3")


def parse(a: list) -> tuple:
    """(режим, словарь аргументов) или (None, сообщение)."""
    if "--gate" in a or "--full" in a:
        return None, "отказ: режимы --gate и --full в этом листе не запускаются (только dev)"
    o, mode, i = {"budget": 9.0, "scheme": "P", "seed": None, "h": None, "variant": None, "root": None, "score": None}, [], 0
    while i < len(a):
        x, nxt = a[i], (a[i + 1] if i + 1 < len(a) else None)
        if x in MODES:
            mode.append(x)
        elif x == "--fit" and nxt in VARIANTS:
            mode.append(x)
            o["variant"], i = nxt, i + 1
        elif x == "--score" and nxt in ("22", "5", "1"):
            mode.append(x)
            o["score"], i = int(nxt), i + 1
        elif x == "--h" and nxt in ("22", "5", "1"):
            o["h"], i = int(nxt), i + 1
        elif x == "--seed" and nxt in ("42", "43", "44"):
            o["seed"], i = int(nxt), i + 1
        elif x == "--scheme" and nxt in ("P", "D", "E1"):
            o["scheme"], i = nxt, i + 1
        elif x == "--data-root" and nxt:
            o["root"], i = nxt, i + 1
        elif x == "--budget" and nxt and nxt.replace(".", "", 1).isdigit():
            o["budget"], i = float(nxt), i + 1
        else:
            return None, f"отказ: неизвестный аргумент {x!r}"
        i += 1
    if len(mode) != 1 or o["root"] is None or (mode[0] == "--fit" and o["h"] is None):
        return None, "использование: --data-root R (--audit | --fit S0-N --h 22|5|1 [--seed S] [--scheme P|D] [--budget МИН] | --status | --known | --score H)"
    return mode[0], {**o, "mode": mode[0]}


def main(a: list) -> int:
    mode, o = parse(a)
    if mode is None:
        print(o)
        return 2
    repo = Path(__file__).resolve().parents[3]
    if mode == "--audit":
        from models_v2.gl3v.lgbm_s0 import svod
        for k, v in svod.write_all(o["root"], repo).items():
            print(f"{k}: {v}")
        return 0
    from models_v2.gl3v.lgbm_s0 import fit
    if mode == "--noexcl":
        from models_v2.gl3v.lgbm_s0 import fit5
        done, total, sec = fit5.run_noexcl(o["root"], 60.0 * o["budget"])
        print(f"S0-0 h22 P без исключения seed 42: шагов {done}/{total}, {sec:.0f} с")
        return 0 if done == total else 3
    if mode == "--fit":
        seeds = fit.SEEDS if o["seed"] is None else (o["seed"],)
        if o["h"] == 5:
            from models_v2.gl3v.lgbm_s0 import fit5, fit5e
            done, total, sec = (fit5e if o["scheme"] == "E1" else fit5).run(o["root"], o["variant"], seeds, 60.0 * o["budget"])
        else:
            done, total, sec = fit.run(o["root"], o["variant"], o["h"], seeds, 60.0 * o["budget"], o["scheme"])
        print(f"{o['variant']} h{o['h']}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    from models_v2.gl3v.lgbm_s0 import score
    return score.main(mode, o, repo)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
