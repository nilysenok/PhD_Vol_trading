"""UPR9: командная строка. `--register CELL` (до счёта), `--dev CELL` (лестница dev), `--full CELL` (просмотр принятой), `--ref` (справочная строка XG22), проверки `--card-check`, `--reg-check`, `--dec-check`,
`--full-check`, `--ref-check` (только чтение). Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий."""
from __future__ import annotations

import json
import sys
from datetime import datetime

from models_v2.gl3v.common import reestr

from . import lad, spec as S


def own_rows() -> list:
    return [r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX + ".")]


def card_check() -> list:
    if not S.CARD.exists():
        return ["нет карточки"]
    cs = S.card_sha()[:16]
    return ["sha карточки в регистрации не совпадает с текущей (карточка правилась после регистрации)"] if any(f"карточка {cs}" not in r["note"] for r in own_rows()) else []


def reg_check() -> list:
    bad = [f"не зарегистрировано {S.rid(c, k)}" for c in S.CELLS for k in lad.ids_of(c) if not lad.registered(c, k)]
    for c in S.CELLS:
        if lad.dec_path(c).exists():
            regs = [r["time"] for r in own_rows() if r["id"].startswith(f"{S.PFX}.{c}.")]
            files = list(S.OUT.glob(f"{S.PFX}.{c}.[!B]*.parquet"))  # ряды ступеней; ряд базы «B» — пересчёт, не кандидат
            if regs and files and datetime.fromtimestamp(min(p.stat().st_mtime for p in files)).isoformat(timespec="seconds") < min(regs):
                bad.append(f"{c}: ряд записан раньше регистрации")
    n_ids = {r["id"] for r in own_rows()}
    if n_ids - {S.rid(c, k) for c in S.CELLS for k in lad.ids_of(c)}:
        bad.append("в реестре есть строки UPR9, которых нет в составе ступеней")
    return bad


def dec_check() -> list:
    bad = []
    for c in S.CELLS:
        p = lad.dec_path(c)
        if not p.exists():
            bad.append(f"нет решения {c}")
            continue
        d = json.loads(p.read_text())
        for dim in S.DIMS[c]:
            seq = [s for s in d["steps"] if s.get("dim") == dim]
            bad += [f"{c}: после непринятой {s['id']} посчитана {seq[i + 1]['id']} (нарушено «до первого не прошедшего»)" for i, s in enumerate(seq[:-1]) if not s["verdict"]["accepted"]]
        if d["base_id"] != S.BASE_ID[c]:
            bad.append(f"{c}: основа решения {d['base_id']} ≠ {S.BASE_ID[c]}")
    return bad


def full_check() -> list:
    bad = []
    for c in S.CELLS:
        if not lad.dec_path(c).exists():
            continue
        d = json.loads(lad.dec_path(c).read_text())
        if d.get("full") and not d["winner"]:
            bad.append(f"{c}: full посчитан без принятой ступени")
        if d["winner"] and "full" not in d:
            bad.append(f"{c}: у принятой {d['winner']} нет full")
    return bad


def ref_check() -> list:
    if not lad.ref_path().exists():
        return ["нет справочной строки XG22"]
    regs = [r["id"] for r in own_rows() if r["id"].startswith(f"{S.PFX}.XG22.")]
    return [f"справочный ряд XG22 зарегистрирован как кандидат UPR9: {regs}"] if regs else []


CHECKS = {"--card-check": (card_check, "карточка раньше регистрации: ok"), "--reg-check": (reg_check, "зарегистрировано до счёта: ok"), "--dec-check": (dec_check, f"решений {len(S.CELLS)} из {len(S.CELLS)}: ok"),
          "--full-check": (full_check, "full только у принятых: ok"), "--ref-check": (ref_check, "справочная строка записана, не кандидат: ok")}


def main(argv: list) -> int:
    if len(argv) >= 1 and argv[0] in CHECKS:
        fn, ok = CHECKS[argv[0]]
        bad = fn()
        print("\n".join(bad) if bad else ok)
        return 1 if bad else 0
    if argv == ["--ref"]:
        d = lad.ref_rows()
        print(d["id"], "справочно:", d["verdict"])
        return 0
    if len(argv) == 2 and argv[0] in ("--register", "--dev", "--full") and argv[1] in S.CELLS:
        cell = argv[1]
        if argv[0] == "--register":
            print("\n".join(lad.register_cell(cell)))
        elif argv[0] == "--dev":
            d = lad.run_cell(cell)
            print(cell, "победитель:", d["winner"], [(s["id"], s["verdict"]["accepted"]) for s in d["steps"]])
        else:
            d = lad.full_cell(cell)
            print(cell, "full:", d.get("full") and {k: d["full"][k] for k in ("m17_cand", "m17_ref", "loss_pct")})
        return 0
    print("использование: --register|--dev|--full CELL | --ref | --card-check | --reg-check | --dec-check | --full-check | --ref-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
