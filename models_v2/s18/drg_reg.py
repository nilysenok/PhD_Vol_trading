"""RG: регистрация координатором (Ж-305; `RG/CARD.md` разд. 3, 8 п. 7; `RG/STAT_PLAN.md` разд. 4) — три строки RG-e, RG-r, RG-s в ALL_TRIALS.csv и ключ `S.RG.registered` в CHECKPOINT.json.
Вход: `docs/otchety/harj_struct/DRE/RG/REG.json` (`"v": "drg-reg-1"`, team RG, card_sha256 = sha CARD.md, rows id / name / formula / params / status / role: RG-e main, RG-r ctrl, RG-s ctrl).
`--dry-run` — печатает строки и ключ, ничего не пишет (без ADMIT.json тоже работает: печатает, что запись откажет). `--write` — все отказы ДО любой записи: нет `RG/ADMIT.json` с admitted = true (`"v": "drg-admit-1"`);
в `data/regen/harj_struct/DRE/RG/` уже есть файлы (реестр позже прогона); id уже в реестре; ключ уже есть; формат CHECKPOINT чужой (indent 1, sorted keys); ключи `S.W15.*.registered` с n ≠ 1091 / n_wide ≠ 3923;
нет четырёх строк DRE-FWD; REG.json кривой. Запись — дописывание ALL_TRIALS.csv и ключ в CHECKPOINT (остальные ключи побитно), оба файла tmp + replace.
N — константы плана (STAT_PLAN разд. 4: 1091 + 4 DRE-FWD + 3 ряда = 1098; N_wide 3923 + 4 + 6 + 20 = 3953), не число строк (№ 103), не максимум по ключам (№ 178), не n ключа DR.
Запуск: python3 -W ignore -m models_v2.s18.drg_reg --dry-run | --write (боевая запись — только координатор)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import drg_rule as R

N_W15, NW_W15, N_FWD, ROWS = 1091, 3923, 4, 3
N_BASE, NW_BASE = N_W15 + N_FWD, 3927
N, NW = N_BASE + ROWS, 3953
FWD = ("DRE-FWD-H1", "DRE-FWD-H2", "DRE-FWD-G+", "DRE-FWD-G-")
COLS = ("id", "name", "formula", "params", "status", "registered_at")
ROLES = {"RG-e": "main", "RG-r": "ctrl", "RG-s": "ctrl"}
NOTE = "Пилот Ж-305: разведочный, на изученной истории, правило выбрано после просмотра Ж-304; N = 1091 (W15) + 4 (DRE-FWD) + 3 (RG); N_wide = 3923 + 4 + 6 + 20 (разведка Ж-304)."


def _dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def load_reg(ps: R.Paths) -> tuple:
    """(rows, roles, reg_sha) или SystemExit: v, team, card_sha256, три строки с ролями и непустыми полями."""
    try:
        reg = json.loads(ps.reg.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit("нет или кривой %s (%s) — регистрация отказана" % (ps.reg.name, e))
    rows, bad = reg.get("rows") if isinstance(reg, dict) else None, []
    if not (isinstance(reg, dict) and reg.get("v") == "drg-reg-1" and reg.get("team") == "RG" and isinstance(rows, list)):
        raise SystemExit("REG.json: нужны v = drg-reg-1, team = RG, rows — регистрация отказана")
    if reg.get("card_sha256") != R.sha(ps.doc / "CARD.md"):
        bad.append("card_sha256 ≠ sha CARD.md")
    if sorted(str(r.get("id")) for r in rows) != sorted(R.IDS):
        bad.append("id %s ≠ %s" % ([r.get("id") for r in rows], list(R.IDS)))
    bad += ["роль %r у %s ≠ %s" % (r.get("role"), r.get("id"), ROLES[r["id"]]) for r in rows if r.get("id") in ROLES and r.get("role") != ROLES[r["id"]]]
    bad += ["пустое поле %s у %s" % (f, r.get("id")) for r in rows for f in COLS[:5] if not (isinstance(r.get(f), str) and r[f].strip())]
    if bad:
        raise SystemExit("REG.json: " + "; ".join(bad) + " — регистрация отказана")
    by = {r["id"]: r for r in rows}
    return [by[i] for i in R.IDS], dict(ROLES), R.sha(ps.reg)


def problems(ps: R.Paths, raw: str, cp: dict, ids: set) -> list:
    out = ["реестр позже прогона: в %s уже есть %s" % (ps.out, sorted(p.name for p in ps.out.rglob("*") if p.is_file())[:5])] if ps.out.exists() and any(p.is_file() for p in ps.out.rglob("*")) else []
    out += ["уже зарегистрированы: %s" % sorted(set(R.IDS) & ids)] if set(R.IDS) & ids else []
    out += ["CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys"] if _dump(cp) != raw else []
    out += ["ключ %s уже есть" % R.KEY] if R.KEY in cp else []
    w15 = {k: v for k, v in cp.items() if k.startswith("S.W15.") and k.endswith(".registered") and isinstance(v, dict)}
    out += ["нет ключей S.W15.*.registered"] if not w15 else []
    out += ["%s: n, n_wide = %s, %s ≠ %d, %d" % (k, v.get("n"), v.get("n_wide"), N_W15, NW_W15) for k, v in w15.items() if (v.get("n"), v.get("n_wide")) != (N_W15, NW_W15)]
    out += ["нет в реестре строк %s" % [i for i in FWD if i not in ids]] if not set(FWD) <= ids else []
    return out


def admit_problem(ps: R.Paths) -> list:
    try:
        ad = json.loads(ps.admit.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["нет RG/ADMIT.json"]
    return [] if ad.get("v") == "drg-admit-1" and ad.get("admitted") is True else ["ADMIT.json: нужны v = drg-admit-1 и admitted = true"]


def prepare(ps: R.Paths, now: str) -> dict:
    """Всё до записи: строки, ключ, новые тексты файлов; отказы — SystemExit; `admit` — отдельный список (dry-run его не отказывает)."""
    rows, roles, reg_sha = load_reg(ps)
    raw, prior = ps.ckpt.read_text(encoding="utf-8"), ps.trials.read_bytes()
    cp = json.loads(raw)
    ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"])
    bad = problems(ps, raw, cp, ids)
    if bad:
        raise SystemExit("RG: " + "; ".join(bad) + " — регистрация отказана")
    key = dict(registered_at=now, n=N, n_base=N_BASE, n_wide=NW, n_wide_base=NW_BASE, rows=ROWS, ids=list(R.IDS), roles=roles, card_sha256=R.sha(ps.doc / "CARD.md"),
               plan_sha256=R.sha(ps.doc / "STAT_PLAN.md"), reg_sha256=reg_sha, admit_sha256=R.sha(ps.admit),
               code_sha256={f: R.sha(Path(R.__file__).with_name(f)) for f in ("drg_rule.py", "drg_reg.py")}, note=NOTE, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    txt = pd.DataFrame([dict(zip(COLS, (*(r[f] for f in COLS[:5]), now))) for r in rows])[list(COLS)].to_csv(index=False, header=False, lineterminator="\n")
    cp[R.KEY] = key
    return dict(rows=rows, key=key, trials=prior.decode("utf-8") + ("" if prior.endswith(b"\n") else "\n") + txt, ckpt=_dump(cp), admit=admit_problem(ps))


def register(root=None, now: str | None = None, write: bool = False) -> dict:
    ps = R.Paths(root)
    p = prepare(ps, now or dt.datetime.now().strftime("%d.%m.%Y %H:%M:%S"))
    if not write:
        return p
    if p["admit"]:
        raise SystemExit("RG: " + "; ".join(p["admit"]) + " — регистрация отказана до записи")
    for path, text in ((ps.trials, p["trials"]), (ps.ckpt, p["ckpt"])):
        with path.with_name(path.name + ".tmp").open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    for path in (ps.trials, ps.ckpt):
        path.with_name(path.name + ".tmp").replace(path)
    return p


def main(a: list) -> int:
    if a not in (["--dry-run"], ["--write"]):
        print("использование: --dry-run | --write")
        return 2
    p = register(write=a == ["--write"])
    k = p["key"]
    if a == ["--dry-run"]:
        print("\n".join("%s · %s · %s" % (r["id"], r["role"], r["status"]) for r in p["rows"]))
        print(_dump({R.KEY: k}))
        print("ничего не записано" + ("; до допуска запись откажет: " + "; ".join(p["admit"]) if p["admit"] else ""))
        return 0
    print("зарегистрировано %d строк; N = %d, N_wide = %d; registered_at %s" % (ROWS, k["n"], k["n_wide"], k["registered_at"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
