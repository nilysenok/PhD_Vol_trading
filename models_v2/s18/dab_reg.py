"""AB: регистрация координатором (Ж-308; `AB/CARD.md` разд. 5, 11; `AB/STAT_PLAN.md` разд. 4) — четыре строки AB-j, AB-a, AB-b, AB-c в ALL_TRIALS.csv и ключ `S.AB.registered` в CHECKPOINT.json.
Вход: `docs/otchety/harj_struct/DRE/AB/REG.json` (`"v": "dab-reg-1"`, team AB, card_sha256 = sha CARD.md, rows id / name / formula / params / status / role: AB-j main, AB-a, AB-b, AB-c ctrl).
`--dry-run` — печатает строки и ключ, ничего не пишет (без ADMIT.json тоже работает: печатает, что запись откажет). `--write` — все отказы ДО любой записи: нет `AB/ADMIT.json` с admitted = true (`"v": "dab-admit-1"`);
в `data/regen/harj_struct/DRE/AB/` уже есть файлы (реестр позже прогона); id уже в реестре; ключ уже есть; формат CHECKPOINT чужой (indent 1, sorted keys);
ключ `S.UE.registered` с n, n_wide ≠ 1101, 3959 или нет; иной ключ `*.registered` позже него по `registered_at` (N базы устарел); REG.json кривой.
Запись — дописывание ALL_TRIALS.csv и ключ в CHECKPOINT (остальные ключи побитно), оба файла tmp + replace.
N — константы плана (STAT_PLAN разд. 4: база 1101 + 4 ряда = 1105; N_wide 3959 + 2·4 = 3967), не число строк (№ 103), не максимум по ключам (№ 178), не n ключа RG и не n ключа DR.
Запуск: python3 -W ignore -m models_v2.s18.dab_reg --dry-run | --write (боевая запись — только координатор)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import dab_rule as R

N_BASE, NW_BASE, ROWS = 1101, 3959, 4
N, NW = N_BASE + ROWS, NW_BASE + 2 * ROWS
BASE_KEY, TFMT = "S.UE.registered", "%d.%m.%Y %H:%M:%S"
COLS = ("id", "name", "formula", "params", "status", "registered_at")
ROLES = {"AB-j": "main", "AB-a": "ctrl", "AB-b": "ctrl", "AB-c": "ctrl"}
NOTE = "Пилот Ж-308: разведочный, на изученной истории, гипотеза после результата UE (Ж-307), RG выбран после просмотра Ж-304; N = 1101 (после UE) + 4 (AB); N_wide = 3959 + 2·4."


def _dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def _t(s) -> dt.datetime | None:
    try:
        return dt.datetime.strptime(str(s), TFMT)
    except ValueError:
        return None


def load_reg(ps: R.Paths) -> tuple:
    """(rows, roles, reg_sha) или SystemExit: v, team, card_sha256, четыре строки с ролями и непустыми полями."""
    try:
        reg = json.loads(ps.reg.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit("нет или кривой %s (%s) — регистрация отказана" % (ps.reg.name, e))
    rows, bad = reg.get("rows") if isinstance(reg, dict) else None, []
    if not (isinstance(reg, dict) and reg.get("v") == "dab-reg-1" and reg.get("team") == "AB" and isinstance(rows, list)):
        raise SystemExit("REG.json: нужны v = dab-reg-1, team = AB, rows — регистрация отказана")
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
    base = cp.get(BASE_KEY)
    if not isinstance(base, dict):
        return out + ["нет ключа %s (база N)" % BASE_KEY]
    out += ["%s: n, n_wide = %s, %s ≠ %d, %d" % (BASE_KEY, base.get("n"), base.get("n_wide"), N_BASE, NW_BASE)] if (base.get("n"), base.get("n_wide")) != (N_BASE, NW_BASE) else []
    t0 = _t(base.get("registered_at"))
    later = sorted(k for k, v in cp.items() if k.endswith(".registered") and k != BASE_KEY and k != R.KEY and isinstance(v, dict) and t0 and (_t(v.get("registered_at")) or t0) > t0)
    return out + (["после %s зарегистрировано: %s — N базы устарел" % (BASE_KEY, later)] if later else [])


def admit_problem(ps: R.Paths) -> list:
    try:
        ad = json.loads(ps.admit.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["нет AB/ADMIT.json"]
    return [] if ad.get("v") == "dab-admit-1" and ad.get("admitted") is True else ["ADMIT.json: нужны v = dab-admit-1 и admitted = true"]


def prepare(ps: R.Paths, now: str) -> dict:
    """Всё до записи: строки, ключ, новые тексты файлов; отказы — SystemExit; `admit` — отдельный список (dry-run его не отказывает)."""
    rows, roles, reg_sha = load_reg(ps)
    raw, prior = ps.ckpt.read_text(encoding="utf-8"), ps.trials.read_bytes()
    cp = json.loads(raw)
    ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"])
    bad = problems(ps, raw, cp, ids)
    if bad:
        raise SystemExit("AB: " + "; ".join(bad) + " — регистрация отказана")
    key = dict(registered_at=now, n=N, n_base=N_BASE, n_wide=NW, n_wide_base=NW_BASE, rows=ROWS, ids=list(R.IDS), roles=roles, card_sha256=R.sha(ps.doc / "CARD.md"),
               plan_sha256=R.sha(ps.doc / "STAT_PLAN.md"), reg_sha256=reg_sha, admit_sha256=R.sha(ps.admit),
               code_sha256={f: R.sha(Path(R.__file__).with_name(f)) for f in ("dab_core.py", "dab_rule.py", "dab_reg.py")}, note=NOTE, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    txt = pd.DataFrame([dict(zip(COLS, (*(r[f] for f in COLS[:5]), now))) for r in rows])[list(COLS)].to_csv(index=False, header=False, lineterminator="\n")
    cp[R.KEY] = key
    return dict(rows=rows, key=key, trials=prior.decode("utf-8") + ("" if prior.endswith(b"\n") else "\n") + txt, ckpt=_dump(cp), admit=admit_problem(ps))


def register(root=None, now: str | None = None, write: bool = False) -> dict:
    ps = R.Paths(root)
    p = prepare(ps, now or dt.datetime.now().strftime(TFMT))
    if not write:
        return p
    if p["admit"]:
        raise SystemExit("AB: " + "; ".join(p["admit"]) + " — регистрация отказана до записи")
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
