"""S-AC (Ж-271 п. 5; `S_AC_SPEC.md` разд. 7), лист AC-FREEZE: ключ `S.AC.FREEZE` — заморозка кода, сидов и критериев ДО проверочного набора.
Статус: DEVELOPMENT. Замыкание `ac_syn` — `modules()`: свежий процесс импортирует `models_v2.s18.ac_syn`, берутся файлы `models_v2/**.py` из `sys.modules` (без `__init__.py` и инструментов `ac_freeze`, `ac_syn_chk`); список печатается.
Ключ: git-коммит ветки счёта `harj-x1`, sha256 каждого модуля и двух файлов спецификации, сиды, пороги, R, θ*, ḡ_full, ḡ_A, θ_T^or (копии из `S.AC.OR`, `S.AC.TUNE`).
«Чистое дерево» — для каждого модуля и файла спецификации `git hash-object <файл>` == `git rev-parse harj-x1:<файл>` (diff текущей ветки не используется: коммиты счёта делает дирижёр в `harj-x1`).
Отказ записи (до первой записи): входы AC-OR/AC-TUNE не в порядке, `S.AC.FREEZE` уже есть, формат CHECKPOINT, хоть один файл не в `harj-x1` или отличается.
Запуск: `python3 -W ignore -m models_v2.s18.ac_freeze --write | --check` (`--check` только читает)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path(os.environ.get("AC_CKPT") or ROOT / "docs/otchety/harj_x1/CHECKPOINT.json")
BRANCH, KEY = "harj-x1", "S.AC.FREEZE"
SPECS = ("docs/otchety/harj_struct/S_AC_SPEC.md", "docs/otchety/harj_struct/S_AC_SPEC_ADD.md")
TOOLS = {"__init__.py", "ac_freeze.py", "ac_syn_chk.py"}
LIST_MODS = "import json, sys\nimport models_v2.s18.ac_syn\nprint(json.dumps([getattr(m, '__file__', None) or '' for m in list(sys.modules.values())]))\n"


def modules() -> list:
    """Замыкание импорта `ac_syn` по `sys.modules` чистого процесса: пути внутри репозитория, отсортировано."""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", LIST_MODS], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    base = str(ROOT / "models_v2") + os.sep
    return sorted({str(Path(p).resolve().relative_to(ROOT)) for p in json.loads(out) if p.startswith(base) and p.endswith(".py") and Path(p).name not in TOOLS})


def sha_of(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def sha_now(fr: dict) -> dict:
    """Текущие sha256 файлов, перечисленных во FREEZE (модули и спецификации); нет файла — None."""
    rels = list((fr.get("modules") or {})) + list((fr.get("specs") or {}))
    return {r: (sha_of(r) if (ROOT / r).exists() else None) for r in rels}


def _git(*a: str) -> str:
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def commit() -> str:
    return _git("rev-parse", BRANCH)


def dirty(rels: list) -> list:
    """Файлы, которых нет в `harj-x1` или у которых blob ≠ рабочему файлу (`git hash-object` против `git rev-parse harj-x1:<файл>`)."""
    return [r for r in rels if not _git("rev-parse", "%s:%s" % (BRANCH, r)) or _git("hash-object", r) != _git("rev-parse", "%s:%s" % (BRANCH, r))]


def copies(cp: dict) -> dict:
    """Поля FREEZE, копируемые из `S.AC.OR`, `S.AC.TUNE` и констант `ac_syn`."""
    from models_v2.s18 import ac_syn as S
    o, gd = cp[S.OR_KEY], S.gd_of(cp)
    sc = ("mem", "int", "rob")
    return dict(R=cp[S.TUNE_KEY]["R"], seeds=dict(tune=list(S.AC.SEEDS["tune"]), valid=list(S.SEED)), thresholds=dict(share_min=S.SHARE_MIN, null_min_pct=S.NULL_MIN, z=1.645, hi_lt=0.0),
                theta_star={s: list(o["scen"][s]["theta"]) for s in sc} | {"weak": list(o["weak"]["theta"])}, theta_or={s: list(o["theta_or"][s]) for s in sc} | {"weak": list(o["weak"]["theta_or"])},
                g_full={s: gd[(s, "B")] for s in sc + ("weak",)}, g_A={s: gd[(s, "A")] for s in sc + ("weak",)})


def key_of(cp: dict, mods: list, com: str, at: str) -> dict:
    return dict(commit=com, branch=BRANCH, modules={r: sha_of(r) for r in mods}, specs={r: sha_of(r) for r in SPECS}, **copies(cp), written_at=at)


def problems(fr: dict, cp: dict, closure: list | None = None) -> list:
    """sha модулей и спецификаций, замыкание и копии входов против FREEZE (до и после расчёта AC-SYN, AC-M10). Пусто — заморозка цела."""
    bad = ["%s: sha ≠ FREEZE или файла нет" % r for r, h in sha_now(fr).items() if h != {**fr["modules"], **fr["specs"]}[r]]
    if sorted(fr["modules"]) != (modules() if closure is None else closure):
        bad.append("замыкание импорта ac_syn ≠ списку модулей FREEZE")
    cur = copies(cp)
    return bad + ["FREEZE.%s ≠ S.AC.OR / S.AC.TUNE / константам ac_syn" % k for k, v in cur.items() if fr.get(k) != v]


def write() -> dict:
    from models_v2.s18 import ac_syn as S
    from models_v2.s18 import r_reg as RR
    raw = CKPT.read_text(encoding="utf-8")
    cp = json.loads(raw)
    bad = [] if RR._dump(cp) == raw else ["CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys"]
    bad += (["S.AC.FREEZE уже записан"] if KEY in cp else []) + S.pre_in((cp.get(S.TUNE_KEY) or {}).get("R"), cp)
    mods = modules()
    print("замыкание ac_syn (%d модулей):\n  %s" % (len(mods), "\n  ".join(mods)))
    bad += ["не в %s или отличается: %s" % (BRANCH, dirty(mods + list(SPECS)))] if dirty(mods + list(SPECS)) else []
    if bad:
        raise SystemExit("AC-FREEZE отказ (ничего не записано): %s" % bad)
    cp[KEY] = key_of(cp, mods, commit(), RR.now_text())
    tmp = CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(CKPT)
    return cp[KEY]


def check() -> list:
    """F.G1, только чтение: ключ, sha, замыкание, копии, чистота относительно `harj-x1`; мутанты AC-M10 (sha модуля, лишний/потерянный модуль) пойманы."""
    cp = json.loads(CKPT.read_text(encoding="utf-8"))
    fr = cp.get(KEY)
    if not fr:
        return ["нет ключа S.AC.FREEZE"]
    clo, files = modules(), list(fr["modules"]) + list(SPECS)
    bad = problems(fr, cp, clo) + (["не в %s или отличается: %s" % (BRANCH, dirty(files))] if dirty(files) else [])
    if subprocess.run(["git", "merge-base", "--is-ancestor", fr["commit"], BRANCH], cwd=ROOT).returncode != 0:
        bad.append("коммит FREEZE не предок %s" % BRANCH)
    rel = sorted(fr["modules"])[0]
    for name, mut in (("sha модуля", {**fr, "modules": {**fr["modules"], rel: "0" * 64}}), ("sha спецификации", {**fr, "specs": {**fr["specs"], SPECS[0]: "0" * 64}}),
                      ("потерян модуль", {**fr, "modules": {k: v for k, v in fr["modules"].items() if k != rel}}), ("θ* подменена", {**fr, "theta_star": {**fr["theta_star"], "mem": [0.0] * 6}})):
        if not problems(mut, cp, clo):
            bad.append("мутант AC-M10 «%s» не пойман" % name)
    print("FREEZE: коммит %s, модулей %d, R = %s" % (fr["commit"][:10], len(fr["modules"]), fr["R"]))
    return bad


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        print("S.AC.FREEZE:", write())
        return 0
    if a == ["--check"]:
        h = hashlib.sha256(CKPT.read_bytes()).hexdigest()
        bad = check()
        bad += [] if hashlib.sha256(CKPT.read_bytes()).hexdigest() == h else ["CHECKPOINT.json изменился при проверке"]
        print("\n".join("ОШИБКА: " + b for b in bad) + ("\n" if bad else "") + "--check: " + ("ok" if not bad else "FAIL"))
        return 1 if bad else 0
    print("usage: python3 -W ignore -m models_v2.s18.ac_freeze --write | --check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
