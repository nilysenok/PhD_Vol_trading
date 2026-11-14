"""AC-SPEC (Ж-271): проверка согласованности `S_AC_SPEC.md`, `GATES_AC.md` до счёта. ТОЛЬКО ЧТЕНИЕ.
Ничего не обучает, синтетику не генерирует, реальную RV не читает; CHECKPOINT, реестр и `AC_DX.csv` — чтение.
Режимы: --sha (таблица входов), --pre (префикс AC свободен кроме листа AC-DX, база N), --rows (4 строки реестра, N, пороги, сиды, сценарии),
--mut (AC-M1…AC-M24 с гейтом из GATES_AC.md), --gates (у каждого гейта CHECK/EXPECT/EVIDENCE, счётчик), --cites (ссылки файл:строка),
--seeds (проверочный набор ≠ настроечному и сериям 268, 269, 270, IV, 9000 + r), --dx (числа разд. 2 = `AC_DX.csv`), --all (всё + sha256 каталогов до и после).
Запуск: `python3 -W ignore -m models_v2.s18.ac_spec_chk --all`."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HS = ROOT / "docs/otchety/harj_struct"
SPEC, GAC, DX = HS / "S_AC_SPEC.md", HS / "GATES_AC.md", HS / "AC_DX.csv"
TRIALS, CKPT = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
IDS = ("S-AC", "S-ACT", "S-ACP", "S-ACO")
OWN = {"docs/otchety/harj_struct/" + f for f in ("S_AC_SPEC.md", "GATES_AC.md", "GATES_AC_SPEC.md")} | {"models_v2/s18/ac_spec_chk.py"}
DX_OWN = re.compile(r"^(docs/otchety/harj_struct/(AC_DX[^/]*|GATES_AC_DX\.md)|models_v2/s18/ac_dx[^/]*\.py|tests/test_s18_ac_dx_[^/]*)$")
N_BASE, NW_BASE, ADD = 877, 3459, 4          # S.TA.registered = S.AL.registered (не запускалось) на 14.11.2026 16:20
SEED_TUNE, SEED_VALID, NREP = (20261114, 271, 1), (20261114, 271, 2), 96
NOTE = "предложено после результатов AL (Ж-270, AL-DEC-0д), Ж-271"


def txt(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def num(s: str) -> float:
    return float(s.replace("−", "-").replace(",", ".").replace(" ", ""))


# ---------- сиды ----------

def chk_seeds() -> list:
    from models_v2.s18 import iv_syn as IS
    z = lambda ent, kind="cal": IS.noise(np.random.default_rng(np.random.SeedSequence(list(ent))), 2198, kind)
    bad = []
    for kind in ("cal", "stress"):
        valid = [z([*SEED_VALID, r], kind) for r in range(NREP)]
        others = [z([*SEED_TUNE, r], kind) for r in range(NREP)] + [z([20261113, 268, r], kind) for r in range(NREP)] + [z([20261114, 269, r], kind) for r in range(NREP)]
        others += [z([20261114, 270, k, r], kind) for k in (1, 2) for r in range(NREP)] + [z([20261114, 269, 998], kind)] + [z([20261113, r], kind) for r in range(NREP)]
        others += [IS.noise(np.random.default_rng(9000 + r), 2198, kind) for r in range(NREP)]
        hit = sum(np.array_equal(v, o) for v in valid for o in others)
        first = {round(float(o[0]), 15) for o in others}
        hit0 = sum(round(float(v[0]), 15) in first for v in valid)
        print("сиды (%s): проверочных %d, прочих %d; совпадений Z %d, совпадений первого значения %d" % (kind, len(valid), len(others), hit, hit0))
        bad += [] if hit == 0 and hit0 == 0 else ["%s: проверочный Z совпал с другим набором: %d / %d" % (kind, hit, hit0)]
    return bad


# ---------- согласованность документов ----------

def chk_sha() -> list:
    bad, n = [], 0
    for f, h in re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{16}) \|$", txt(SPEC), re.M):
        n += 1
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        bad += [] if got == h else ["%s: %s ≠ %s" % (f, got, h)]
    print("sha входов: %d строк" % n)
    return bad + ([] if n >= 30 else ["таблица входов: %d < 30" % n])


def chk_pre() -> list:
    bad = []
    for pat in ("docs/otchety/harj_struct/S_AC_*", "docs/otchety/harj_struct/AC_*", "docs/otchety/harj_struct/GATES_AC*", "models_v2/s18/ac_*.py", "tests/test_s18_ac_*.py"):
        for p in ROOT.glob(pat):
            rel = str(p.relative_to(ROOT))
            bad += [] if rel in OWN or DX_OWN.match(rel) else ["занято: " + rel]
    bad += ["занято: data/regen/harj_struct/AC/"] if (ROOT / "data/regen/harj_struct/AC").exists() else []
    ck = json.loads(txt(CKPT))
    bad += ["ключ " + k for k in ck if k.startswith("S.AC")]
    bad += ["строка реестра " + ln[:20] for ln in txt(TRIALS).splitlines() if re.match(r"^S-AC[A-Z]*,", ln)]
    reg = {k: v for k, v in ck.items() if k.startswith("S.") and k.endswith(".registered")}
    top = max(reg, key=lambda k: (reg[k]["n"], reg[k]["n_wide"]))
    print("база N: %s n = %d, n_wide = %d" % (top, reg[top]["n"], reg[top]["n_wide"]))
    if (reg[top]["n"], reg[top]["n_wide"]) != (N_BASE, NW_BASE):
        bad.append("база N изменилась: %s %d / %d (спецификация %d / %d) — текущее + 4 / + 8" % (top, reg[top]["n"], reg[top]["n_wide"], N_BASE, NW_BASE))
    return bad


def chk_rows() -> list:
    t, bad = txt(SPEC), []
    for i in IDS:
        if not re.search(r"^\| %s \| S: [^|]+\| [^|]+\| 6; включение 630 \| [^|]*%s[^|]*\|$" % (re.escape(i), re.escape(NOTE)), t, re.M):
            bad.append("строка реестра %s не найдена или без пометки Ж-271" % i)
    must = ("N = %d + %d = **%d**" % (N_BASE, ADD, N_BASE + ADD), "N_wide = %d + 2·%d = **%d**" % (NW_BASE, ADD, NW_BASE + 2 * ADD), "**≥ 0,10**", "**≥ −0,15 %**",
            "1,645·ŝd/√R ≤ 0,075", "{16; 32; 64; 96}", "SeedSequence([20261114, 271, 1, r])", "SeedSequence([20261114, 271, 2, r])", "m = 11",
            "(0,9; 0,9; 0; 0; 0; 0)", "(0,5; 0,5; 0; 0; 1; 1)", "{0,25; 0,5; 0,75}", "{1,5; 2}", "AC-DEC-0п", "AC-DEC-0д", "admitted = (а) ∧ (а′) ∧ (в)")
    bad += ["нет «%s»" % s for s in must if s not in t]
    return bad


def _gates() -> dict:
    t = txt(GAC)
    return {"heads": re.findall(r"^## ([A-Z]\.G\d+) — ", t, re.M), "text": t}


def chk_mut() -> list:
    t, g, bad = txt(SPEC), set(_gates()["heads"]), []
    rows = dict(re.findall(r"^\| (AC-M\d+) \| [^|]+\| [^|]+\| ([^|]+) \|$", t, re.M))
    for k in ("AC-M%d" % i for i in range(1, 25)):
        if k not in rows:
            bad.append("нет мутации " + k)
            continue
        ids = re.findall(r"[A-Z]\.G\d+", rows[k])
        bad += ["%s: гейт %s не объявлен" % (k, x) for x in ids if x not in g]
        bad += [] if ids else ["%s: без гейта" % k]
    extra = sorted(set(rows) - {"AC-M%d" % i for i in range(1, 25)})
    bad += ["лишняя мутация %s" % k for k in extra]
    print("мутации: %d в таблице" % len(rows))
    return bad


def chk_gates() -> list:
    G, bad = _gates(), []
    for b in re.split(r"^## (?=[A-Z]\.G\d+ — )", G["text"], flags=re.M)[1:]:
        gid = b.split(" ", 1)[0]
        bad += ["%s: нет %s" % (gid, f) for f in ("CHECK:", "EXPECT:", "EVIDENCE:") if f not in b]
    m = re.search(r"закрыто \d+ из (\d+)", G["text"])
    if not m or int(m.group(1)) != len(G["heads"]):
        bad.append("счётчик реестра ≠ числу гейтов (%d)" % len(G["heads"]))
    used = set(re.findall(r"[A-Z]\.G\d+", txt(SPEC)))
    bad += ["гейт %s не упомянут в спецификации" % h for h in G["heads"] if h not in used]
    print("гейты листов: %d" % len(G["heads"]))
    return bad


def chk_cites() -> list:
    bad, n = [], 0
    for line in txt(SPEC).splitlines():
        for m in re.finditer(r"`((?:models_v2|docs|data|tests)/[^`:\s]+):(\d+)`((?:\s*[–,]\s*`:\d+`)*)", line):
            p = ROOT / m.group(1)
            for k in [m.group(2)] + re.findall(r"`:(\d+)`", m.group(3)):
                n += 1
                if not p.exists() or int(k) > len(p.read_text(errors="replace").splitlines()):
                    bad.append("%s:%s" % (m.group(1), k))
    print("ссылки файл:строка: %d" % n)
    return bad + ([] if n >= 20 else ["ссылок %d < 20" % n])


def chk_dx() -> list:
    sec = txt(SPEC).split("## 2. ", 1)[1].split("\n## 3. ", 1)[0]
    if not DX.exists():
        print("нет AC_DX.csv")
        return ["нет AC_DX.csv"] + ([] if "❓ ждёт AC-DX" in sec else ["раздел 2 без «❓ ждёт AC-DX»"])
    import pandas as pd
    v = pd.read_csv(DX, dtype=str).set_index("key")["value"]
    rows, bad = re.findall(r"^\| `(AC\.[^`]+)` \| ([−\-0-9,e+ ]+) \|", sec, re.M), []
    for k, s in rows:
        if k not in v.index:
            bad.append("нет ключа %s в AC_DX.csv" % k)
            continue
        want = float(v[k])
        if not math.isclose(num(s), want, rel_tol=5e-6, abs_tol=1e-12):
            bad.append("%s: %s ≠ %r" % (k, s, want))
    sha = hashlib.sha256(DX.read_bytes()).hexdigest()[:16]
    bad += [] if sha in sec else ["sha AC_DX.csv %s не указан в разделе 2" % sha]
    print("раздел 2: %d чисел сверено с AC_DX.csv (%s)" % (len(rows), sha))
    return bad + ([] if len(rows) >= 15 else ["чисел %d < 15" % len(rows)])


def _tree() -> str:
    h = hashlib.sha256()
    for d in (HS, ROOT / "models_v2/s18", ROOT / "docs/otchety/harj_x1", ROOT / "data/regen/harj_struct/R", ROOT / "data/regen/harj_struct/AM"):
        for p in sorted(d.glob("*")):
            if p.is_file() and p.suffix != ".pyc":
                h.update(p.name.encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def main(argv: list) -> int:
    fun = {"--sha": chk_sha, "--pre": chk_pre, "--rows": chk_rows, "--mut": chk_mut, "--gates": chk_gates, "--cites": chk_cites, "--seeds": chk_seeds, "--dx": chk_dx}
    keys = list(fun) if "--all" in argv else [a for a in argv if a in fun]
    if not keys:
        raise SystemExit("укажите режим: " + ", ".join(list(fun) + ["--all"]))
    t0, bad = _tree(), []
    for k in keys:
        b = fun[k]()
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
        bad += b
    if t0 != _tree():
        bad.append("проверка изменила файлы")
        print("проверка изменила файлы")
    if "--all" in argv:
        print("--all: %s" % ("ok" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
