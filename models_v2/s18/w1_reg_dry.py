"""W1-REG сухой прогон (`w1_reg --dry-run X [--demo]`): регистратор на КОПИЯХ CHECKPOINT, ALL_TRIALS, REG.json, CARD.md во временном каталоге. Боевые файлы не меняются (sha256 до и после).
Отказы до первой записи (на копии файлы не изменились): есть выходы; id уже есть; ключ уже есть; формат CHECKPOINT; sha карточки; дубль id в REG.json; team ∉ A…F.
Успех: строки одной меткой, ключ (n = n_base + rows, n_wide = n_wide_base + 2·rows), `check` пуст; повтор отказан; подмены (реестр, статус, карточка, REG.json) `check` ловит.
`--demo`: синтетический REG.json из двух строк (пока команда его не передала). Без `--demo` и без REG.json — FAIL."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from models_v2.s18 import w1_reg as RG


def _demo(docs: Path, team: str) -> None:
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "CARD.md").write_text("демо-карточка\n", encoding="utf-8")
    rows = [dict(zip(RG.FIELDS, ("DEMO-%s%d" % (team, i), "демо", "формула", "параметры", "зарегистрирована"))) for i in (1, 2)]
    (docs / "REG.json").write_text(json.dumps(dict(team=team, card_sha256=RG._sha(docs / "CARD.md"), rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


def _fresh(td: Path, name: str, team: str, src: Path) -> dict:
    d = td / name
    (d / "out").mkdir(parents=True)
    shutil.copytree(src, d / "docs")
    shutil.copy(RG.TRIALS, d / "ALL_TRIALS.csv")
    shutil.copy(RG.CKPT, d / "CHECKPOINT.json")
    return dict(team=team, trials=d / "ALL_TRIALS.csv", ckpt=d / "CHECKPOINT.json", docs=d / "docs", out=d / "out")


def _snap(kw: dict) -> dict:
    return {k: RG._sha(kw[k]) for k in ("trials", "ckpt")} | {"out": RG._outs(kw["out"]), "docs": {p.name: RG._sha(p) for p in sorted(kw["docs"].iterdir())}}


def _refuses(td: Path, name: str, team: str, src: Path, mutate) -> list:
    kw = _fresh(td, name, team, src)
    mutate(kw)
    before = _snap(kw)
    try:
        RG.register(**kw)
    except SystemExit:
        return [] if _snap(kw) == before else ["%s: отказ после записи (№ 174)" % name]
    return ["%s: регистрация не отказала" % name]


def refusals(td: Path, team: str, src: Path) -> list:
    def key(kw):
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        cp[RG.key_of(team)] = {"n": 1}
        kw["ckpt"].write_text(RG._dump(cp), encoding="utf-8")

    def ident(kw):
        i = json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))["rows"][0]["id"]
        with kw["trials"].open("a", encoding="utf-8", newline="") as f:
            f.write("%s,x,x,x,x,01.01.2026 00:00:00\n" % i)

    def dup(kw):
        m = json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))
        m["rows"].append(dict(m["rows"][0]))
        (kw["docs"] / "REG.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    fmt = lambda kw: kw["ckpt"].write_text(json.dumps(json.loads(kw["ckpt"].read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    card = lambda kw: (kw["docs"] / "CARD.md").write_text("изменена\n", encoding="utf-8")
    def reserve(kw):     # другие команды уже заняли 47 из 48 рядов резерва
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        cp["S.W1.F.registered"] = {"rows": 47, "n": 933, "n_wide": 3571}
        kw["ckpt"].write_text(RG._dump(cp), encoding="utf-8")

    def base(kw):
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        cp["S.RR.registered"]["n"] = 886
        kw["ckpt"].write_text(RG._dump(cp), encoding="utf-8")

    def many(kw):        # 9 рядов > 8
        m = json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))
        m["rows"] = [dict(m["rows"][0], id="DEMO-X%d" % i) for i in range(9)]
        (kw["docs"] / "REG.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")

    def role(kw):
        m = json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))
        m["rows"][0]["role"] = "winner"
        (kw["docs"] / "REG.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    muts = (("reserve", reserve), ("base", base), ("many", many), ("role", role), ("outs",lambda kw: (kw["out"] / "x.parquet").write_bytes(b"x")), ("id", ident), ("key", key), ("fmt", fmt), ("card", card), ("dup", dup))
    return [b for n, m in muts for b in _refuses(td, n, team, src, m)]


def _old_output(p: Path) -> None:     # выход, созданный раньше реестра (mtime = 1970)
    (p / "early.parquet").write_bytes(b"x")
    os.utime(p / "early.parquet", (0, 0))


def _swap_status(p: Path) -> None:
    lines = p.read_text(encoding="utf-8").rstrip("\n").split("\n")
    a = lines[-1].rsplit(",", 2)
    lines[-1] = "%s,ЗАМЕНА,%s" % (a[0], a[2])
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def success(td: Path, team: str, src: Path) -> list:
    kw = _fresh(td, "ok", team, src)
    n = RG.register(**kw)
    bad = [] if RG.check(**kw) == [] else ["успешная регистрация: check %s" % RG.check(**kw)]
    try:
        RG.register(**kw)
        bad.append("повторная регистрация не отказала")
    except SystemExit:
        pass
    subs = (("прежняя часть реестра", "trials", lambda p: p.write_text(p.read_text(encoding="utf-8").replace("Y1,", "Y1 ,", 1), encoding="utf-8")),
            ("статус строки", "trials", _swap_status),
            ("карточка", "card", lambda p: p.write_text("подмена\n", encoding="utf-8")),
            ("выход раньше реестра", "out", _old_output))
    for nm, what, mut in subs:
        c = _fresh(td, "mut_" + nm[:4], team, src)
        RG.register(**c)
        mut({"trials": c["trials"], "card": c["docs"] / "CARD.md", "out": c["out"]}[what])
        bad += [] if RG.check(**c) else ["подмена «%s» не поймана check" % nm]
    k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))[RG.key_of(team)]
    bad += [] if (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"]) == (933, 885, 3571, 3475) and k["plan_sha256"] == RG._sha(RG.PLAN) else ["N ключа ≠ 933 / 885 / 3571 / 3475 или нет sha плана"]
    print("сухой прогон %s: строк %d; n_base %d, n_wide_base %d -> N %d, N_wide %d; registered_at %s" % (team, n, k["n_base"], k["n_wide_base"], k["n"], k["n_wide"], k["registered_at"]))
    return bad


def main(team: str, demo: bool) -> int:
    h0 = RG.hashes(team)
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        src = td / "src"
        if demo:
            _demo(src, team)
        elif all((RG.DOCS / team / n).exists() for n in ("REG.json", "CARD.md")):
            shutil.copytree(RG.DOCS / team, src)
        else:
            print("нет REG.json или CARD.md в %s — сухой прогон без --demo невозможен" % (RG.DOCS / team))
            return 1
        bad = refusals(td, team, src) + success(td, team, src)
    bad += ["боевые файлы изменены"] * (RG.hashes(team) != h0)
    print("сухой прогон %s: 10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: %s -> %s" % (team, RG.hashes(team) == h0, "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
