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
    top = {}
    if WAVE[0] != "W1":      # (W3: main + abl) допустимый манифест по W2_STAT_PLAN разд. 2: main + abl (+ клетки у G/I, ablx у G, refit у J)
        ex = [dict(role="main"), dict(role="abl", kind="retrain")]
        if team in "GI":
            top = dict(factors=["фактор 1", "фактор 2"])
            ex = [dict(role="main", cell="11", c00="S-RCK"), dict(role="abl", cell="add", kind="retrain"), dict(role="fac", cell="10"), dict(role="fac", cell="01")]      # I: 00 — c00
            if team == "G":      # G: все четыре клетки строками (без c00), ablx обязательна
                ex = [dict(role="main", cell="11"), dict(role="abl", cell="00", kind="retrain"), dict(role="fac", cell="10"), dict(role="fac", cell="01"), dict(role="ablx", kind="off")]
        if team == "M":      # W3, M: main с архивными амплитудами 0 и 1 и амплитудой a (план W3 разд. 2)
            ex = [dict(role="main", abl="S-RCK", abl1="W1-A", amp=0.5, amp_form="geo"), dict(role="var")]
        if team == "O":      # W4, O: main, var с base-списком, abl с vs-списком (план W4 разд. 2)
            ex = [dict(role="main"), dict(role="var", base=["W1-A", "W3-K1"]), dict(role="abl", kind="retrain", vs=["DEMO-O2"])]
        if team == "J":
            ex = [dict(role="main", refit="S-RCK"), dict(role="abl", kind="off")]
        rows = [dict(zip(RG.FIELDS, ("DEMO-%s%d" % (team, i), "демо", "формула", "параметры", "зарегистрирована")), **e) for i, e in enumerate(ex, 1)]
    (docs / "REG.json").write_text(json.dumps(dict(team=team, card_sha256=RG._sha(docs / "CARD.md"), rows=rows, **top), ensure_ascii=False, indent=1), encoding="utf-8")


WAVE = RG.WAVE     # волна текущего прогона: RG.use_wave(...) вызывает main регистратора до сухого прогона


def _fresh(td: Path, name: str, team: str, src: Path) -> dict:
    d = td / name
    (d / "out").mkdir(parents=True)
    shutil.copytree(src, d / "docs")
    shutil.copy(RG.TRIALS, d / "ALL_TRIALS.csv")
    shutil.copy(RG.CKPT, d / "CHECKPOINT.json")
    cp0 = json.loads((d / "CHECKPOINT.json").read_text(encoding="utf-8"))
    if WAVE[0] != "W1":      # ключи более поздних волн на копии убираем: сухой прогон воспроизводит состояние на момент регистрации (иначе база «чужой ключ выше базы»)
        cp0 = {k: v for k, v in cp0.items() if not any(k.startswith("S.%s." % w) for w in RG.W2.WAVE_TEAMS if int(w[1:]) > int(WAVE[0][1:]))}
        (d / "CHECKPOINT.json").write_text(RG._dump(cp0), encoding="utf-8")
    own = [k for k in (RG.key_of(team), RG.key_of(team).replace(".registered", ".eval")) if k in cp0]
    if own:      # команда уже зарегистрирована / оценена в боевом CHECKPOINT: на копии свои ключи (registered, eval) снимаем — регистрацию демонстрируем заново; боевой файл не трогаем
        for k in own:
            del cp0[k]
        (d / "CHECKPOINT.json").write_text(RG._dump(cp0), encoding="utf-8")
    if WAVE[0] in ("W3", "W4"):      # база Wk — ключи S.W(k-1).* (в боевом CHECKPOINT их может ещё не быть): на копии добавляем синтетический ключ с N = base
        pv = RG.W2.PREV[WAVE[0]]
        cp = json.loads((d / "CHECKPOINT.json").read_text(encoding="utf-8"))
        if not any(k.startswith(pv) and k.endswith(".registered") for k in cp):
            cp[pv + "Z.registered"] = {"rows": 0, "n": RG.W1_BASE_N, "n_wide": RG.W1_BASE_NW}
            (d / "CHECKPOINT.json").write_text(RG._dump(cp), encoding="utf-8")
    return dict(team=team, trials=d / "ALL_TRIALS.csv", ckpt=d / "CHECKPOINT.json", docs=d / "docs", out=d / "out")


def _snap(kw: dict) -> dict:
    return {k: RG._sha(kw[k]) for k in ("trials", "ckpt")} | {"out": RG._outs(kw["out"]), "docs": {str(p.relative_to(kw["docs"])): RG._sha(p) for p in sorted(kw["docs"].rglob("*")) if p.is_file()}}      # № 203: подкаталоги документов (FIX/, ADMIT_RO_…) — файлы по относительному пути, не каталоги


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
    w2 = WAVE[0] != "W1"
    res, rmax = RG.W1_RES, RG.W1_RMAX

    def reserve(kw):     # другие команды заняли res - k + 1 рядов, где k — число строк манифеста: used + k = res + 1 > res при любом k
        k = len(json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))["rows"])
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        cp["S.%s.Z.registered" % WAVE[0] if w2 else "S.W1.F.registered"] = {"rows": res - k + 1, "n": RG.W1_BASE_N + res, "n_wide": RG.W1_BASE_NW + RG.W1_RES_W} if w2 else {"rows": res - k + 1, "n": 933, "n_wide": 3571}
        kw["ckpt"].write_text(RG._dump(cp), encoding="utf-8")

    def base(kw):
        cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        cp["S.RR.registered"]["n"] = 886
        kw["ckpt"].write_text(RG._dump(cp), encoding="utf-8")

    def many(kw):        # rmax + 1 рядов
        m = json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))
        m["rows"] = [dict(m["rows"][0], id="DEMO-X%d" % i) for i in range(rmax + 1)]
        (kw["docs"] / "REG.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")

    def role(kw):
        m = json.loads((kw["docs"] / "REG.json").read_text(encoding="utf-8"))
        m["rows"][0]["role"] = "winner"
        (kw["docs"] / "REG.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    muts = (("reserve", reserve), *(() if w2 else (("base", base),)), ("many", many), ("role", role), ("outs",lambda kw: (kw["out"] / "x.parquet").write_bytes(b"x")), ("id", ident), ("key", key), ("fmt", fmt), ("card", card), ("dup", dup))
    bad = [b for n, m in muts for b in _refuses(td, n, team, src, m)]
    if w2:               # нет плана W2 (PLAN подменён на несуществующий) -> отказ до записи
        old, RG.PLAN = RG.PLAN, td / "net_plana.md"
        try:
            bad += _refuses(td, "noplan", team, src, lambda kw: None)
        finally:
            RG.PLAN = old
    return bad


def _old_output(p: Path) -> None:     # выход, созданный раньше реестра (mtime = 1970)
    (p / "early.parquet").write_bytes(b"x")
    os.utime(p / "early.parquet", (0, 0))


def _swap_status(p: Path) -> None:
    raw, df = p.read_text(encoding="utf-8"), RG._read(p)       # статус — четвёртая колонка (может содержать запятые в кавычках)
    last = df.iloc[[-1]].copy()
    last[RG.COLS[4]] = "ЗАМЕНА"
    i = raw.rfind("\n" + last.iloc[0][RG.COLS[0]] + ",") + 1
    p.write_text(raw[:i] + last[list(RG.COLS)].to_csv(index=False, header=False, lineterminator="\n"), encoding="utf-8")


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
    exp = (RG.W1_BASE_N + RG.W1_RES, RG.W1_BASE_N, RG.W1_BASE_NW + RG.W1_RES_W, RG.W1_BASE_NW)     # W1: 933 / 885 / 3571 / 3475; W2: по плану
    bad += [] if (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"]) == exp and k["plan_sha256"] == RG._sha(RG.PLAN) else ["N ключа ≠ %s или нет sha плана" % (exp,)]
    print("сухой прогон %s: строк %d; n_base %d, n_wide_base %d -> N %d, N_wide %d; registered_at %s" % (team, n, k["n_base"], k["n_wide_base"], k["n"], k["n_wide"], k["registered_at"]))
    return bad


def main(team: str, demo: bool) -> int:
    h0, docs = RG.hashes(team), RG._paths(team, None, None)[0]
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        src = td / "src"
        if demo:
            _demo(src, team)
        elif all((docs / n).exists() for n in ("REG.json", "CARD.md")):
            shutil.copytree(docs, src)
        else:
            print("нет REG.json или CARD.md в %s — сухой прогон без --demo невозможен" % docs)
            return 1
        try:
            bad = refusals(td, team, src) + success(td, team, src)
        except SystemExit as e:     # W2 без плана/строки W2-N: сухой прогон невозможен
            print("сухой прогон %s %s: FAIL %s" % (WAVE[0], team, e))
            return 1
    bad += ["боевые файлы изменены"] * (RG.hashes(team) != h0)
    print("сухой прогон %s: 10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: %s -> %s" % (team, RG.hashes(team) == h0, "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
