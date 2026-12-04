"""HARJ-POD: командная строка. `python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug N --all` — весь порядок круга (карточка → регистрация → контроль → dev → full → тест 2019 → выходы), шаги по отдельности:
`--register --control --dev --full --test --out`; `--check` — пересборка и сверка без записи. Выполненные шаги в `--all` пропускаются. Неизвестный флаг — отказ без записи. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import json
import sys

import pandas as pd

from . import pd_reg as R, pd_shagi as SH, pd_spec as S, pd_vyhody as V

STEPS = ("--register", "--control", "--dev", "--full", "--test", "--out")


def cmd_control(n: int, cells) -> list:
    R.need_registered(n, cells)
    if (S.docs(n) / SH.KONTROL).exists():
        S.die("контроль уже записан (KONTROL.json есть)")
    res = SH.control(n, cells)
    (S.docs(n) / SH.KONTROL).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    if not SH.control_ok(res):
        S.die("контроль воспроизведения не прошёл: счёт остановлен")
    return [f"контроль {k}: ok, max_rel_f {v.get('max_rel_f', 0.0):.2e}" for k, v in res.items()]


def done(n: int, step: str) -> bool:
    d = S.docs(n)
    f = {"--control": SH.KONTROL, "--dev": SH.DEV_CSV, "--full": SH.FULL_CSV, "--test": SH.TEST_CSV, "--out": "REZULTAT.md"}.get(step)
    return bool(f) and (d / f).exists()


def run_step(n: int, step: str, cells) -> list:
    if step == "--register":
        return R.register_all(n, cells) if R.to_register(cells) else ["регистрация уже выполнена"]
    fn = {"--control": cmd_control, "--dev": SH.cmd_dev, "--full": SH.cmd_full, "--test": SH.cmd_test, "--out": V.cmd_out}[step]
    return fn(n, cells)


def check(n: int) -> list:
    """Только чтение: карточка, реестр, sha DEV, воспроизведение контроля, пересчёт чисел и рядов, тексты круга и счётчики. Ничего не пишет."""
    bad = []
    cells = SH.karta(n, write=False)
    bad += R.check(n, cells)
    try:
        R.need_registered(n, cells)
        SH.dev_gate(n)
    except SystemExit as e:
        return bad + [str(e)]
    ctl = SH.control(n, cells)
    bad += [f"контроль {k}: расхождение" for k, v in ctl.items() if not v["ok"]]
    if json.loads((S.docs(n) / SH.KONTROL).read_text(encoding="utf-8")).keys() != ctl.keys():
        bad.append("KONTROL.json: набор контролей не совпал с пересчётом")
    bad += numbers_check(n, cells) + texts_check(n, cells)
    return bad


def numbers_check(n: int, cells) -> list:
    bad = []
    _, dev_rows = SH.dev_rows(n, cells)
    for name, rows, col in ((SH.DEV_CSV, dev_rows, "m17_dev"),):
        t = pd.read_csv(S.docs(n) / name, comment="#")
        for r in rows:
            if abs(float(t[(t["id"] == r["id"]) & (t["h"] == r["h"])][col].iloc[0]) - r[col]) > 1e-12:
                bad.append(f"{name} {r['id']} h{r['h']}: {col} не воспроизводится")
    full = pd.read_csv(S.docs(n) / SH.FULL_CSV, comment="#")
    _, frows = SH.full_rows(n, cells, pd.read_csv(S.docs(n) / SH.DEV_CSV, comment="#"))
    bad += [f"FULL.csv {r['id']} h{r['h']}: m17_full не воспроизводится" for r in frows if r["adm"] and abs(float(full[(full["id"] == r["id"]) & (full["h"] == r["h"])]["m17_full"].iloc[0]) - r["m17_full"]) > 1e-12]
    test = pd.read_csv(S.docs(n) / SH.TEST_CSV, comment="#")
    _, trows = SH.test_rows(n, cells, None)
    bad += [f"T2019.csv {r['id']} h{r['h']}: тест 2019 не воспроизводится" for r in trows if r["adm"] and abs(float(test[(test["id"] == r["id"]) & (test["h"] == r["h"])]["m17_test2019"].iloc[0]) - r["m17_test2019"]) > 1e-12]
    for c in (c for c in cells if not c.istochnik):  # ряды новых клеток равны пересчёту
        for h in S.HORIZONS:
            for scope in ("dev", "full"):
                r = SH.engine(c, h, scope)
                if "fr" in r and abs(pd.read_parquet(S.series_path(c, h, scope, n))["f"].to_numpy() / r["fr"]["f"].to_numpy() - 1).max() > 1e-9:
                    bad.append(f"{c.id} h{h} {scope}: ряд на диске ≠ пересчёту")
    return bad


def texts_check(n: int, cells) -> list:
    d = S.docs(n)
    if not (d / "REZULTAT.md").exists():
        return ["REZULTAT.md нет"]
    b = V.build(n, cells)
    bad = [f"{name}: текст не равен пересборке" for name in V.TEXTS if (d / name).read_text(encoding="utf-8") != b[name]]
    sch = json.loads(V.SCHET().read_text(encoding="utf-8")).get("krugi", {}).get(str(n))
    if sch != {k: v for k, v in b["_cnt"].items() if k != "novye_pary_t2019"}:
        bad.append("SCHET.json: счётчики круга не равны SCHET_KRUGA.json")
    if not (d / "GATES.md").exists():
        bad.append("GATES.md нет")
    return bad


def main(argv: list) -> int:
    ok = len(argv) == 3 and argv[0] == "--krug" and argv[1].isdigit() and (argv[2] in STEPS + ("--all", "--check"))
    if not ok:
        print("использование: python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug N (--all | --check | " + " | ".join(STEPS) + ")", file=sys.stderr)
        return 2
    n, cmd = int(argv[1]), argv[2]
    if cmd == "--check":
        bad = check(n)
        print("\n".join(bad) if bad else f"HARJ POD K{n}: карточка, регистрация, контроль, числа, ряды, выбор и тексты совпадают с пересборкой: ok")
        return 1 if bad else 0
    cells = SH.karta(n)
    for step in (STEPS if cmd == "--all" else (cmd,)):
        if cmd == "--all" and done(n, step):
            continue
        print(f"== {step}\n" + "\n".join(run_step(n, step, cells)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
