"""HARJ-K4: командная строка в порядке карточки круга 3 (разд. 4.2), которую продолжает круг 4. `--register` (42 пары до счёта) → `--pary` (список пар пятискачковых ступеней) → `--scan` (скан дефектов, SKAN.csv)
→ `--dev` (dev 14 клеток, контроль воспроизведения K3.S3k и K3.S3k1 на dev, результаты в реестр, DEV.csv с sha256) → `--full` (только после DEV.csv; контроль на full; 14 × 3 просмотров) → `--out` (выбор, таблицы).
Только чтение: `--check`. Неизвестный флаг — отказ без записи. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime

import pandas as pd

from models_v2.gl3v.harj_h1 import metr
from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_komanda as C3

from . import k4_kontrol as KC, k4_pary as PA, k4_reg as reg, k4_spec as S

DEV_CSV, DEV_SHA, FULL_CSV, KONTROL, KONTROL_FULL = "DEV.csv", "DEV.sha256", "FULL.csv", "KONTROL.json", "KONTROL_FULL.json"
K3_CELLS = ("K3.S3k", "K3.S3k1")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def compute(st, h: int, scope: str, panel=None) -> dict:
    """Ряд клетки и допуск (в памяти, без записи): n ≥ 250 у каждой бумаги на каждом якоре, ранг, закрытость обучения, прогнозы конечны и > 0. Требует регистрации (карточка круга 3, 4.2 п. 2)."""
    reg.need_registered()
    p = D.load_panel(scope) if panel is None else panel
    try:
        fr, info = D.forecast(p, st, h, scope)
    except (D.Inadmissible, D.PitError) as e:
        return {"adm": False, "error": str(e)}
    ok = bool(pd.Series(fr["f"].to_numpy()).map(lambda v: 0 < v < float("inf")).all())
    return {"adm": ok, "error": "" if ok else "прогноз не конечен или ≤ 0", "fr": fr, "info": info}


def _row(st, h: int, scope: str, r: dict, p) -> dict:
    row = {"id": st.id, "h": h, "adm": r["adm"], "error": r["error"], "time": _now(), "источник": "круг 4"}
    if "fr" in r:
        n = [m["n"] for a in r["info"].values() for t, m in a.items() if t != "_pit"]
        ex = D.excluded_counts(p, st, h, D.scan_days(p))
        row.update({f"m17_{scope}": metr.m17_of(r["fr"], scope), "n_rows": len(r["fr"]), "n_min": min(n), "excl_pairs": ex["pairs"], "excl_in_eval": ex["in_eval"], "repl": int(r["fr"]["repl"].sum())})
    return row


def _write(st, h: int, scope: str, r: dict) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    r["fr"].to_parquet(S.series_path(st, h, scope), index=False)
    S.info_path(st, h, scope).write_text(json.dumps(r["info"], ensure_ascii=False), encoding="utf-8")


def k3_rows(name: str) -> list:
    """Строки двух готовых клеток из таблицы круга 3 (`DEV.csv` / `FULL.csv`): значения не пересчитываются; ряд воспроизведён контролем."""
    d = pd.read_csv(S.k3_table(name), comment="#")
    return [{**r, "источник": "круг 3 (готовый ряд)"} for r in d[d["id"].isin(K3_CELLS)].to_dict("records")]


def cmd_register() -> list:
    S.DOCS.mkdir(parents=True, exist_ok=True)
    if (S.DOCS / "REG_BEFORE.json").exists():
        raise SystemExit("регистрация уже выполнялась (REG_BEFORE.json есть)")
    before = reg.counts()
    ids = reg.register_all()
    (S.DOCS / "REG_BEFORE.json").write_text(json.dumps({**before, "time": _now()}, ensure_ascii=False), encoding="utf-8")
    return ids


def cmd_pary() -> list:
    reg.need_registered()
    return PA.cmd_pary()


def cmd_scan() -> list:
    reg.need_registered()
    from models_v2.gl3v.harj_k3 import k3_vyhody as O3  # noqa: PLC0415

    p = D.load_panel("full")
    days = D.scan_days(p)
    rows = [{"ступень": s.n, "h": h, **D.excluded_counts(p, s, h, days)} for s in S.NEW for h in S.HORIZONS]
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "SKAN.csv").write_text(O3.skan_csv(days, rows), encoding="utf-8")
    return [f"скан до {S.LAST_DATE}: дней с дефектом {len(days)}: " + "; ".join(f"{r.ticker} {r.date.date()} (×{r.ratio:.2f})" for r in days.itertuples())]


def _write_csv(name: str, rows: list, status: str) -> str:
    text = status + "\n" + pd.DataFrame(rows).to_csv(index=False)
    (S.DOCS / name).write_text(text, encoding="utf-8")
    return text


def cmd_dev() -> list:
    reg.need_registered()
    if not (S.DOCS / "SKAN.csv").exists():
        raise SystemExit("нет SKAN.csv: скан дефектов — до dev")
    if (S.DOCS / DEV_CSV).exists():
        raise SystemExit("dev уже считался (DEV.csv есть)")
    p = D.load_panel("dev")
    ctl = KC.run("dev")  # воспроизведение K3.S3k, K3.S3k1 на dev — до расчёта клеток
    res = {(s.id, h): compute(s, h, "dev", p) for s, h in S.PAIRS}  # весь счёт dev — до первой записи
    rows = [_row(s, h, "dev", res[(s.id, h)], p) for s, h in S.PAIRS]
    for s, h in S.PAIRS:
        if "fr" in res[(s.id, h)]:
            _write(s, h, "dev", res[(s.id, h)])
            reg.record(s, h, next(r for r in rows if r["id"] == s.id and r["h"] == h)["m17_dev"])
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / KONTROL).write_text(json.dumps(ctl, indent=1, ensure_ascii=False), encoding="utf-8")
    (S.DOCS / "REG_AFTER.json").write_text(json.dumps({**reg.counts(), "time": _now()}, ensure_ascii=False), encoding="utf-8")
    text = _write_csv(DEV_CSV, rows + k3_rows("DEV.csv"), "# статус: разработка; круг 4 (корневая форма по тикерам, решётка 16 клеток), dev (дата цели ≤ 31.12.2021); full не считался")
    (S.DOCS / DEV_SHA).write_text(hashlib.sha256(text.encode("utf-8")).hexdigest() + "\n", encoding="utf-8")
    return [f"{r['id']} h{r['h']}: dev {r.get('m17_dev', float('nan')):.6f} допущена {r['adm']} {r['error']}" for r in rows] + [f"контроль {k}: {v}" for k, v in ctl.items()]


def ctl_ok(ctl: dict) -> bool:
    return all(v["ok"] for c in ctl.values() for v in c.values())


def dev_gate() -> dict:
    """Условие full: DEV.csv записан, его sha256 совпадает с записанным и контроль воспроизведения на dev ok; иначе отказ (T8)."""
    d, s = S.DOCS / DEV_CSV, S.DOCS / DEV_SHA
    if not d.exists() or not s.exists():
        raise SystemExit("full до записи таблицы dev (DEV.csv / DEV.sha256 нет)")
    if C3.sha_file(d) != s.read_text().strip():
        raise SystemExit("DEV.csv изменён после записи sha256")
    if not ctl_ok(json.loads((S.DOCS / KONTROL).read_text(encoding="utf-8"))):
        raise SystemExit("контроль воспроизведения не прошёл: full остановлен")
    return pd.read_csv(d, comment="#").set_index(["id", "h"]).to_dict("index")


def cmd_full() -> list:
    reg.need_registered()
    dev = dev_gate()
    if (S.DOCS / FULL_CSV).exists():
        raise SystemExit("full уже считался (FULL.csv есть)")
    ctl = KC.run("full")  # воспроизведение K3.S3k, K3.S3k1 на full — до первого нового ряда full
    (S.DOCS / KONTROL_FULL).write_text(json.dumps(ctl, indent=1, ensure_ascii=False), encoding="utf-8")
    if not ctl_ok(ctl):
        raise SystemExit("контроль воспроизведения на full не прошёл: счёт full остановлен")
    p, rows, lines = D.load_panel("full"), [], []
    for s in S.NEW:
        for h in S.HORIZONS:
            if not dev[(s.id, h)]["adm"]:
                rows.append({"id": s.id, "h": h, "adm": False, "error": "не допущена на dev: " + str(dev[(s.id, h)]["error"]), "time": _now(), "источник": "круг 4"})
                continue
            r = compute(s, h, "full", p)
            rows.append(_row(s, h, "full", r, p))
            if "fr" in r:
                _write(s, h, "full", r)
            lines.append(f"{s.id} h{h}: full {rows[-1].get('m17_full', float('nan')):.6f} допущена {r['adm']}")
    _write_csv(FULL_CSV, rows + k3_rows("FULL.csv"), "# статус: full (2017–2025 по дате прогноза), только ворота; просмотров = число строк «круг 4» с посчитанным М17 full")
    return lines


def cmd_out() -> list:
    from . import k4_vyhody as O  # noqa: PLC0415

    return O.cmd_out()


def main(argv: list) -> int:
    from . import k4_vyhody as O  # noqa: PLC0415

    cmds = {"--register": cmd_register, "--pary": cmd_pary, "--scan": cmd_scan, "--dev": cmd_dev, "--full": cmd_full, "--out": cmd_out}
    if len(argv) == 1 and argv[0] in cmds:
        print("\n".join(cmds[argv[0]]()))
        return 0
    if argv == ["--check"]:
        bad = reg.check() + O.check()
        print("\n".join(bad) if bad else "HARJ K4: регистрация, ряды, выбор и таблицы совпадают с пересборкой: ok")
        return 1 if bad else 0
    print("использование: " + " | ".join(list(cmds) + ["--check"]), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
