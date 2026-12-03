"""LEST HJ1, В1-Ж348: выходы `rezultat/V1/` (TABLICA_VLADELTSU.csv, USTOYCHIVOST.csv, REZULTAT_V1.md) и команды. Только эти три файла + GATES_V1.md (его пишет расчётчик отдельно);
прежние выходы `rezultat/*` не открываются на запись. `--run` — запись (существующие файлы не перезаписываются); `--check` — пересчёт из рядов и побайтное сравнение с записанным (только чтение)."""
from __future__ import annotations

import csv
import io
import sys

from . import spec as S, v1, v1_text

STATUS = "разработка (dev, t⁺ ≤ 31.12.2021); full 2017–2025 по дате цели (ряды лестницы) — ворота цели; 2026 не открывалась; критерий В1-Ж348 (решение владельца 03.12.2026, отступление от В2)"
HEAD = ["role", "key", "id", "d", "w", "m", "J", "params", "reest", "est_dev", "est_full", "m17_dev", "m17_full", "reserve_pct",
        "worse_vs_R9_tickers_dev_of17", "worse_vs_R9_years_dev_of5", "worse_vs_R9_tickers_full_of17", "worse_vs_R9_years_full_of9",
        "worse_vs_K1E1_tickers_dev_of17", "worse_vs_K1E1_years_dev_of5", "worse_vs_K1E1_tickers_full_of17", "worse_vs_K1E1_years_full_of9",
        "ref_loss_dev_pct", "ref_loss_full_pct", "ref_max_year_dev_pct", "ref_years_over1_dev_of5", "ref_tickers_over1_dev_of17", "ref_crisis2020_pct",
        "ref_max_year_full_pct", "ref_years_over1_full_of9", "ref_tickers_over1_full_of17", "ref_crisis2022_full_pct"]
YN = lambda v: "да" if v else "нет"  # noqa: E731
f4 = lambda x: "—" if x is None else f"{x:.4f}"  # noqa: E731


def _k(p, kind: str) -> str:
    return "—" if p is None else f"{p['worse_' + kind]}/{p['n_' + kind]}"


def csv_row(r: dict) -> list:
    d, f = r["stab_dev"], r["stab_full"]
    cols = [_k(r[f"vs_{ref}_{w}"], k) for ref in ("R9", "K1E1") for w in v1.W for k in ("t", "y")]
    # порядок столбцов: R9 (dev бумаги, dev годы, full бумаги, full годы), затем K1E1 так же
    return [r["role"], r["key"], r["id"], YN(r["d"]), YN(r["w"]), YN(r["m"]), YN(r["J"]), r["params"], r["reest"], r["est_dev"], r["est_full"], f"{r['m17_dev']:.8f}", f"{r['m17_full']:.8f}",
            f"{r['reserve_pct']:.4f}", *cols, f4(d["loss"]), f4(f["loss"]), f4(d["max_year"]), d["years_over"], d["ticks_over"], f4(d["crisis20"]), f4(f["max_year"]), f["years_over"], f["ticks_over"], f4(f["crisis22"])]


def _csv(header: list, rows: list) -> str:
    buf = io.StringIO()
    buf.write("# " + STATUS + "\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def detail_rows(det: dict) -> list:
    lim, out = S.thresholds()["lim_pct"], []
    for (key, w), st in det.items():
        out += [[key, w, "year", y, f"{v:.4f}", YN(v > lim)] for y, v in sorted(st["year"].items())]
        out += [[key, w, "ticker", t, f"{v:.4f}", YN(v > lim)] for t, v in sorted(st["tick"].items())]
    return out


def build() -> dict:
    """Все три файла как текст из рядов (одна и та же сборка для записи и для `--check`)."""
    fr = v1.frames()
    sel, rows, det = v1.table(fr)
    texts = {"TABLICA_VLADELTSU.csv": _csv(HEAD, [csv_row(r) for r in rows]), "USTOYCHIVOST.csv": _csv(["key", "window", "kind", "item", "loss_vs_K1E1_pct", "over_1pct"], detail_rows(det))}
    texts["REZULTAT_V1.md"] = v1_text.report(sel, rows, S.gate(), S.target())
    return texts


def cmd_run() -> list:
    v1.OUT.mkdir(parents=True, exist_ok=True)
    texts = build()
    ex = [n for n in texts if (v1.OUT / n).exists()]
    if ex:
        raise SystemExit(f"выходы уже записаны: {ex} (не перезаписываются)")
    for n, t in texts.items():
        (v1.OUT / n).write_text(t, encoding="utf-8")
    return [str(v1.OUT / n) for n in texts]


def cmd_check() -> list:
    """Только чтение: пересчёт из рядов совпадает с записанными файлами побайтно."""
    bad = []
    for n, t in build().items():
        p = v1.OUT / n
        if not p.exists():
            bad.append(f"{n}: нет файла")
        elif p.read_text(encoding="utf-8") != t:
            bad.append(f"{n}: не равен пересчёту из рядов")
    return bad


def main(argv: list) -> int:
    if argv == ["--run"]:
        print("\n".join(cmd_run()))
        return 0
    if argv == ["--check"]:
        bad = cmd_check()
        print("\n".join(bad) if bad else "V1: таблица воспроизведена из рядов: ok")
        return 1 if bad else 0
    print("использование: --run | --check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
