"""LEST HJ1, В1-Ж348: выходы `rezultat/V1/` (TABLICA_VLADELTSU.csv, USTOYCHIVOST.csv, REZULTAT_V1.md) и команды. Только эти три файла + GATES_V1.md (его пишет расчётчик отдельно);
прежние выходы `rezultat/*` не открываются на запись. `--run` — запись (существующие файлы не перезаписываются; `--rewrite` — поправка 04.12); `--check` — пересчёт из рядов и побайтное сравнение
с записанным (только чтение). `--popravka` пишет `rezultat/POPRAVKA_2026.md` (окно full: М17 по дате прогноза и по дате цели), `--popravka-check` — проверка только чтением."""
from __future__ import annotations

import csv
import io
import sys

from . import spec as S, v1, v1_text

STATUS = ("разработка (dev, t⁺ ≤ 31.12.2021); full 2017–2025 — ворота цели: у ступеней лестницы по дате цели, у R9 и точной по дате прогноза (17 пар с целью 05.01.2026, `POPRAVKA_2026.md`); "
          "выборка 2026 как окно не открывалась; критерий В1-Ж348 (решение владельца 03.12.2026, отступление от В2)")
POP = "POPRAVKA_2026.md"
HEAD = ["role", "key", "id", "d", "w", "m", "J", "params", "reest", "est_dev", "est_full", "m17_dev", "m17_full", "reserve_pct",
        "worse_vs_R9_tickers_dev_of17", "worse_vs_R9_years_dev_of5", "worse_vs_R9_tickers_full_of17", "worse_vs_R9_years_full_of9",
        "worse_vs_K1E1_tickers_dev_of17", "worse_vs_K1E1_years_dev_of5", "worse_vs_K1E1_tickers_full_of17", "worse_vs_K1E1_years_full_of9",
        "ref_loss_dev_pct", "ref_loss_full_pct", "ref_max_year_dev_pct", "ref_years_over1_dev_of5", "ref_tickers_over1_dev_of17", "ref_crisis2020_pct",
        "ref_max_year_full_pct", "ref_years_over1_full_of9", "ref_tickers_over1_full_of17", "ref_crisis2022_full_pct", "kl", "kl_mult_values_dev", "kl_mult_values_full"]
YN = lambda v: "да" if v else "нет"  # noqa: E731
f4 = lambda x: "—" if x is None else f"{x:.4f}"  # noqa: E731


def _k(p, kind: str) -> str:
    return "—" if p is None else f"{p['worse_' + kind]}/{p['n_' + kind]}"


def csv_row(r: dict) -> list:
    d, f, km = r["stab_dev"], r["stab_full"], r["kl_mult"]
    cols =[_k(r[f"vs_{ref}_{w}"], k) for ref in ("R9", "K1E1") for w in v1.W for k in ("t", "y")]
    # порядок столбцов: R9 (dev бумаги, dev годы, full бумаги, full годы), затем K1E1 так же
    return [r["role"], r["key"], r["id"], YN(r["d"]), YN(r["w"]), YN(r["m"]), YN(r["J"]), r["params"], r["reest"], r["est_dev"], r["est_full"], f"{r['m17_dev']:.8f}", f"{r['m17_full']:.8f}",
            f"{r['reserve_pct']:.4f}", *cols, f4(d["loss"]), f4(f["loss"]), f4(d["max_year"]), d["years_over"], d["ticks_over"], f4(d["crisis20"]), f4(f["max_year"]), f["years_over"], f["ticks_over"], f4(f["crisis22"]),
            r["kl"], "—" if km is None else km["dev"]["distinct"], "—" if km is None else km["full"]["distinct"]]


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


def cmd_run(rewrite: bool = False) -> list:
    """Запись трёх файлов V1. Существующие не перезаписываются; `--rewrite` (поправка 04.12: строка точной версии, формулировка окна) — перезапись только этих трёх файлов, прежние версии — в git."""
    v1.OUT.mkdir(parents=True, exist_ok=True)
    texts = build()
    ex = [n for n in texts if (v1.OUT / n).exists()]
    if ex and not rewrite:
        raise SystemExit(f"выходы уже записаны: {ex} (не перезаписываются; поправка — `--rewrite`)")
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


def popravka_text(d: dict) -> str:
    return v1_text.popravka(d, S.gate(), S.target())


def cmd_popravka() -> str:
    p = S.REZ / POP
    if p.exists():
        raise SystemExit(f"{POP} уже записан (не перезаписывается)")
    p.write_text(popravka_text(v1.popravka_rows(v1.frames())), encoding="utf-8")
    return str(p)


def cmd_popravka_check(d: dict | None = None) -> list:
    """Только чтение: файл поправки = сборке из рядов (17 пар достроены в памяти); числа таблицы V1 совпадают с числами поправки: ступени — по дате цели, R9 и FINAL — по дате прогноза."""
    d = d or v1.popravka_rows(v1.frames())
    p, bad = S.REZ / POP, []
    if not p.exists() or p.read_text(encoding="utf-8") != popravka_text(d):
        bad.append(f"{POP}: нет файла или не равен сборке из рядов")
    with open(v1.OUT / "TABLICA_VLADELTSU.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("# ")):
            k = r["key"]
            if k in d["rows"] and abs(float(r["m17_full"]) - d["rows"][k]["fwd" if k in ("R9", "FINAL") else "tgt"]) > 1e-8:
                bad.append(f"{k}: М17 full таблицы V1 не равен числу поправки")
    return bad


def main(argv: list) -> int:
    if argv in (["--run"], ["--run", "--rewrite"]):
        print("\n".join(cmd_run("--rewrite" in argv)))
        return 0
    if argv == ["--popravka"]:
        print(cmd_popravka())
        return 0
    if argv == ["--popravka-check"]:
        bad = cmd_popravka_check()
        print("\n".join(bad) if bad else "popravka-check: ok")
        return 1 if bad else 0
    if argv == ["--check"]:
        bad = cmd_check()
        print("\n".join(bad) if bad else "V1: таблица воспроизведена из рядов: ok")
        return 1 if bad else 0
    print("использование: --run [--rewrite] | --check | --popravka | --popravka-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
