"""Итоговая статистика главы 3 (Р4-DMF): Ж1 (9 основных DM), Ж2 (расширенная матрица), Ж3 (интервалы), Ж4 (Холм по семействам), Ж5 (гипотезы), Ж6 (история поиска), H1.8, `FINAL.md`.

CLI: `--write` | `--check`. `--write` снимает входы (манифесты FIX, sha рядов гибрида и LGB h22, sha `NI_FIX.csv`, N реестра) в `STAT/INPUTS/final_FIX.json` и считает по снимку;
`--check` считает по снимку, ничего не пишет, живой реестр не читает; изменившийся вход — отказ «нужен --write» (класс № 178). Карточка: `STAT/DMF_CARD.md`.
"""
from __future__ import annotations

import hashlib
import json
import sys

from ..common import reestr
from . import boot, final_h18, final_hyp as FH, final_md, final_rows as R, final_stat as FS
from . import series as S
from .csvio import to_text

SNAP = S.STAT / "INPUTS" / "final_FIX.json"
NI = S.STAT / "NI_FIX.csv"
C_ROW = ["family", "window", "h", "hyp", "hybrid", "base", "T", "lag", "n_rows", "m17_new", "m17_base", "delta_pct", "dm_hln", "p1", "p_holm", "p_boot", "p_boot_holm", "status_raw", "status", "reserve", "note"]
C_ROW1 = C_ROW[:C_ROW.index("base") + 1] + ["base_id", "base_kl"] + C_ROW[C_ROW.index("base") + 1:]  # Ж1: версия и КЛ базы (Р4-STATKL)
C_CI = ["family", "window", "h", "hyp", "base", "delta_pct", "ci_lo", "ci_hi", "ci_level", "ci_method", "B", "seed"]
C_HOLM = ["family", "window", "h", "hyp", "base", "p1", "p_holm", "p_boot", "p_boot_holm", "m_declared", "rank", "alpha", "status_raw"]
C_H18 = ["h", "base", "delta_pct", "years_win", "years_n", "tickers_win", "tickers_n", "delta_high", "delta_low", "regime_none_dates", "u0", "u1", "u2", "u3", "verdict"]
HYPS = ["H1", "H1.1", "H1.2", "H1.3", "H1.4", "H1.5", "H1.6", "H1.7", "H1.8", "ext:gjr", "ext:lstm", "ext:gru"]
EXT_NAME = {"ext:gjr": "Гибрид против GJR-GARCH", "ext:lstm": "Гибрид против LSTM", "ext:gru": "Гибрид против GRU"}


def sha_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


HYB_KEYS = ("id", "h", "stage", "form", "special", "kl", "frame", "series")  # описание канала гибрида, которое читает генератор (блок `hybrid` манифеста FIX)


def take_inputs() -> dict:
    """Снимок входов `--write`: манифесты FIX + описание канала гибрида (блок `hybrid`) + sha файлов вне манифестов + sha NI_FIX + N реестра."""
    files = {k: sha_of(p) for k, p in R.input_files().items()}
    hyb = {str(h): {k: R.tek_rows.hybrid_block(h)[k] for k in HYB_KEYS} for h in (1, 5, 22)}
    return S.take_snapshot() | {"extra": {"files": files, "ni_fix_sha": sha_of(NI), "n_registry": reestr.n_program(), "hybrid": hyb}}


def stale_inputs(shot: dict) -> list:
    """Входы, чей sha расходится со снимком (пусто — все совпали); пути — из снимка (файл канала гибрида назван в нём), не из живого манифеста."""
    now = {k: sha_of(R.ROOT / k) for k in shot["extra"]["files"] if (R.ROOT / k).exists()} | {"NI_FIX.csv": sha_of(NI)}
    was = shot["extra"]["files"] | {"NI_FIX.csv": shot["extra"]["ni_fix_sha"]}
    return [k for k in was if now.get(k) != was[k]]


def ci_rows(rows: list) -> list:
    return [r | {"ci_level": 95, "ci_method": "процентильный бутстрап по датам, блок max(22, 2h)", "B": boot.B_MAIN, "seed": boot.SEED} for r in rows if r["data"] == "да"]


def holm_rows(rows: list) -> list:
    out = []
    for fam in FS.FAMILIES:
        for w in ("dev", "full"):
            g = sorted([r for r in rows if r["family"] == fam and r["window"] == w and "p1" in r], key=lambda r: r["p1"])
            out += [r | {"m_declared": FS.FAMILIES[fam], "rank": i + 1, "alpha": FS.ALPHA} for i, r in enumerate(g)]
    return out


def h18_rows(rows: list) -> tuple:
    """(строки H1.8 по трём эталонам, словарь результатов по (h, модель))."""
    out, res = [], {}
    for r in rows:
        if r["family"] == "main" and r["window"] == "full" and r["data"] == "да":
            res[(r["h"], r["model"])] = a = final_h18.h18(r["_L"], r["h"])
            out.append({"h": r["h"], "base": r["base"]} | a)
    return out, res


def zh5_rows(rows: list, res: dict, n_reg: int | None) -> list:
    full = {(r["hyp"], r["h"]): r for r in rows if r["window"] == "full"}
    total = []
    for h in (1, 5, 22):
        total.append(full[("H1.4", h)])
    out = []
    for hyp in HYPS:
        for h in (1, 5, 22):
            if hyp == "H1":
                out.append(FH.row5(full[("H1.4", h)], FH.OFFICIAL, n_reg))
            elif hyp == "H1.8":
                r = full[("H1.4", h)]
                out.append(FH.row_h18(r, res[(h, "HAR-J")], n_reg) if (h, "HAR-J") in res else FH.row5(r | {"data": "нет", "note": "нет таблицы потерь пары"}, "H1.8", n_reg))
            else:
                out.append(FH.row5(full[(hyp, h)], FH.NAME.get(hyp) or EXT_NAME[hyp], n_reg))
    out.append(FH.h1_total(total, n_reg))
    return out + FH.ni_rows(NI, n_reg)


def history(n_reg: int, rows: list) -> list:
    fam = ", ".join(f"{k}: {v}" for k, v in FS.FAMILIES.items())
    return [{"item": "N испытаний реестра программы", "value": n_reg, "note": "`reestr.n_program`, записан при --write; в p не входит (отступление от DSR, STAT_CARD §4)"},
            {"item": "Объявленное число гипотез семейств (m Холма)", "value": fam, "note": "DMF_CARD §3; m — объявленное, не число строк"},
            {"item": "Бутстрап", "value": f"B = {boot.B_MAIN}, seed {boot.SEED}", "note": "блок max(22, 2h) сессий, по датам целиком"},
            {"item": "Строк сравнений (dev + full)", "value": len(rows), "note": f"из них без ряда или ключей: {sum(1 for r in rows if r['data'] != 'да')}"}]


def outputs(shot: dict) -> dict:
    """Все выходы листа по снимку входов: имя файла → текст."""
    n_reg = shot["extra"]["n_registry"]
    with S.use_snapshot(shot):
        rows = R.all_rows()
    for r in rows:
        r["status"] = FH.status_row(r)
    h18r, res = h18_rows(rows)
    zh5 = zh5_rows(rows, res, n_reg)
    hist = history(n_reg, rows)
    clean = [{k: v for k, v in r.items() if k != "_L"} for r in rows]
    hyb = shot["extra"]["hybrid"]
    meta = {"commit": shot["1"]["commit"][:8], "n_registry": n_reg, "hybrid": {h: {"id": b["id"], "stage": b["stage"], "file": b["frame"]["file"], "sha": shot["extra"]["files"][b["frame"]["file"]][:12]} for h, b in hyb.items()}}
    sel = lambda fam: [r for r in clean if r["family"] == fam]  # noqa: E731
    return {"FINAL_ZH1.csv": to_text(sel("main"), C_ROW1), "FINAL_ZH1R.csv": to_text(sel("recommended"), C_ROW1), "FINAL_ZH2.csv": to_text(sel("extended"), C_ROW), "FINAL_ZH3.csv": to_text(ci_rows(clean), C_CI),
            "FINAL_ZH4.csv": to_text(holm_rows(clean), C_HOLM), "FINAL_ZH5.csv": to_text(zh5, FH.COLS5), "FINAL_ZH6.csv": to_text(hist, ["item", "value", "note"]),
            "FINAL_ZH7.csv": to_text(sel("reserve"), C_ROW),
            "FINAL_H18.csv": to_text(h18r, C_H18), "FINAL.md": final_md.render(clean, zh5, h18r, hist, meta)}


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: final --write | --check", file=sys.stderr)
        return 2
    if argv[0] == "--check" and not SNAP.exists():
        print(f"ОТКАЗ: нет снимка входов {SNAP.name}: нужен `--write`")
        return 1
    shot = take_inputs() if argv[0] == "--write" else json.loads(SNAP.read_text(encoding="utf-8"))
    bad = stale_inputs(shot) if argv[0] == "--check" else []
    if bad:
        print(f"ОТКАЗ: входы изменились после --write: {', '.join(bad)}; нужен `--write`")
        return 1
    outs = outputs(shot)
    if argv[0] == "--write":
        SNAP.parent.mkdir(parents=True, exist_ok=True)
        SNAP.write_text(json.dumps(shot, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        for name, text in outs.items():
            (S.STAT / name).write_text(text, encoding="utf-8")
        print(f"записано {len(outs)} файлов в {S.STAT}")
        return 0
    bad = [n for n, t in outs.items() if not (S.STAT / n).exists() or (S.STAT / n).read_text(encoding="utf-8") != t]
    print("OK: FINAL_* совпадают с пересчётом" if not bad else f"ОТКАЗ: расходятся с пересчётом: {', '.join(bad)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
