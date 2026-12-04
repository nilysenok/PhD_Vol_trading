#!/usr/bin/env python3
"""Л6/Л7б: пересчёт подходов B, C, D (S3 Donchian, S4 Supertrend, дневной ТФ) по файлу прогнозов.

  pereschet.py --prognozy FILE --vyhod DIR [--sravnit БАЗА] [--pereschitat-a] [--workers N<=2] [--tickers A,B]
  pereschet.py --prognozy ИСХОДНЫЙ_FILE --check     побитная сверка с Л3 (c22a); пишет только во временный каталог
  pereschet.py --svodka КАТАЛОГ --vyhod DIR [--sravnit БАЗА]   сводка из готовых позиций (daily_positions.parquet или pos_*.parquet), без счёта
  pereschet.py --check-svodka КАТАЛОГ              пересборка сводки и сравнение с КАТАЛОГ/summary.csv; ничего не пишет

--sravnit БАЗА — таблица «подход × стратегия: на базе / на новых / разница» + доля дней с изменившейся позицией.
Код — коммит c22a4b367, сетки, правила выбора, комиссии и период не меняются: отличается только файл прогнозов.
Подбор параметров B, C, D по валидации (2020 … год перед тестом) остаётся внутри кода — это часть метода диссертации.
Данные с 02.03.2026 не читаются (обрезка date <= 2026-02-27 при чтении).
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pereschet_lib as P  # noqa: E402
import pereschet_svod as S  # noqa: E402
import pereschet_vhod as V  # noqa: E402

NOTE = ("Подбор параметров B, C, D по валидации выполняется внутри кода c22a4b367 заново на присланных прогнозах "
        "(метод диссертации); параметры стратегий, сетки, комиссии и период не менялись.")


def _prepare(path, tickers):
    try:
        vp, info = V.proverit(path)
    except V.VhodError as e:
        print("ОТКАЗ входа (ничего не записано):\n  " + "\n  ".join(e.messages), file=sys.stderr)
        raise SystemExit(2)
    print(f"вход: принято {info['строк_принято']} строк из {info['строк_всего']}; "
          f"после 27.02.2026 отрезано {info['строк_после_границы_отрезано']} (значения не читались)")
    if info["nan_как_в_исходном"]:
        n = sum(info["nan_как_в_исходном"].values())
        print(f"NaN σ в периоде (не заполняются, как в исходном): {n} значений, по бумаге.столбцу {info['nan_как_в_исходном']}")
    for c, a in (info.get("выравнивание") or {}).items():
        print(f"выравнивание {c}: максимум корреляции σ²[d] с r²[d+k] при k: {a['лаги']}; поздних (k ≥ {V.LATE_FROM}) "
              f"{a['поздних']} из {a['бумаг']} (отказ при ≥ {V.LATE_MIN})")
    print(NOTE)
    return vp, info


def _compute(vp, tickers, workers, pereschitat_a):
    scripts = P.code_dir()
    pos, ctx = P.run_all(scripts, vp, tickers, workers)
    params = P.check_params(ctx["swf"], ctx["v4"])
    if not pereschitat_a:
        pos = P.merge_a(pos, P.load_c22a(tickers, "A"))
    return pos, ctx, params


def cmd_check(a):
    if P.L.sha256(a.prognozy) != P.L.sha256(V.ORIGINAL):
        print("FAIL: --check применим только к исходному файлу прогнозов (sha не совпал)", file=sys.stderr)
        return 2
    vp, _ = _prepare(a.prognozy, None)
    tickers = V.TICKERS
    pos, _, _ = _compute(vp, tickers, a.workers, False)  # в памяти; на диск пишет только git archive скриптов (tmp)
    d = P.diff_positions(pos, P.load_c22a(tickers))
    print("сверка с c22a (позиции A, B, C, D):", d)
    print("OK" if P.is_identical(d) else "FAIL")
    return 0 if P.is_identical(d) else 1


def _empty_out(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        print(f"ОТКАЗ: {out} не пуст (повторная запись запрещена)", file=sys.stderr)
        return False
    return True


def _svodka_outputs(pos, base_dir):
    """Всё, что пишется рядом с позициями: сводка, часть манифеста, таблица сравнения (считается до записи)."""
    summ, skipped = S.build_summary(pos)
    extra = {}
    if skipped:
        print("ПРОПУЩЕНО:", skipped)
    else:
        kr = S.rate_info()[1]
        print(f"ставка: {kr['file']} (sha256 {kr['file_sha256'][:16]}…), ряд {kr['rows']} строк до {kr['last_date']}, "
              f"sha256 ряда {kr['series_sha256'][:16]}…; {kr['note']}")
    extra.update(S.manifest_part(pos, skipped))
    cmp_df = None
    if base_dir and skipped:
        print("сравнение с базой не выведено: портфельные показатели требуют всех 17 бумаг (набор неполный)")
    elif base_dir:
        cmp_df = S.sravnit(S.read_positions_dir(base_dir), pos, sn=summ)
        print(cmp_df.to_string())
    return summ, extra, cmp_df


def _write(out, files):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in files.items():
        if name.endswith(".parquet"):
            obj.to_parquet(out / name, index=False)
        elif name.endswith(".csv"):
            obj.to_csv(out / name, index=False)
        else:
            (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print(f"записано в {out}: {', '.join(files)}")


def cmd_run(a):
    if not _empty_out(a.vyhod):
        return 2
    tickers = a.tickers.split(",") if a.tickers else V.TICKERS
    if not set(tickers) <= set(V.TICKERS):
        print("ОТКАЗ: неизвестные бумаги в --tickers", file=sys.stderr)
        return 2
    vp, info = _prepare(a.prognozy, tickers)
    pos, ctx, params = _compute(vp, tickers, a.workers, a.pereschitat_a)
    summ, extra, cmp_df = _svodka_outputs(pos, a.sravnit)
    manifest = {"prognozy_sha256": P.L.sha256(a.prognozy), "code": P.code_shas(), "params_sha256": params,
                "data_sha256": P.check_data(ctx["swf"].DATA_DIR), "alignment": info["выравнивание"],
                "date": datetime.now().isoformat(timespec="seconds"), "period": "2022-01-01 … 2026-02-27 (daily)",
                "rows_input": {k: info[k] for k in ("строк_всего", "строк_после_границы_отрезано", "строк_принято")},
                "rows_positions": len(pos), "tickers": tickers, "a_source": "пересчитан" if a.pereschitat_a else "c22a (sha сверен)",
                "wall_sec": ctx["wall_sec"], "note": NOTE, **extra}
    files = {"daily_positions.parquet": pos, "summary.csv": summ, "manifest.json": manifest}
    if cmp_df is not None:
        files["sravnenie.csv"] = cmp_df
    print(summ.to_string())
    _write(a.vyhod, files)
    return 0


def cmd_svodka(a):
    if not _empty_out(a.vyhod):
        return 2
    pos = S.read_positions_dir(a.svodka)
    summ, extra, cmp_df = _svodka_outputs(pos, a.sravnit)
    manifest = {"source_dir": str(a.svodka), "date": datetime.now().isoformat(timespec="seconds"),
                "code": P.code_shas(), "rows_positions": len(pos), "tickers": sorted(pos["ticker"].unique()), **extra}
    f = Path(a.svodka) / "daily_positions.parquet"
    if f.is_file():
        manifest["positions_sha256"] = P.L.sha256(f)
    files = {"summary.csv": summ, "manifest.json": manifest}
    if cmp_df is not None:
        files["sravnenie.csv"] = cmp_df
    print(summ.to_string())
    _write(a.vyhod, files)
    return 0


def cmd_check_svodka(a):
    ok, text = S.check_svodka(a.check_svodka)
    print(text)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--prognozy")
    ap.add_argument("--vyhod")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--svodka")
    ap.add_argument("--check-svodka")
    ap.add_argument("--sravnit")
    ap.add_argument("--pereschitat-a", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tickers")
    a = ap.parse_args(argv)
    if a.workers < 1 or a.workers > 2:
        ap.error("--workers: 1 или 2 (не более 2 процессов счёта)")
    if a.check_svodka:
        if a.prognozy or a.vyhod or a.svodka or a.check or a.sravnit or a.tickers or a.pereschitat_a:
            ap.error("--check-svodka используется отдельно, ничего не пишет")
        return cmd_check_svodka(a)
    if a.svodka:
        if not a.vyhod or a.prognozy or a.check or a.tickers or a.pereschitat_a:
            ap.error("--svodka: нужен --vyhod; без --prognozy, --check, --tickers, --pereschitat-a")
        return cmd_svodka(a)
    if not a.prognozy:
        ap.error("нужен --prognozy (или --svodka / --check-svodka)")
    if a.check == bool(a.vyhod):
        ap.error("нужен ровно один из --vyhod и --check")
    if a.check and (a.tickers or a.pereschitat_a or a.sravnit):
        ap.error("--check не сочетается с --tickers, --pereschitat-a и --sravnit")
    return cmd_check(a) if a.check else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
