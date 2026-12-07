"""Лист ИТ-Л2: ряды прогнозов и дневные потери версии XGBoost (выбор круга 11) для линии гибрида — запись, проверка, описание.

  python3 -m models_v2.gl3v.xgbtik.st38_ryady --write    # 24 файла (parquet и csv) + SHA256SUMS.txt в data/regen/gl3v/XGBTIK/ryady_x026/
  python3 -m models_v2.gl3v.xgbtik.st38_ryady --check    # пересчёт из ячеек, побитная сверка файлов и sha256, М17 против VYBOR_K11.csv, ключи/rv/d_t против K14
  python3 -m models_v2.gl3v.xgbtik.st38_ryady --readme   # то же, что --check, и пишет docs/plany/xgb/tik/itog_x026/RYADY.md

Версию (ступень, форма) берёт ТОЛЬКО из `VYBOR_K11.csv`; опора — `T28{o}_0` той же опоры в той же форме. Читаются только готовые ячейки (пары круга 11 уже открыты) и панель до 03.02.2026 (`st26_cel`).
Чистые функции — `st38_ryad`, сверки — `st38_sverka`, текст описания — `st38_readme`. Код возврата 1 при любом нарушении.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from . import st38_ryad as R, st38_sverka as V
from .consts import DIR, DOC, HORIZONS
from .store import sha_file

OUT = DIR / "ryady_x026"
DOC_OUT = DOC / "itog_x026"
VYBOR = DOC / "krug_11" / "VYBOR_K11.csv"
PREFIX = "XGB_X026"
SUMS = "SHA256SUMS.txt"


def num(s: str) -> float:
    return float(s.replace(",", "."))


def load_selection(path: Path = VYBOR) -> dict:
    """{h: {stage, form, A, B, T19}} из VYBOR_K11.csv (разделитель `;`, десятичная запятая); не три горизонта — ValueError."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    sel = {int(r["h"]): {"stage": r["stupen"], "form": r["forma"], "A": num(r["M17_full_A"]), "B": num(r["M17_full_B"]), "T19": num(r["M17_2019"])} for r in rows}
    if sorted(sel) != list(HORIZONS):
        raise ValueError(f"VYBOR: горизонты {sorted(sel)}")
    return sel


def base_names(h: int) -> dict:
    return {"series_full": f"{PREFIX}_h{h}", "series_t19": f"{PREFIX}_T2019_h{h}", "loss_full": f"{PREFIX}_POTERI_full_h{h}", "loss_t19": f"{PREFIX}_POTERI_T2019_h{h}"}


def build_frames(inputs: dict) -> dict:
    """{имя файла без расширения: таблица} по `inputs = {h: {rows_v, rows_o, tp_rv, form}}`; рядом — ряды и потери full и тест 2019."""
    out = {}
    for h, i in inputs.items():
        n = base_names(h)
        s = R.make_series(i["rows_v"], i["rows_o"], i["form"], i["tp_rv"])
        L = R.make_losses(s)
        out[n["series_full"]], out[n["loss_full"]] = s, L
        out[n["series_t19"]], out[n["loss_t19"]] = R.year_slice(s, R.TEST_YEAR, "test2019"), R.year_slice(L, R.TEST_YEAR, "test2019")
    return out


def write_frames(frames: dict, out: Path = OUT) -> dict:
    """Пишет parquet и csv каждой таблицы и `SHA256SUMS.txt` (имя — sha256, по алфавиту); возвращает {файл: sha256}."""
    out.mkdir(parents=True, exist_ok=True)
    for name, fr in frames.items():
        fr.to_parquet(out / f"{name}.parquet", index=False)
        fr.to_csv(out / f"{name}.csv", index=False)
    sums = {p.name: sha_file(p) for p in sorted(out.iterdir()) if p.suffix in (".parquet", ".csv")}
    (out / SUMS).write_text("".join(f"{n} — {s}\n" for n, s in sums.items()))
    return sums


def read_sums(out: Path = OUT) -> dict:
    return {l.split(" — ")[0]: l.split(" — ")[1].strip() for l in (out / SUMS).read_text().splitlines() if l.strip()}


def check_files(frames: dict, out: Path = OUT) -> list:
    """Нарушения: файла нет, sha256 не равен записанному, parquet не равен пересчёту побитно, csv не совпал с текстом пересчёта."""
    bad, sums = [], read_sums(out)
    for name, fr in frames.items():
        for ext in ("parquet", "csv"):
            f = out / f"{name}.{ext}"
            if not f.exists():
                bad.append(f"{f.name}: нет файла")
            elif sums.get(f.name) != sha_file(f):
                bad.append(f"{f.name}: sha256 не равен записанному")
        try:
            pd.testing.assert_frame_equal(pd.read_parquet(out / f"{name}.parquet"), fr, check_exact=True)
        except (AssertionError, FileNotFoundError) as e:
            bad.append(f"{name}.parquet: не равен пересчёту ({str(e).splitlines()[0]})")
        if (out / f"{name}.csv").exists() and (out / f"{name}.csv").read_text() != fr.to_csv(index=False):
            bad.append(f"{name}.csv: не совпал с пересчётом")
    extra = set(sums) - {f"{n}.{e}" for n in frames for e in ("parquet", "csv")}
    return bad + [f"{n}: лишняя строка в {SUMS}" for n in sorted(extra)]


def k14_frames(h: int) -> tuple:
    """(ряд K14, потери K14) full по h — копия HAR-J, только чтение."""
    from .st26_metrika import K14_DIR
    stem = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
    return pd.read_parquet(K14_DIR / f"{stem}_h{h}.parquet"), pd.read_parquet(K14_DIR / f"{stem}_POTERI_full_h{h}.parquet")


def selfcheck(frames: dict, sel: dict, log=print) -> tuple:
    """(нарушения, числа) по всем h: М17 против VYBOR, ключи/rv/d_t против K14, repl на выходных."""
    bad, nums = [], {}
    for h in HORIZONS:
        n = base_names(h)
        s, L = frames[n["series_full"]], frames[n["loss_full"]]
        s_vyb = V.vs_vybor(L, frames[n["loss_t19"]], sel[h])
        k14_s, k14_l = k14_frames(h)
        k = V.vs_k14(s, k14_s, L, k14_l)
        wk = s["date"].dt.weekday >= 5
        nums[h] = {"vybor": s_vyb, "k14": k, "repl": int(s["repl"].sum()), "n_t19": len(frames[n["series_t19"]]), "weekend_not_repl": int((wk & ~s["repl"]).sum())}
        bad += [f"h{h}: {p}" for p in V.problems(s_vyb, k)]
        if nums[h]["weekend_not_repl"]:
            bad.append(f"h{h}: выходных строк без repl: {nums[h]['weekend_not_repl']}")
        log(f"h{h}: М17 А/Б/2019 {s_vyb['A'][0]:.6f}/{s_vyb['B'][0]:.6f}/{s_vyb['T19'][0]:.6f}; строк {k['n']} (K14 {k['n_k14']}); ключи расходятся {k['only_version']}/{k['only_k14']}; "
            f"rv отн. {k['rv_rel']:.2e}; d_t {k['n_dt']} дат, сумма {k['sum_dt']:.6f} = М17(K14) − М17(версии) {k['m17_k14'] - k['m17_version']:.6f}")
    return bad, nums


def load_inputs(sel: dict, log=print) -> dict:
    """Боевые входы: ячейки версии и опоры (якоря 2017–2025, с строками конца декабря 2025) и цель этих строк из панели; формы включены в процессе (`st14_forms.enable()` после `register()`)."""
    from . import ocenka, st14_forms, st26_cel, st26_metrika as MK, st35_stages as S
    S.register()
    st14_forms.enable()
    m, ext = st26_cel.extended_matrix()
    out = {}
    for h, s in sel.items():
        o = f"T28{S.opora_of(s['stage'])}_0"
        rv_, ro_ = MK.read_rows_a(s["stage"], h), MK.read_rows_a(o, h)
        if rv_ is None or ro_ is None:
            raise RuntimeError(f"{s['stage']} / {o} h{h}: ячейки не готовы")
        f_lib = ocenka.form_frames(rv_)[s["form"]]["f"].to_numpy()
        if not (f_lib == R.apply_form(rv_, s["form"])).all():
            raise RuntimeError(f"h{h}: форма {s['form']} не совпала с `ocenka.form_frames`")
        out[h] = {"rows_v": rv_, "rows_o": ro_, "tp_rv": st26_cel.new_rows(m, ext, h), "form": s["form"]}
        log(f"h{h}: {s['stage']} · {s['form']}, опора {o}; строк ячеек {len(rv_)}, целей из панели {len(out[h]['tp_rv'])}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for k in ("write", "check", "readme"):
        g.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args(argv)
    sel = load_selection()
    frames = build_frames(load_inputs(sel))
    sums = write_frames(frames) if a.write else read_sums()
    bad = [] if a.write else check_files(frames)
    sbad, nums = selfcheck(frames, sel)
    bad += sbad
    print(f"файлов {len(sums)}; нарушений {len(bad)}")
    print("\n".join(bad) or "ok")
    if a.readme and not bad:
        from . import st38_readme
        (DOC_OUT / "RYADY.md").write_text(st38_readme.text(sel, nums, sums, frames))
        print(f"записано {DOC_OUT / 'RYADY.md'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
