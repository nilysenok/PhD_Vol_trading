"""Лист ЗК-Л2 (блок X-032): ряды принятой версии (`XGB_BAZA_*`) и ОПОРЫ БЕЗ ДЕРЕВЬЕВ (`OPORA_LOGHAR_*`) для гибрида — запись, проверка, записка.

  python3 -m models_v2.gl3v.xgbtik.st43_ryady --write    # 48 файлов (parquet и csv) + SHA256SUMS.txt в data/regen/gl3v/XGBTIK/ryady_x032/
  python3 -m models_v2.gl3v.xgbtik.st43_ryady --check    # пересчёт из ячеек, побитная сверка, версия = ryady_x026 побайтно, М17 опоры = VKLAD.csv, ключи/rv = K14
  python3 -m models_v2.gl3v.xgbtik.st43_ryady --readme   # то же, что --check, и пишет zakrytie/{ZAPISKA_GIBRIDU,RYADY_X032}.md

Версия не менялась: файлы `XGB_BAZA_*` обязаны совпасть побайтно с одноимёнными `XGB_X026_*` в `ryady_x026/` (код `st38_*` вызывается, не копируется). Опора — `T28lxc62g_0` (пара круга 11, уже открытая);
форма `f_dev` выбрана по dev (`st37_data.best_dev_form`). Новых пар не открывается; данные после 27.02.2026 не читаются.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import st38_ryad as R, st38_ryady as Y, st38_sverka as V, st43_ryad as O
from .consts import DIR, DOC, HORIZONS
from .store import sha_file

OUT = DIR / "ryady_x032"
OLD = Y.OUT  # ryady_x026
DOC_OUT = DOC / "zakrytie"
VKLAD = DOC / "itog_x026" / "VKLAD.csv"
OPORA = "T28lxc62g_0"
P_VER, P_OLD, P_OP = "XGB_BAZA", Y.PREFIX, "OPORA_LOGHAR"
N_EXPECT = 39492
K14_PUB = {1: (0.482459, 0.482583), 5: (0.729579, 0.730143), 22: (0.9014, 0.904356)}  # базовая HAR-J, чтения А и Б (ITOG2/ZAPISKA_CHATAM.md)


def opora_names(h: int) -> dict:
    return {"series_full": f"{P_OP}_h{h}", "series_t19": f"{P_OP}_T2019_h{h}", "loss_full": f"{P_OP}_POTERI_full_h{h}", "loss_t19": f"{P_OP}_POTERI_T2019_h{h}"}


def to_old_name(name: str) -> str:
    """`XGB_BAZA_…` → одноимённый файл `XGB_X026_…` прежних рядов (расширение сохраняется)."""
    return name.replace(P_VER, P_OLD, 1)


def rename_version(frames26: dict) -> dict:
    return {n.replace(P_OLD, P_VER, 1): fr for n, fr in frames26.items()}


def opora_frames(series: pd.DataFrame, h: int, f_dev=None) -> dict:
    """Четыре таблицы опоры горизонта h (full, тест 2019, потери full и 2019) из ряда версии."""
    n = opora_names(h)
    s = O.opora_series(series, f_dev)
    L = O.opora_losses(s)
    return {n["series_full"]: s, n["loss_full"]: L, n["series_t19"]: O.year_slice(s, R.TEST_YEAR, "test2019"), n["loss_t19"]: O.year_slice(L, R.TEST_YEAR, "test2019")}


def f_dev_of(rows_o: pd.DataFrame, tp_rv: pd.DataFrame, form_dev: str, form: str):
    """Прогноз опоры в лучшей по dev форме (массив в порядке ряда) или None, если форма та же, что у версии."""
    if form_dev == form:
        return None
    return R.make_series(rows_o, rows_o, form_dev, tp_rv)["f"].to_numpy()


def build_all(inputs: dict, dev_forms: dict) -> tuple:
    """(таблицы x032 {имя: таблица}, таблицы в прежних именах x026 — для сверок `st38`)."""
    f26 = Y.build_frames(inputs)
    out = dict(rename_version(f26))
    for h, i in inputs.items():
        s = f26[Y.base_names(h)["series_full"]]
        out.update(opora_frames(s, h, f_dev_of(i["rows_o"], i["tp_rv"], dev_forms[h], i["form"])))
    return out, f26


def identical_to_old(out: Path = OUT, old: Path = OLD) -> list:
    """Нарушения: файл версии в `ryady_x032` не совпал побайтно (sha256) с одноимённым в `ryady_x026` либо отсутствует."""
    bad = []
    for h in HORIZONS:
        for key, n in Y.base_names(h).items():
            for ext in ("parquet", "csv"):
                a, b = out / f"{n.replace(P_OLD, P_VER, 1)}.{ext}", old / f"{n}.{ext}"
                if not a.exists() or not b.exists():
                    bad.append(f"{a.name}: нет файла ({a.exists()}/{b.exists()})")
                elif sha_file(a) != sha_file(b):
                    bad.append(f"{a.name}: не равен {b.name} побайтно")
    return bad


def vklad_row(h: int, okno: str, ryad: str = "опора", path: Path = VKLAD) -> float:
    """М17 строки «опора» (форма версии; «опора*» — лучшая по dev форма) окна full / 2019 из `VKLAD.csv`."""
    d = pd.read_csv(path, sep=";", comment="#")
    r = d[(d["tip"] == "uroven") & (d["h"] == h) & (d["ryad"] == ryad) & (d["okno"] == okno)]
    if len(r) != 1:
        raise ValueError(f"VKLAD: h{h} {okno}: строк {len(r)}")
    return float(r["m17"].iloc[0])


def opora_check(frames: dict, h: int, k14_s, k14_l, vklad=vklad_row) -> tuple:
    """(нарушения, числа) опоры на горизонте h: М17 А/Б/2019 против VKLAD (6 знаков), строк, ключи и rv против K14, `f` = столбец `opora` версии, `f_dev` где нужен."""
    n, v = opora_names(h), frames[f"{P_VER}_h{h}"]
    s, L, t = frames[n["series_full"]], frames[n["loss_full"]], frames[n["loss_t19"]]
    k = V.vs_k14(s, k14_s, L, k14_l)
    num = {"A": R.m17(L, "A"), "B": R.m17(L, "B"), "T19": R.m17(t), "k14": k, "dev_form": "f_dev" in s}
    num["vklad_A"], num["vklad_T19"] = vklad(h, "full"), vklad(h, "2019")
    num["k14_A"], num["k14_B"] = R.m17(k14_l, "A"), R.m17(k14_l, "B")
    bad = [f"h{h}: " + p for p in V.problems({}, k, N_EXPECT)]
    for key, ref in (("k14_A", K14_PUB[h][0]), ("k14_B", K14_PUB[h][1])):
        if round(num[key], V.DECIMALS) != ref:
            bad.append(f"h{h}: {key} {num[key]:.8f} ≠ записка HAR-J {ref}")
    for key, ref in (("A", "vklad_A"), ("T19", "vklad_T19")):
        if round(num[key], V.DECIMALS) != round(num[ref], V.DECIMALS):
            bad.append(f"h{h}: М17 опоры {key} {num[key]:.8f} ≠ VKLAD {num[ref]:.8f}")
    if not (s["f"].to_numpy() == v["opora"].to_numpy()).all():
        bad.append(f"h{h}: f опоры не равен столбцу opora ряда версии")
    if "f_dev" in s:
        if not O.dev_frame_ok(s["f_dev"], s["f"]):
            bad.append(f"h{h}: f_dev не отличается от f")
        num["A_dev"], num["vklad_A_dev"] = R.m17(O.opora_losses(s.assign(f=s["f_dev"])), "A"), vklad(h, "full", "опора*")
        if round(num["A_dev"], V.DECIMALS) != round(num["vklad_A_dev"], V.DECIMALS):
            bad.append(f"h{h}: М17 опоры в лучшей по dev форме {num['A_dev']:.8f} ≠ VKLAD {num['vklad_A_dev']:.8f}")
    return bad, num


def selfcheck(frames: dict, frames26: dict, sel: dict, log=print) -> tuple:
    """(нарушения, числа) версии (`st38_ryady.selfcheck`) и опоры; числа — {h: {'version': ..., 'opora': ...}}."""
    bad, nv = Y.selfcheck(frames26, sel, log)
    nums = {h: {"version": nv[h]} for h in HORIZONS}
    for h in HORIZONS:
        k14_s, k14_l = Y.k14_frames(h)
        b, nums[h]["opora"] = opora_check(frames, h, k14_s, k14_l)
        bad += b
        o = nums[h]["opora"]
        log(f"h{h}: опора М17 А/Б/2019 {o['A']:.6f}/{o['B']:.6f}/{o['T19']:.6f} (VKLAD {o['vklad_A']:.6f}/{o['vklad_T19']:.6f}); строк {o['k14']['n']}; ключи {o['k14']['only_version']}/{o['k14']['only_k14']}; "
            f"rv отн. {o['k14']['rv_rel']:.1e}; f_dev {'есть' if o['dev_form'] else 'нет'}")
    return bad, nums


def dev_forms_of(sel: dict) -> dict:
    """Лучшая по dev форма опоры по h (`st37_data.best_dev_form`, цель ≤ 31.12.2021)."""
    from . import st37_data as DT
    return {h: DT.best_dev_form(OPORA, h) for h in sel}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for k in ("write", "check", "readme"):
        g.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args(argv)
    sel = Y.load_selection()
    frames, f26 = build_all(Y.load_inputs(sel), dev_forms_of(sel))
    sums = Y.write_frames(frames, OUT) if a.write else Y.read_sums(OUT)
    bad = [] if a.write else Y.check_files(frames, OUT)
    bad += identical_to_old()
    sbad, nums = selfcheck(frames, f26, sel)
    bad += sbad
    print(f"файлов {len(sums)}; нарушений {len(bad)}")
    print("\n".join(bad) or "ok")
    if a.readme and not bad:
        from . import st43_readme
        DOC_OUT.mkdir(parents=True, exist_ok=True)
        st43_readme.write(DOC_OUT, sel, nums, sums, dev_forms_of(sel))
        print(f"записано {DOC_OUT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
