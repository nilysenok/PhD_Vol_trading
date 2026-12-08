"""K33: счёт точной устойчивости открытого варианта (без каждой бумаги, сдвиг параметров, блочный бутстрап). Данные не читает: получает готовые
`{e: Rezultat}` движка (`pokazateli_schet.Rezultat`) либо функцию `schitat(v) -> {e: Rezultat}`; чтение и замок — в `vorota_ustoj.py`.

Определения — общие функции движка: шесть показателей `pokazateli.shest`, Шарп `metriki.pokazateli_portfelya` (избыточный, календарная шкала G, ddof = 1),
портфель `pokazateli.portfel_ryadov` (равные веса 1/число бумаг, ставка — из переданной `stavka_fn`). Своих определений нет.
"""
import dataclasses
import re

import numpy as np
import pandas as pd

from . import pokazateli, pokazateli_schet as ps, variant

BLOK, N_BOOT, ZERNO = 21, 5000, 20261204          # как в `chestnyj/krug_dsr.py` и разделе 5в пакета на разработке (блок 21, 5000, зерно 20261204)
DDOF = 1
SID = ("S1", "S2")
RE_PUT = re.compile(r"\(([^)]*)\)")


# ---------- без каждой бумаги ----------
def _portfel_bez(rs, tiker, let, stavka_fn):
    """Портфель без `tiker`: ряды остальных бумаг, веса 1/(n−1) (n — число бумаг расчёта) → (port, met, оставшиеся бумаги)."""
    ostal = tuple(x for x in rs.bumagi if x != tiker)
    port, met = pokazateli.portfel_ryadov(rs.ryady, ostal, stavka_fn, let)
    return port, met, ostal


def bez_bumagi(vid, opredelenie, rez, stavka_fn):
    """Строки «без бумаги» одного определения: по исполнению × стратегии × (все бумаги, затем каждая без одной). Шесть показателей — движка."""
    out = []
    for e in sorted(rez):
        for sid in SID:
            rs = getattr(rez[e], sid)
            base = {"variant": vid, "opredelenie": opredelenie, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid}
            out.append({**base, "bez_bumagi": f"(все {len(rs.bumagi)})", "tip": "все", **rs.shest})
            for t in rs.bumagi:
                port, met, _ = _portfel_bez(rs, t, rez[e].let, stavka_fn)
                out.append({**base, "bez_bumagi": t, "tip": "бумага", **pokazateli.shest(port, met, rez[e].let)})
    return out


# ---------- сдвиг параметров ----------
def spisok_sdvigov(csv_razrabotki):
    """Сдвиги на один шаг у пакета на разработке: из `USTOJCHIVOST_<id>_sdvig.csv` (строки с `bazovoe = 0`, порядок файла, по паре (параметр,
    значение) один раз) → [(имя «путь=значение», путь поля, значение)]. Имя — как `paket_ustoj._metka`."""
    df = pd.read_csv(csv_razrabotki)
    out, vid = [], set()
    for r in df[df["bazovoe"] == 0].itertuples():
        m = RE_PUT.search(r.parametr)
        put = m.group(1) if m else r.parametr
        if (put, r.znachenie) in vid:
            continue
        vid.add((put, r.znachenie))
        out.append((f"{put}={float(r.znachenie):g}", put, float(r.znachenie)))
    return out


PUTI = {"maks_sig": "razryv_otkr.maks_signalov", "porog": "razryv_otkr.porog", "cel": "razryv_otkr.cel", "okno": "razryv_otkr.okno",   # K40, K43: короткие имена сдвигов разрыва на открытии
        "porog_dl": "razryv_otkr.porog_storon.dlinnye", "porog_kor": "razryv_otkr.porog_storon.korotkie", "ves": "ves.mnozhitel"}   # K40e: пороги по сторонам (только своя сторона) и вес
CELYE = ("maks_sig", "okno")                                                                                   # целочисленные поля: значение сдвига приводится к int
BEZ_ILI = "bez_ili"                                                                                            # K40e: не число, а снятие блока `razryv_otkr.ili` (там, где он есть)


def _bez_ili(p):
    r = getattr(p, "razryv_otkr", None)
    return p if r is None or r.ili is None else dataclasses.replace(p, razryv_otkr=dataclasses.replace(r, ili=None))


def primenit_sdvig(v, put, znachenie):
    """Вариант с одним сдвинутым параметром: в обеих стратегиях (S1 и S2) либо только в названной суффиксом `@S1` / `@S2` (K40: у AC01 пороги
    S1 и S2 сдвигаются каждый свой). Короткое имя из `PUTI` — путь поля `razryv_otkr`; иначе `put` — путь поля как есть.
    K40e: `porog_dl` / `porog_kor` меняют одну сторону порога (`porog_storon`), `ves` — множитель веса, `bez_ili` — снимает блок `ili` (значение игнорируется)."""
    imya, _, sid = put.partition("@")
    if sid and sid not in SID:
        raise ValueError(f"сдвиг {put!r}: после @ — S1 или S2")
    if imya == BEZ_ILI:
        return dataclasses.replace(v, **{s: _bez_ili(getattr(v, s)) if sid in ("", s) else getattr(v, s) for s in SID})
    znach = int(znachenie) if imya in CELYE and float(znachenie).is_integer() else znachenie
    return dataclasses.replace(v, **{s: variant.primenit(getattr(v, s), {PUTI.get(imya, imya): znach}) if sid in ("", s) else getattr(v, s) for s in SID})


def _stroka_ispolneniya(vid, imya, put, znach, baz, e, r):
    row = {"variant": vid, "sdvig": imya, "parametr": put, "znachenie": znach, "bazovoe": baz, "ispolnenie": ps.ISPOLNENIYA[e]}
    for sid in SID:
        rs = getattr(r, sid)
        row.update({f"{k}_{sid}": x for k, x in rs.shest.items()})
        row[f"sdelok_{sid}"] = pokazateli.chislo_sdelok(rs.sdelki, rs.n_chlenov)
    return row


def sdvigi(vid, schitat, v, spisok, rez_baza):
    """Строки по сдвигу × исполнению: базовое значение (`baza`) из `rez_baza` и каждый сдвиг — `schitat(v_сдвинутый)`. `min4` — наименьший из четырёх
    Шарпов (S1, S2 × два исполнения) этого значения."""
    bloki = [("baza", "", float("nan"), 1, rez_baza)]
    bloki += [(imya, put, z, 0, schitat(primenit_sdvig(v, put, z))) for imya, put, z in spisok]
    out = []
    for imya, put, z, baz, rez in bloki:
        rows = [_stroka_ispolneniya(vid, imya, put, z, baz, e, rez[e]) for e in sorted(rez)]
        m4 = min(r[f"sharpe_izbytochnyj_{s}"] for r in rows for s in SID)
        out += [{**r, "min4": m4} for r in rows]
    return out


# ---------- блочный бутстрап ----------
def butstrap_sharpe(excess, total, bpy, zerno=ZERNO, n=N_BOOT, blok=BLOK):
    """Шарпы n повторов: скользящие блоки по `blok` дней (как `krug_dsr.interval`), Шарп = mean(excess)·√bpy / std(total, ddof = 1)."""
    excess, total = np.asarray(excess, float), np.asarray(total, float)
    T = len(excess)
    if T < blok + 1:
        raise ValueError(f"бутстрап: рядов {T} дней, блок {blok}")
    rng = np.random.default_rng(zerno)
    nb = -(-T // blok)
    start = rng.integers(0, T - blok + 1, (n, nb))
    idx = (start[:, :, None] + np.arange(blok)).reshape(n, -1)[:, :T]
    return excess[idx].mean(axis=1) * np.sqrt(bpy) / total[idx].std(axis=1, ddof=DDOF)


def butstrap(vid, opredelenie, rez, zerno=ZERNO, n=N_BOOT, blok=BLOK):
    """Строки бутстрапа дневного ряда портфеля: по исполнению × стратегии — точечный Шарп, SE, 2,5 % и 97,5 %, доли повторов с Шарпом > 0,
    > 0,5, > 1; строка «S1 и S2 оба» — доли, где оба Шарпа выше порога (только если ряды S1 и S2 на одних датах: тогда повторы парные)."""
    out = []
    for e in sorted(rez):
        r, sh, ind = rez[e], {}, {}
        for sid in SID:
            rs = getattr(r, sid)
            sh[sid] = butstrap_sharpe(rs.port["excess_ret"].values, rs.port["total_ret"].values, len(rs.port) / r.let, zerno, n, blok)
            ind[sid] = rs.port.index
            out.append({"variant": vid, "opredelenie": opredelenie, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid,
                        "sharpe": rs.shest["sharpe_izbytochnyj"], "se": float(sh[sid].std(ddof=1)), "p2_5": float(np.quantile(sh[sid], 0.025)),
                        "p97_5": float(np.quantile(sh[sid], 0.975)), "dolya_gt0": float((sh[sid] > 0).mean()),
                        "dolya_gt0_5": float((sh[sid] > 0.5).mean()), "dolya_gt1_0": float((sh[sid] > 1.0).mean()), "dnej": len(rs.port),
                        "povtorov": n, "blok": blok, "zerno": zerno})
        par = ind["S1"].equals(ind["S2"])
        nan = float("nan")
        out.append({"variant": vid, "opredelenie": opredelenie, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": "S1 и S2 оба", "sharpe": nan,
                    "se": nan, "p2_5": nan, "p97_5": nan,
                    "dolya_gt0": float(((sh["S1"] > 0) & (sh["S2"] > 0)).mean()) if par else nan,
                    "dolya_gt0_5": float(((sh["S1"] > 0.5) & (sh["S2"] > 0.5)).mean()) if par else nan,
                    "dolya_gt1_0": float(((sh["S1"] > 1.0) & (sh["S2"] > 1.0)).mean()) if par else nan,
                    "dnej": len(ind["S1"]), "povtorov": n, "blok": blok, "zerno": zerno})
    return out
