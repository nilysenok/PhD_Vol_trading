"""Л76: append24 и отдельная selection43 orig17-calendar, G43A/B/C.
Only bounded development. Common data-only raw TR17/range overlap/latest close-high age.
Legacy fields, execution and accounting stay unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd42 as C42  # noqa: E402
import cel_doc43 as DOC43  # noqa: E402
import cel_grid43 as G43  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run43 as R43  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C42.TOL, C42.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1

def measure_control(path=None):
    import hashlib
    import cel_select43 as PICK
    path=Path(path) if path is not None else R.CEL/G43.S4X/'daily.parquet'
    w=R.load_series(path)[0]
    value=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
    return {'name':G43.S4X,'wr_orig':value,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'definition':'legacy mean17, inactive ticker0','version':PICK.VERSION}

def check_selection43(df):
    import pandas as pd
    import numpy as np
    import cel_select43 as PICK
    if not R43.SELECTION43.exists(): return ['selection43.csv missing']
    got=pd.read_csv(R43.SELECTION43,keep_default_na=False)
    if list(got.name)!=list(df.name): return ['selection43 names/order']
    values={};duplicates=[]
    reference=R.load_series(R.CEL/G43.S4X/'daily.parquet')[0]
    for n in df.name:
        w=R.load_series(R.CEL/n/'daily.parquet')[0]
        values[n]=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
        if all(np.array_equal(getattr(w,k),getattr(reference,k)) for k in ('P','G','C')): duplicates.append(n)
    control=measure_control()
    stored=json.loads((R.CEL/'control43.json').read_text())
    if stored!=control: return ['control43 changed or not measured exactly']
    expected=PICK.selection43(df,control['wr_orig'],values,duplicates)
    if set(expected.columns)!=set(got.columns): return ['selection43 schema']
    bad=[]
    for col in expected:
        if expected[col].dtype.kind in 'fiu':
            if not np.allclose(expected[col].astype(float),got[col].astype(float),rtol=0,atol=1e-12): bad.append('selection43 '+col)
        elif list(expected[col].astype(str))!=list(got[col].astype(str)): bad.append('selection43 '+col)
    return bad

def validate_rows(df, previous):
    import numpy as np
    pts=G43.krug43()
    if len(df)!=24 or list(df['name'])!=[p.name for p in pts] or not df['name'].is_unique:
        raise ValueError('round43 names/count/order')
    if set(df['name'])&set(previous['name']): raise ValueError('round43 duplicate')
    if list(df['num'])!=list(range(len(previous)+1,len(previous)+25)): raise ValueError('round43 numbers')
    if not set(R9.COLS9)<=set(df): raise ValueError('round43 schema')
    for col in ('sharpe','ret_k','wr_t','mera_k','K_k','dd_port','sharpe_h1','sharpe_h2'):
        if not np.isfinite(df[col]).all(): raise ValueError('round43 nonfinite '+col)
    if list(df['fam'])!=[p.fam for p in pts] or (df['krug']!=43).any(): raise ValueError('round43 metadata')
    want=R43.add_k43(df,previous)
    for col in ('K','K_t'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round43 '+col)
    want=R9.add_kal9(want,previous)
    for col in ('ret_k','tpy_k','mera_k','K_k'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round43 '+col)
    bad=check_reestr43(previous,df,stats=False)
    if bad: raise ValueError('; '.join(bad))

def append43(df,path,snapshot):
    import fcntl
    import pandas as pd
    path=Path(path)
    with path.open('r+b') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if handle.read()!=snapshot: raise ValueError('registry changed since snapshot')
        previous=pd.read_csv(path)
        validate_rows(df,previous)
        if not snapshot.endswith(b'\n'): raise ValueError('registry newline')
        payload=df[R9.COLS9].to_csv(header=False,index=False,float_format='%.10g').encode()
        handle.seek(0,2)
        handle.write(payload)

def verify_control(bundle):
    import numpy as np
    import cel_grid38 as G38
    from dataclasses import replace
    for n in (G43.S4X,G43.S4X[:-3]):
        pt=G38.all_by_name38()[n]
        probe=G43.P43(**{**{f.name:getattr(pt,f.name) for f in __import__('dataclasses').fields(__import__('cel_grid42').P42) if hasattr(pt,f.name)},'wp_win':0,'wp_level_pct':0,'quality_kind':''})
        got=R13.wides13(bundle,probe)
        saved=R.load_series(R.CEL/n/'daily.parquet')
        for a,b in zip(got,saved):
            ix=np.searchsorted(a.dates,b.dates)
            if not np.array_equal(a.dates[ix],b.dates) or a.scale!=b.scale: raise ValueError('control dates/scale')
            for key in ('P','G','C','E','M'):
                av,bv=getattr(a,key),getattr(b,key)
                if av is None or bv is None:
                    if av is not None or bv is not None: raise ValueError('control '+key)
                elif not np.array_equal(av[ix],bv,equal_nan=True): raise ValueError('control '+key)


def cmd_run43():
    snapshot = R.REESTR.read_bytes()
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d43 = R43.split43(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 42).any():
        raise SystemExit("--run krug43: нужен реестр кругов 1–42 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d43):
        raise SystemExit(f"{R.REESTR}: круг 43 уже записан ({len(d43)} точек); реестр только дополняется")
    if set(df0['name']) & {p.name for p in G43.krug43()}:
        raise SystemExit('round43 name collision; no writes')
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    __import__("cel_ref43").prepare_reference(bundle, rate)
    control=measure_control()
    verify_control(bundle)
    df43, stats, selection = R43.run_krug43(bundle, rate, d_prev, control['wr_orig'])
    append43(df43, R.REESTR, snapshot)
    (R.CEL/'control43.json').write_text(json.dumps(control,indent=2))
    R43.SELECTION43.write_text(selection.to_csv(index=False,float_format='%.17g'))
    R43.VOL43.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series43(bundle, df)
    DOC43.DOC43.write_text(DOC43.build(df), encoding="utf-8")
    named, none, dropped = DOC43.PICK.select43(selection)
    print(f"посчитано {len(df43)} строк круга 43; допущено {int(df43['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G43.all_by_name43(), set(df.loc[df.krug==43,"name"])

    def ensure(n):
        p = (R.CEL/n/"daily.parquet")
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series43(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, _, _ = DOC43.PICK.select43(__import__("pandas").read_csv(R43.SELECTION43))
    dropped=[]
    by = df.set_index("name", drop=False)
    for n in [p.name for p in G43.krug43()]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr43(d_prev, d43, stats=True):
    """Круг 43: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 43, стратегия."""
    pts = G43.krug43()
    if list(d43["name"]) != [p.name for p in pts] or list(d43["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d43) + 1)):
        return ["реестр круга 43: имена или номера не равны сетке круга 43"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d43["name"], d43[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G43.neighbours_names(n)]) / (1 + len(G43.neighbours_names(n))) for n in d43["name"]}
        if max(abs(d43[col] - d43["name"].map(k))) > TOL:
            bad.append(f"реестр круга 43: {col} не совпадает с пересчётом по соседям")
    if max(abs(d43["mera"] - d43[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 43: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d43["mera_t"] - d43[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 43: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d43["lag_wr_t"] - d43.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 43: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d43["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d43.itertuples()]:
        bad.append("реестр круга 43: допуск не совпадает с пересчётом")
    if [list(d43[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 43: семейство, база, веса или стратегия не совпадают с сеткой")
    if d43["dd_port"].isna().any() or (d43["krug"] != 43).any():
        bad.append("реестр круга 43: dd_port не задан или круг не 43")
    return bad + (check_stats43(pts) if stats else [])


def check_stats43(pts):
    """`cel/vol_krug43.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `eqK` — доля выключенных сессий по годам в [0; 1],
    число сессий и переключений; у `xuK` — бумаго-дни, пропуски, бумаго-дни с местом и пропуски при месте (0 ≤ пропуски при месте ≤ пропуски, бумаго-дни с местом ≤ бумаго-дни); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = json.loads(R43.VOL43.read_text()) if R43.VOL43.exists() else {}
    bad = [f"cel/vol_krug43.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug43.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug43.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug43.json: {p.name}: нет статистики выключенных сессий (доли по годам в [0; 1], сессий, переключений)" for p in pts
            if p.eq and p.name in st and not (st[p.name].get("eq_n", 0) > 0 and st[p.name].get("eq_sw", -1) >= 0 and st[p.name].get("eq_off") and all(0 <= v <= 1 for v in st[p.name]["eq_off"].values()))]
    bad += [f"cel/vol_krug43.json: {p.name}: нет статистики пропусков (бумаго-дни, пропуски, места, пропуски при месте)" for p in pts
            if p.xu and p.name in st and not (st[p.name].get("xu_days", 0) > 0 and 0 <= st[p.name].get("xu_hit", -1) <= st[p.name].get("xu_trig", -1) and 0 < st[p.name].get("xu_pos", 0) <= st[p.name]["xu_days"])]
    bad += [f"cel/vol_krug43.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc43(df):
    if not DOC43.DOC43.exists():
        return ["CEL_KRUG43.md нет"]
    return [] if DOC43.DOC43.read_text(encoding="utf-8") == DOC43.build(df) else ["CEL_KRUG43.md не совпадает с пересборкой из реестра"]


def doc43_all():
    """`--doc`: документ круга 43 из полного реестра (None — круг 43 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 43).any():
        return None
    text = DOC43.build(df)
    DOC43.DOC43.write_text(text, encoding="utf-8")
    return "CEL_KRUG43.md пересобран"


def check43(df_all=None):
    """Все проверки круга 43 для `--check` (реестр и документ); нет строк круга 43 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d43 = R43.split43(df_all)
    if not len(d43):
        return []
    bad = check_reestr43(d_prev, d43)
    return bad + (check_selection43(d43) + check_doc43(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–43 (реестр, документ) для `--check`."""
    return C42.check_late() + check43()


def doc_late():
    """Пересборка документов кругов 9–43 для `--doc`: сообщения о том, что пересобрано."""
    return C42.doc_late() + [m for m in (doc43_all(),) if m]



