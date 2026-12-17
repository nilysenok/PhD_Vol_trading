"""Pure24-rule masked M17 and exact qualification fixtures; no readers."""
import numpy as np
import pandas as pd
import ast
from pathlib import Path
from models_v2.gl3v.gibrid import options_quality_math841 as m


def run():
    folder=Path(m.__file__).parent
    previous=(folder/'a1_quality_math840.py').read_text().replace("forecasts['S840']","forecasts['S841']")
    previous=previous.replace('q.S840','q.S841').replace('a.S840','a.S841').replace("rule='S840'","rule='S841'")
    previous=previous.replace("len(rows['ledger']) != 20","len(rows['ledger']) != 24").replace('A1_QUALITY','OPTIONS841_QUALITY').replace('LEDGER20','LEDGER24')
    functions=lambda text:[ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)]
    assert functions(previous)==functions(Path(m.__file__).read_text())
    names = np.array([f'N{i}' for i in range(17)])
    s = np.arange(np.datetime64('2015-01-05'), np.datetime64('2015-01-09'))
    y = .2+np.arange(68).reshape(4, 17)/40.
    y[0, 0] = np.nan; y[1, 2] = 0.
    f = {r: np.full(y.shape, 1.+i/100.) for i, r in enumerate(m.RULES)}
    rows, days, _ = m.score(names, s, True, y, f, np.zeros_like(y, dtype=int))
    assert len(rows['ledger']) == 24 and len(days) == 22*4
    ok, n = y > 0, (y > 0).sum(axis=0)
    for row in rows['ledger']:
        ratio = np.divide(y, f[row['rule']], out=np.ones_like(y), where=ok)
        q = ratio-np.log(ratio)-1
        e = np.where(ok, y-f[row['rule']], 0.)
        np.testing.assert_allclose(row['loss'], (q.sum(0)/n).mean(), atol=1e-14, rtol=0.)
        np.testing.assert_allclose(row['rmse'], np.sqrt((e*e).sum(0)/n).mean(), atol=1e-14, rtol=0.)
        np.testing.assert_allclose(row['mae'], (abs(e).sum(0)/n).mean(), atol=1e-14, rtol=0.)
        assert row['n'] == ok.sum() and row['zeros'] == 1
    assert abs(rows['ledger'][0]['loss']-((y>0)*(np.divide(y, f['B'], out=np.ones_like(y), where=ok)-np.log(np.divide(y, f['B'], out=np.ones_like(y), where=ok))-1)).sum()/ok.sum()) > 1e-6
    base = rows['ledger'][0]['loss']
    for row in rows['ledger']:
        for axis in ('ticker', 'month', 't'):
            total = sum(g['dq'] for g in rows['groups'] if g['rule'] == row['rule'] and g['axis'] == axis)
            np.testing.assert_allclose(total, row['loss']-base, atol=1e-14, rtol=0.)
    all_ledger, all_groups, supports = [], [], []
    for tag, year in (('full', 2016), ('T2019', 2018)):
        blocks = [f'{z}Q{q}' for z in range(2015, year) for q in (1, 2, 3, 4)]+[str(year)]
        for h in (1, 5, 22):
            for k, block in enumerate(blocks):
                ff = {r: np.full((4, 17), 1.5) for r in m.RULES}; ff['S841'][:] = 1.
                local, _, _ = m.score(names, s, 'Q' not in block, np.ones((4, 17)), ff, np.zeros((4, 17), int))
                context = dict(branch=tag, h=h, block=block)
                all_ledger.extend(dict(**context, **r) for r in local['ledger'])
                all_groups.extend(dict(**context, **r) for r in local['groups'])
                supports.append(dict(**context, active=k >= (1 if tag == 'full' else 3)))
    ledger, groups, support = map(pd.DataFrame, (all_ledger, all_groups, supports))
    out = m.decisions(ledger, groups, support)
    assert len(ledger) == 1296 and len(out) == 6 and out.passed.eq(1).all()
    bad = support.copy(); bad.loc[(bad.branch == 'full') & (bad.block == '2015Q2'), 'active'] = False
    assert m.decisions(ledger, groups, bad).query("branch=='full'").passed.eq(0).all()
    broken = ledger.copy()
    take = (broken.branch == 'full') & (broken.block == '2015Q2') & (broken.rule == 'S841')
    broken.loc[take, 'rmse'] = 1.
    assert m.decisions(broken, groups, support).query("branch=='full'").passed.eq(0).all()
    bad_mae=ledger.copy()
    bad_mae.loc[take,'mae']=1.
    assert m.decisions(bad_mae,groups,support).query("branch=='full'").passed.eq(0).all()
    gap = groups.copy()
    for ticker in names[:8]:
        gap.loc[(gap.axis == 'ticker') & (gap.key == ticker) & (gap.rule == 'XP'), 'dq'] = -1.
    for ticker in names[9:]:
        gap.loc[(gap.axis == 'ticker') & (gap.key == ticker) & (gap.rule == 'L_J'), 'dq'] = -1.
    assert m.decisions(ledger, gap, support).passed.eq(0).all()
    strong=ledger.copy()
    strong.loc[strong.rule=='S840','loss']=-1.
    assert m.decisions(strong,groups,support).passed.eq(0).all()
    print('PASS:24rules/1296ledger/6decisions, maskedmacroM17, additivegroups,3of4/9of12,breadthintersection,RMSE; actualreads0')


if __name__ == '__main__':
    run()
