"""Reconcile cancellations and the power of the matched random ordering."""
from mixed import a, BASE, HALVES, HERE, assess, csv, sys
import numpy as np


def audit():
    dates = a.read_dates()
    folder = BASE/'87/01'
    dec,files = assess(87,'01')
    for key,text in files.items():
        name = HERE/key
        if key.endswith('.md'):
            text = text.replace('87 · '+dec,'87 · INSUFFICIENT по сопоставлению с плацебо',1)
            text = text.replace('mixed.py 87 01','placebo87.py').replace('Идея | Исход |','Идея | По общей книге |')
        if '--publish' in sys.argv and not name.exists():
            name.write_text(text)
        a.require(name.read_text().startswith(text),name)
    with np.load(folder/'K1.npz') as z:
        rights,gross,fee = z['rights'],z['gross'],z['fee']
    print('| Вариант | Пар | Отмен | Месяцы / бумаги против X2 | К X2 по частям | Валовой к К1 | Сэкономлено комиссий |')
    print('|---|---|---|---|---|---|---|')
    for k in 'ABC':
        with np.load(folder/(k+'.npz')) as z,np.load(folder/(k+'2.npz')) as x:
            counts = (z['ranking']<0).sum(1)
            for item in (z,x):
                difference = (rights!=item['rights']).sum(1)
                first = np.r_[True,np.diff(dates.astype('datetime64[M]').astype(int))>0]
                np.testing.assert_array_equal(difference[-len(dates):][first],2*counts[-len(dates):][first])
            d = (z['main_G']-z['main_C']-x['main_G']+x['main_C'])[-len(dates):]
            touched = ((np.abs(d)>1e-12)|(np.abs(z['main_P']-x['main_P'])[-len(dates):]>1e-12)|
                       (np.abs(z['main_C']-x['main_C'])[-len(dates):]>1e-12))
            coverage = []
            delta = []
            for part in a.rubrics(dates).values():
                months = np.unique(dates[part&touched.any(1)].astype('datetime64[M]'))
                coverage.append((len(months),touched[part].any(0).sum()))
                delta.append(a.PP*d[part].sum())
            a.require(any(m<12 or s<3 for m,s in coverage[1:]),'review potential advance')
            print('|',k,'|',np.count_nonzero(z['ranking']),'|',counts.sum(),'|',
                  ' и '.join(f'{m}/{s}' for m,s in coverage[1:]),'|',
                  ' / '.join(f'{v:+.3f}' for v in delta[1:]),'|',
                  f"{100*(z['gross']-gross).sum():+.3f} | {100*(fee-z['fee']).sum():+.3f} |")
    if '--register' in sys.argv:
        rows = HERE/'RESULTS.csv'
        a.require(len(list(csv.DictReader(rows.open())))==17,'order')
        row = [18,a.digest(HERE/'PLAN.csv'),'INSUFFICIENT']
        for field in ('REPORT87.md','VERIFY87.md'):
            row.extend([field,a.digest(HERE/field)])
        with rows.open('a') as f:
            csv.writer(f,lineterminator='\n').writerow(row)


if __name__=='__main__':
    audit()
