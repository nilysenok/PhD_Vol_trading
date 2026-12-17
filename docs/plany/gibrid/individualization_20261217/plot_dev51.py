"""Standalone descriptive figure from released DEV51 CSV; no new model/data."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE=Path(__file__).resolve().parent
rows=list(csv.DictReader((HERE/'DEV51_841.csv').open()))
names=sorted({r['name'] for r in rows});horizons=(1,5,22)
lookup={(r['name'],int(r['h'])):r for r in rows}
assert len(names)==17 and len(rows)==len(lookup)==51
contrasts=(('ALJ','A против L_J'),('LA','L против A: переоценка'),
           ('SL','S против L: переоценка'),('SK','S против K: те же коэффициенты'))
fig,axes=plt.subplots(2,4,figsize=(16,10),layout='constrained')
for j,(key,label) in enumerate(contrasts):
    values={year:np.array([[float(lookup[name,h][f'{key}_name_QLIKE_gain_{year}'])
                           for h in horizons] for name in names]) for year in (2016,2018)}
    span=max(float(np.abs(v).max()) for v in values.values())
    assert np.isfinite(span) and span>0
    for k,(year,v) in enumerate(values.items()):
        ax=axes[k,j];plot=ax.imshow(v,cmap='RdBu',norm=TwoSlopeNorm(0,-span,span),aspect='auto')
        ax.set_xticks(range(3),[f'h{h}' for h in horizons]);ax.set_yticks(range(17),names)
        ax.tick_params(labelsize=8);ax.set_title(f'{year}: {label}',fontsize=10)
        for (i,c),value in np.ndenumerate(v):
            ax.text(c,i,f'{value:+.2g}',ha='center',va='center',fontsize=7,
                    color='white' if abs(value)>.58*span else 'black')
    bar=fig.colorbar(plot,ax=axes[:,j],fraction=.035,pad=.02)
    bar.ax.tick_params(labelsize=7)
fig.suptitle('51 задача: выигрыш QLIKE по каждой бумаге и горизонту\n'
             'Синий — улучшение, красный — ухудшение; по каждому контрасту одна шкала для двух лет',fontsize=13)
fig.supxlabel('DEV2016/2018; gain = loss(control) − loss(candidate) для отдельной бумаги. '
              'L_J — исследовательская queue819, не закрытый HAR-J. Не причинная оценка pooling.',fontsize=9)
for extension in ('png','svg'):
    fig.savefig(HERE/f'DEV51_841.{extension}',dpi=160)
plt.close(fig)
print('Saved descriptive DEV51 PNG/SVG from existing51-row audit only')
