"""R18 immutable panel, scope and output names; no IO."""
from datetime import date
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
ESTIMATES=('R','J','E','L')
RULES=tuple(menu+'_'+key for menu in ('S','C') for key in ESTIMATES)
COMPARISONS=(('J','R'),('J','E'),('J','L'),('E','R'),('L','R'),('E','L'))
ENDS={'E2016':'2016-12-31','E2018':'2018-12-31'}


def quarter(s):
    value=date.fromisoformat(s)
    return value.year,(value.month-1)//3+1


def bounds(block):
    y=int(block[:4])
    if len(block)==4:return f'{y}-01-01',f'{y+1}-01-01'
    q=int(block[-1]);return f'{y}-{3*q-2:02d}-01',f'{y+1}-01-01' if q==4 else f'{y}-{3*q+1:02d}-01'


def all_blocks(branch):
    year=int(branch[1:]);return [f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
