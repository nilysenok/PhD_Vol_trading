"""Generate executable rights from the rolling prefix, preserving both independent contracts."""
from importlib import import_module

import pandas as pd

from candidate.pack import BASE
from candidate.projection import build
from candidate.path import clock, evening, evaluate
from candidate.session import collect
from candidate.liquidity import rows, audit
from capital05_money import WEIGHT,NIGHT
from r05_adapter import require
from wave05_store import REF


class Engine:
    def __init__(self,views,role):
        self.role = role
        self.market = views[0]
        self.panel = build(views,role)
        self.openings = clock(self.market)
        self.ref = self.daily = None

    def compute(self,name):
        if name==BASE:
            require(self.ref is None,'reference already built')
            mod = import_module('c118_'+('independent_' if self.role=='independent' else '')+'pipeline')
            full = mod.central_result(self.market,REF,years=range(2015,2022),offset=0)
            view = full['views']['primary']
            self.ref = view['tables']
            self.nights = evening(self.ref['events'])
            return self.ref,mod.score_result(full,'S5')['primary'],view['metadata']
        require(self.ref is not None,'missing REF')
        if name=='E_REF':
            require(self.daily is None,'duplicate plans')
            self.daily,self.plans,self.counts = collect(self.panel,2)
        require(self.daily is not None,'missing plans')
        tables,score = evaluate(self.market,self.role,name,self.daily,self.nights,self.openings)
        tables['cash'] = rows(tables['trades'])
        balance = audit(tables['trades'],tables['cash'])
        if name in self.plans:
            tables['opportunity'] = self.plans[name]
        if name=='E_REF':
            tables['units'] = pd.DataFrame.from_dict(self.counts,orient='index').rename_axis('ticker').reset_index()
            for k in NIGHT:
                tables[k] = self.ref[k].copy()
            tables['ledger'][['old_x','x','delta_x','fee']] *= WEIGHT
        return tables,score,dict(book=name,lag=2,weight='2000/2001',cash=balance)
