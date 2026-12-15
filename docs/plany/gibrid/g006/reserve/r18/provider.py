"""Historical adapter is inert until separate explicit owner authorization."""
import csv,gzip,json,math
from constants import NAMES,bounds,all_blocks
from composition import Axis
from artifacts import sha
import reader


class Historical:
    def __init__(self,lock):self.lock=lock;self.cache={}

    def verify(self,branch):
        reader.require(branch)
        if reader.verify_normalized(branch,self.lock)!=17:raise ValueError('A558 early source mismatch')
        self.cache[branch]=reader.load_prices(branch,self.lock)
        dates=reader.source(branch,dates_only=True)
        self.days=sorted(dates.date.dt.strftime('%Y-%m-%d').unique())
        if set(self.cache[branch])!=set(all_blocks(branch)):raise ValueError('canonical source vintages')

    def verify_targets(self,branch):
        if reader.verify_normalized(branch,self.lock)!=17:raise ValueError('target source integrity')

    def prices(self,branch,block):
        start,stop=bounds(block);dates=[s for s in self.days if start<=s<stop]
        matrices=self.cache[branch][block]
        if any(a.shape!=(len(dates),17) for a in matrices.values()):raise ValueError('source date/column shape')
        return dates,matrices

    def axis(self,branch,before):
        frame=reader.source(branch,before=before)
        return Axis(dict(ticker=r.ticker,date=r.date.strftime('%Y-%m-%d'),rv=float(r.rv),jump=float(r.jump))
                    for r in frame.itertuples())

    def replay(self,predicted,out):
        reader.require('E2016')
        with gzip.open(out/'FORECAST_SEAL.json.gz','rt') as f:own_seal=json.load(f)
        if any(sha(out/name)!=value for name,value in own_seal.items()):raise ValueError('own replay before freeze')
        spec=self.lock['R17_replay'];old_seal=reader.DOCS/spec['seal_path']
        if reader.file_sha(old_seal)!=spec['seal_sha256']:raise ValueError('old published seal SHA')
        with gzip.open(old_seal,'rt') as f:sealed=json.load(f)
        old_path=reader.DOCS/spec['forecast_path']
        if sealed['forecasts.csv.gz']!=spec['forecast_sha256'] or reader.file_sha(old_path)!=spec['forecast_sha256']:
            raise ValueError('R17 replay input changed')
        own={(r['branch'],r['block'],str(r['h']),r['ticker'],r['s']):r for r in predicted}
        seen=set();count=0
        with gzip.open(old_path,'rt',newline='') as f:
            for old in csv.DictReader(f):
                key=tuple(old[k] for k in ('branch','block','h','ticker','s'))
                if key in seen or key not in own:raise ValueError('R17 replay key')
                seen.add(key);current=own[key]
                for new,prior in (('mu_R','mu1'),('S_R','S1'),('C_R','C1')):
                    a,b=current[new],float(old[prior])
                    if not math.isfinite(a) or abs(a-b)>1e-14+1e-10*abs(b):raise ArithmeticError('R17 numerical replay')
                for flag in ('ready_T','ready_meta'):
                    if str(current[flag])!=old[flag]:raise ArithmeticError('R17 readiness replay')
                if current['codeS_R']!=old['codeS1']:raise ArithmeticError('R17 decision boundary changed')
                count+=1
        if len(seen)!=len(own):raise ValueError('incomplete R17 replay')
        return dict(status='PASS',rows=count,source_sha256=spec['forecast_sha256'])
