"""Independent exact-Friday CSV parser; instantiated only after source guard."""
from pathlib import Path
from hashlib import sha256
import csv,io,json,datetime as dt
import numpy as np
BASE=Path(__file__).resolve().parents[1]

def gate():
    # This gate imports arithmetic/metadata guard only; no model/history reader.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
    from models_v2.gl3v.gibrid.input837 import guard
    record=guard()
    assert record['source_model_admission'] is True and record['predictor_admission'] is False
    return record

class Source:
    def __init__(self):
        rows=json.loads((BASE/'source_nfci_pit/public_early520/manifest.json').read_text())
        self.rows={(r['series'],dt.date.fromisoformat(r['vintage_date'])):r for r in rows}
        self.cache={}
    def row(self,series,friday):
        key=series,friday
        if key not in self.cache:
            record=self.rows[key];assert record['passed'] is True
            body=(BASE/'source_nfci_pit/weekly/bodies'/record['file']).read_bytes()
            assert sha256(body).hexdigest()==record['sha256']
            lines=list(csv.reader(io.StringIO(body.decode('utf-8-sig'))))
            assert lines[0]==['observation_date',series+'_'+friday.strftime('%Y%m%d')]
            observations=[(dt.date.fromisoformat(d),None if value in ('','.') else float(value)) for d,value in lines[1:]]
            assert len({d for d,_ in observations})==len(observations)
            last,value=max(observations) if observations else (None,None)
            assert all(d.weekday()==4 and record['cosd']<=d.isoformat()<=record['coed'] for d,_ in observations)
            assert value is None or np.isfinite(value)
            self.cache[key]=last,value,record['sha256']
        return self.cache[key]
    def fields(self,origins):
        n=len(origins)
        out=dict(source_known=np.zeros(n,bool),source_value=np.full((n,2),np.nan),
          source_vintage=np.full(n,np.datetime64('NaT'),dtype='datetime64[D]'),
          source_earliest_origin=np.full(n,np.datetime64('NaT'),dtype='datetime64[D]'),
          source_observation=np.full((n,2),np.datetime64('NaT'),dtype='datetime64[D]'),
          source_body_sha=np.full((n,2),'',dtype='U64'),source_observation_age=np.full((n,2),-1,int),
          source_vintage_age=np.full(n,-1,int),q=np.full((n,2),np.nan),c=np.full((n,3),np.nan))
        for k,day in enumerate(origins):
            origin=dt.date.fromisoformat(str(day));last_allowed=origin-dt.timedelta(days=2)
            friday=last_allowed-dt.timedelta(days=(last_allowed.weekday()-4)%7)
            out['source_vintage'][k]=friday;out['source_earliest_origin'][k]=friday+dt.timedelta(days=2)
            out['source_vintage_age'][k]=(origin-friday).days
            for j,series in enumerate(('NFCI','ANFCI')):
                observed,value,digest=self.row(series,friday);out['source_body_sha'][k,j]=digest
                if observed is not None:
                    out['source_observation'][k,j]=observed;out['source_observation_age'][k,j]=(origin-observed).days
                if value is not None:out['source_value'][k,j]=value
            if np.isfinite(out['source_value'][k]).all():
                out['source_known'][k]=True;out['q'][k]=np.tanh(out['source_value'][k])
                out['c'][k]=[np.tanh(max(out['source_observation_age'][k])/7),
                    np.tanh(out['source_vintage_age'][k]/7),(origin-dt.date(2014,1,1)).days/(5*365.25)]
        return out
    def q0(self):
        friday=np.array([dt.date(2014,1,3)+dt.timedelta(days=7*k) for k in range(52)],dtype='datetime64[D]')
        data=self.fields(friday+np.timedelta64(2,'D'))
        return np.nanmedian(np.tanh(data['source_value']),axis=0),dict(q0_fridays=friday,**data)
