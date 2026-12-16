"""Artificial source records, never a reconstructed historical market course."""
from datetime import date,timedelta
from threading import Lock,Barrier
from .contract import url

def rows(n=2):
    out=[]
    for i in range(n):
        d=date(2001,1,1)+timedelta(days=i)
        for s in ('VIXCLS','VXVCLS'):
            out.append(dict(origin=str(d+timedelta(days=2)),series=s,vintage=str(d),
                cosd=str(d-timedelta(days=21)),coed=str(d),action='PROPOSED_NEW_REQUEST',
                reuse_sha256='',reuse_body=''))
    return out

def response(row,value='11',header=None):
    h=header or row['series']+'_'+row['vintage'].replace('-','')
    body=f'observation_date,{h}\n{row["vintage"]},{value}\n'.encode()
    return dict(requested_url=url(row),final_url=url(row),status=200,
        headers={'Content-Type':'application/csv','Set-Cookie':'SYNTHETIC_DO_NOT_PUBLISH','sEt-CoOkIe2':'SYNTHETIC_SECOND_COOKIE'},body=body,
        error=None,started_utc='2001-01-01T00:00:00+00:00',received_utc='2001-01-01T00:00:01+00:00')

class FakeTransport:
    def __init__(self,modify=None,barrier=False,stop=None):
        self.calls=[];self.modify=modify;self.lock=Lock();self.active=0;self.maximum=0
        self.barrier=Barrier(2) if barrier else None;self.stop=stop
    def __call__(self,row):
        with self.lock:
            self.calls.append((row['series'],row['vintage']));self.active+=1
            self.maximum=max(self.maximum,self.active)
        if self.barrier:self.barrier.wait(timeout=2)
        if self.stop:self.stop.set()
        out=response(row)
        if self.modify:out=self.modify(row,out)
        with self.lock:self.active-=1
        return out
