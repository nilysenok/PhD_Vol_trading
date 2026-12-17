"""Shared artificial fixture inputs; no historical input files."""
from datetime import date,datetime,timedelta
from hashlib import sha256
from dataclasses import replace
from pathlib import Path
import json,socket
from .clock import Barrier,Kind,Policy
from .engine import Stop,MOSCOW
from .source import packet,Queue,Manifest
from .provider import Provider
from .sessions import Sessions
HERE=Path(__file__).resolve().parent
NAMES=('IRAO',)+tuple(f'ARTIFICIAL_{i}' for i in range(16))
UNIVERSE=sha256(json.dumps(NAMES,separators=(',',':')).encode()).hexdigest()
SNAPSHOT='a'*64

def make(rows,policy=Policy.DATED):
    manifest=Manifest(NAMES,SNAPSHOT,policy,{(p.receipt.day,p.receipt.name):p.receipt.body_sha256 for p in rows})
    return Provider('full',NAMES,UNIVERSE,manifest,date(2014,1,1)),Queue(rows)

def stop(fn):
    try:fn()
    except (Stop,ValueError):return
    raise AssertionError('required typed rejection absent')

def seal_all(provider,requests):
    for r in requests:provider.engine.seal(r,2.,dict(feature='1'*64,state='2'*64,source='3'*64,parameter='4'*64),False)

