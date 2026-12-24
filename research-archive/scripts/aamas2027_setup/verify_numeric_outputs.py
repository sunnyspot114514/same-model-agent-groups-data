"""Compare reproduced JSON/CSV numerically and TeX as normalized text."""
import argparse
import csv
import json
import math
from pathlib import Path


def atom(value):
    if not isinstance(value,str): return value
    try: return json.loads(value)
    except (ValueError,TypeError): pass
    try: return float(value)
    except ValueError: return value.replace('\r\n','\n')


def equal(a,b,path='',tol=1e-9):
    if isinstance(a,bool) or isinstance(b,bool):
        assert isinstance(a,bool) and isinstance(b,bool) and a==b, 'Boolean mismatch: '+path
    elif isinstance(a,dict) and isinstance(b,dict):
        assert a.keys()==b.keys(), 'Different keys: '+path
        for k in a: equal(a[k],b[k],path+'/'+str(k),tol)
    elif isinstance(a,list) and isinstance(b,list):
        assert len(a)==len(b), 'Different lengths: '+path
        for i,(x,y) in enumerate(zip(a,b)): equal(x,y,path+'/'+str(i),tol)
    elif isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
        assert (math.isnan(a) and math.isnan(b)) or math.isclose(a,b,rel_tol=tol,abs_tol=tol), f'Numeric difference at {path}: {a} / {b}'
    else:
        assert a==b, f'Difference at {path}: {a!r} / {b!r}'


def load(path):
    text=path.read_text(encoding='utf-8-sig')
    if path.suffix=='.json': return json.loads(text)
    if path.suffix=='.csv': return [{k:atom(v) for k,v in r.items()} for r in csv.DictReader(text.splitlines())]
    return text.replace('\r\n','\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('expected',type=Path);p.add_argument('actual',type=Path)
    p.add_argument('--tolerance',type=float,default=1e-9)
    p.add_argument('--names',nargs='*')
    a=p.parse_args()
    names=a.names or sorted(x.name for x in a.expected.iterdir() if x.suffix in {'.json','.csv','.tex'})
    for name in names:
        equal(load(a.expected/name),load(a.actual/name),name,a.tolerance)
    print(json.dumps({'verified_files':names,'absolute_and_relative_tolerance':a.tolerance,'passed':True},indent=2))


if __name__=='__main__': main()
