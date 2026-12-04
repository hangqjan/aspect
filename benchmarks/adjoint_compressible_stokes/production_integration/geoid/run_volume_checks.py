#!/usr/bin/env python3
"""Exercise the compositor with both topography branches disabled."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aspect',type=Path,required=True)
    p.add_argument('--plugin',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    spec=importlib.util.spec_from_file_location('prototype_runs',HERE.parents[1]/'instantaneous_prototype/run.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    runs=module.Runs(args)
    base=runs.run('volume-base',objective='volume geoid')
    rows=[]
    for direction in ('rho','mixed'):
        steps=[.02,.01,.005]
        positive=[runs.run('volume-plus',objective='volume geoid',control=direction,epsilon=h) for h in steps]
        negative=runs.run('volume-minus',objective='volume geoid',control=direction,epsilon=-steps[-1])
        fd=(positive[-1]['objective']-negative['objective'])/(2*steps[-1])
        remainder=[abs(x['objective']-base['objective']-h*base[direction]) for x,h in zip(positive,steps)]
        orders=[math.log2(remainder[i]/remainder[i+1]) for i in (0,1)]
        error=abs(fd-base[direction])
        passed=error<1e-10+1e-5*abs(base[direction]) and min(orders)>1.8
        rows.append(dict(direction=direction,gradient=base[direction],fd=fd,error=error,remainders=remainder,orders=orders,passed=passed))
    eta=runs.run('volume-eta',objective='volume geoid',control='eta',epsilon=.02)
    eta_error=abs(eta['objective']-base['objective'])
    assert base['eta']==0 and eta_error==0
    assert all(x['passed'] for x in rows)
    summary=dict(base=base,rows=rows,eta_objective_difference=eta_error,checks_passed=True)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
