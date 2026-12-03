#!/usr/bin/env python3
"""Bounded initial shell audit; not the complete M3c acceptance gate."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',choices=['debug','release'],required=True)
    parser.add_argument('--prototype',choices=['native','gradient','q6'],default='native')
    parser.add_argument('--tolerance',choices=['1e-12','1e-10'],default='1e-12')
    parser.add_argument('--cbf-audit',action='store_true')
    parser.add_argument('--extended',action='store_true')
    args=parser.parse_args()
    runtime=Path('/tmp/aspect-conservative-m3c')
    variant='' if args.prototype=='native' else '-'+args.prototype
    if args.tolerance!='1e-12':variant+='-tol'+args.tolerance
    if args.cbf_audit:variant+='-cbf'
    if args.extended:variant+='-extended'
    summary_file=runtime/f'density-summary-{args.build}{variant}.json'
    summary_file.unlink(missing_ok=True)
    plugin=runtime/f'plugin-{args.build}'/f'libconservative_geoid_audit.{args.build}.so'
    binary=ROOT/('build-no-unity' if args.build=='debug' else 'build-adjoint-release')/'aspect'
    rows=[]
    fields=[]
    for ranks in (1,2):
        for gauge in ('surface','volume'):
            suffix='' if args.prototype=='native' else '-'+args.prototype
            if args.tolerance!='1e-12':suffix+='-tol'+args.tolerance
            if args.cbf_audit:suffix+='-cbf'
            if args.extended:suffix+='-extended'
            name=f'{args.build}-density{suffix}-r1-np{ranks}-{gauge}'
            folder=runtime/name;folder.mkdir(parents=True,exist_ok=True)
            prm=f'set Dimension = 3\nset Additional shared libraries = {plugin}\nset Output directory = {folder}/\n'+(HERE/'base.prm').read_text().replace('set Pressure normalization = surface',f'set Pressure normalization = {gauge}')
            prm=prm.replace('set Linear solver tolerance = 1e-12','set Linear solver tolerance = '+args.tolerance)
            if args.cbf_audit:prm+='\nsubsection Postprocess\nsubsection Dynamic topography\nset Density above = 1\nset Density below = 3\nset Output surface = false\nset Output bottom = false\nend\nend\n'
            (folder/'input.prm').write_text(prm)
            command=[str(binary),str(folder/'input.prm')]
            if ranks>1:command=['mpirun','-np',str(ranks)]+command
            with (folder/'run.log').open('w') as log:
                env=dict(os.environ,OMP_NUM_THREADS='1')
                if args.prototype=='native':env.pop('M3C_PRESSURE_PROTOTYPE',None)
                else:env['M3C_PRESSURE_PROTOTYPE']=args.prototype
                if args.cbf_audit:env['M3C_CBF_AUDIT']='1'
                else:env.pop('M3C_CBF_AUDIT',None)
                if args.extended:env['M3C_DENSITY_EXTENDED']='1'
                else:env.pop('M3C_DENSITY_EXTENDED',None)
                process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10);raise
            if code:raise RuntimeError(f'Shell audit failed: {folder}')
            row=dict(name=name,ranks=ranks,gauge=gauge,**json.loads((folder/'density-audit.json').read_text()))
            rows.append(row)
            field={}
            for file in folder.glob('density-dual-rank*.csv'):
                for item in csv.DictReader(file.open()):
                    key=tuple(round(float(item[x]),12) for x in ('x','y','z'))
                    assert key not in field
                    field[key]=float(item['dual'])
            assert field
            fields.append(field)
            print(name,'density map passed; primal accepted:',row['primal_accepted'],flush=True)
    for row in rows[1:]:
        for key in ('fd','q1_prediction'):assert abs(row[key]-rows[0][key])<1e-8
    for field in fields[1:]:
        assert field.keys()==fields[0].keys()
        assert max(abs(field[k]-fields[0][k]) for k in field)<1e-10
    suffix='' if args.prototype=='native' else '-'+args.prototype
    if args.tolerance!='1e-12':suffix+='-tol'+args.tolerance
    if args.cbf_audit:suffix+='-cbf'
    if args.extended:suffix+='-extended'
    summary_file.write_text(json.dumps(dict(cases=rows,pressure_prototype=args.prototype,density_map_checks_passed=True,shell_primal_gate_passed=all(r['primal_accepted'] for r in rows),complete_M3c_acceptance=False),indent=2)+'\n')

if __name__=='__main__':main()
