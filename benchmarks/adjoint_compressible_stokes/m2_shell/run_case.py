#!/usr/bin/env python3
"""One guarded shell experiment; assembly-only is not a primal solve."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import uuid
import hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',choices=['debug','release'],required=True)
    p.add_argument('--boundary',choices=['no-slip','free-slip'],default='no-slip')
    p.add_argument('--phase',choices=['forward','assembly-only'],default='forward')
    p.add_argument('--prototype',choices=['native','gradient','overintegrated'],default='native')
    p.add_argument('--quadrature',type=int,choices=range(3,9),default=6)
    p.add_argument('--refinement',type=int,choices=[0,1,2],default=0)
    p.add_argument('--ranks',type=int,choices=[1,2,3],default=1)
    p.add_argument('--scale',choices=['natural','0.1','1','2.3','10'],default='2.3')
    p.add_argument('--tolerance',choices=['1e-12','1e-10'],default='1e-12')
    p.add_argument('--export',action='store_true')
    p.add_argument('--mapping-study',action='store_true')
    p.add_argument('--normalization-audit',action='store_true')
    p.add_argument('--gauge',choices=['surface','volume'],default='surface')
    p.add_argument('--trace-audit',action='store_true')
    p.add_argument('--volume-loss-audit',action='store_true')
    p.add_argument('--initial-pressure-shift',type=float,default=0)
    p.add_argument('--reference-density-discretization',choices=['conservative','normalized'],default='conservative')
    a=p.parse_args()
    if a.export and (a.ranks!=1 or a.refinement!=0):p.error('Matrix export is restricted to serial refinement zero')
    if a.phase=='assembly-only' and a.scale=='natural':p.error('Assembly-only requires an explicit scale')
    if a.mapping_study and a.refinement>1:p.error('Mapping integration study is bounded to refinement 0 or 1')
    variant=a.prototype+(f'-q{a.quadrature}' if a.prototype=='overintegrated' else '')
    name=f'{a.build}-{a.phase}-{a.boundary}-{variant}-r{a.refinement}-np{a.ranks}-s{a.scale}-tol{a.tolerance}'
    if a.mapping_study:name+='-mapping'
    if a.normalization_audit:name+='-normgraph'
    if a.trace_audit:name+='-tracegraph'
    if a.volume_loss_audit:name+='-volumeloss'
    if a.initial_pressure_shift:name+=f'-pinit{a.initial_pressure_shift:g}'
    if a.reference_density_discretization=='normalized':name+='-normalized'
    name+='-'+a.gauge
    runtime=Path('/tmp/aspect-m2-shell');folder=runtime/name
    if folder.exists():name+='-attempt-'+uuid.uuid4().hex[:8];folder=runtime/name
    folder.mkdir(parents=True,exist_ok=True)
    host=ROOT/('build-no-unity' if a.build=='debug' else 'build-adjoint-release')/'aspect'
    plugin=Path('/tmp/aspect-conservative-m3c')/f'plugin-{a.build}'/f'libconservative_geoid_audit.{a.build}.so'
    prm=f'set Dimension = 3\nset Additional shared libraries = {plugin}\nset Output directory = {folder}/\n'+(HERE.parent/'m3c/base.prm').read_text()
    prm=prm.replace('set Initial global refinement = 1',f'set Initial global refinement = {a.refinement}').replace('set Linear solver tolerance = 1e-12','set Linear solver tolerance = '+a.tolerance)
    prm=prm.replace('set Pressure normalization = surface','set Pressure normalization = '+a.gauge)
    if a.reference_density_discretization=='normalized':prm=prm.replace('set Reference density discretization = conservative weak form','set Reference density discretization = normalized')
    if a.boundary=='free-slip':prm=prm.replace('set Zero velocity boundary indicators = bottom, top','set Tangential velocity boundary indicators = bottom, top')
    if a.phase=='assembly-only':prm=prm.replace('no Advection, single Stokes','no Advection, no Stokes')
    if a.trace_audit:prm+='\nsubsection Postprocess\nsubsection Dynamic topography\nset Density above = 1\nset Density below = 3\nset Output surface = false\nset Output bottom = false\nend\nend\n'
    (folder/'input.prm').write_text(prm)
    sources=[HERE.parent/'m3c/density_audit.cc',HERE/'mapping_audit.h',HERE/'constraint_audit.h']+list((HERE.parent/'adjoint_consistency').glob('*.h'))
    (folder/'definition.json').write_text(json.dumps(dict(**vars(a),native_mapping_degree=4,prototype_is_test_only=True,primal_solve_requested=a.phase=='forward',initial_guess_history_included=True,host_sha256=sha(host),plugin_sha256=sha(plugin),source_at_launch_sha256={str(path.relative_to(ROOT)):sha(path) for path in sources}),indent=2)+'\n')
    env=dict(os.environ,OMP_NUM_THREADS='1',M2_SHELL_CONSTRAINTS='1',M2_SHELL_BOUNDARY=a.boundary)
    for key in ('M2_SHELL_ASSEMBLY_ONLY','M3C_PRESSURE_PROTOTYPE','M2_SHELL_SCALE','M3C_CBF_AUDIT','M3C_DENSITY_EXTENDED','M3C_EXPORT_MATRIX'):env.pop(key,None)
    if a.phase=='assembly-only':env['M2_SHELL_ASSEMBLY_ONLY']='1'
    if a.export:env['M3C_EXPORT_MATRIX']='1'
    if a.mapping_study:env['M2_SHELL_MAPPING_STUDY']='1'
    else:env.pop('M2_SHELL_MAPPING_STUDY',None)
    if a.normalization_audit:env['ASPECT_NORMALIZATION_AUDIT']='1'
    else:env.pop('ASPECT_NORMALIZATION_AUDIT',None)
    if a.trace_audit:env['ASPECT_TRACE_AUDIT']='1';env['M3C_CBF_AUDIT']='1'
    else:env.pop('ASPECT_TRACE_AUDIT',None)
    if a.volume_loss_audit:env['ASPECT_VOLUME_LOSS_AUDIT']='1'
    else:env.pop('ASPECT_VOLUME_LOSS_AUDIT',None)
    if a.initial_pressure_shift:env['ASPECT_INITIAL_PRESSURE_SHIFT']=str(a.initial_pressure_shift)
    else:env.pop('ASPECT_INITIAL_PRESSURE_SHIFT',None)
    if a.prototype!='native':env['M3C_PRESSURE_PROTOTYPE']='q6' if a.prototype=='overintegrated' else 'gradient'
    env['M2_SHELL_QUADRATURE']=str(a.quadrature)
    if a.scale!='natural':env['M2_SHELL_SCALE']=a.scale
    native=[str(host),str(folder/'input.prm')]
    if a.ranks>1:native=['mpirun','-np',str(a.ranks)]+native
    guard=HERE.parent/'m3b/memory/guarded_run.py'
    command=['python3',str(guard),'--output',str(folder/'guard'),'--timeout','240','--']+native
    with (folder/'guard-result.log').open('w') as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=260)
    summary=dict(name=name,returncode=result.returncode,phase=a.phase,primal_solved=a.phase=='forward' and result.returncode==0 and (folder/'density-audit.json').exists())
    if (folder/'density-audit.json').exists():summary.update(json.loads((folder/'density-audit.json').read_text()))
    (folder/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    if result.returncode:raise SystemExit(result.returncode)

if __name__=='__main__':main()
