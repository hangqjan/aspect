#!/usr/bin/env python3
"""PRM-only material-control Taylor tests and in-process native ROL inversions."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
spec=importlib.util.spec_from_file_location('frozen_driver',HERE.parents[1]/'instantaneous_prototype/run.py')
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
G=6.67430e-11


class Runs(frozen.Runs):
    def launch(self,label,objective='full geoid',parameters=None,kind='mixed',mode='evaluate',target=None,truth=False,extra=''):
        parameters=parameters or ([0,0] if kind=='density' else [0] if kind=='viscosity' else [0,0,0])
        self.count+=1;folder=self.args.output/f'{self.count:04d}-{label}';folder.mkdir(exist_ok=False)
        prm=(HERE.parents[1]/'instantaneous_prototype/base.prm').read_text()
        prm=prm.replace('no Advection, single Stokes','no Advection, adjoint Stokes').replace('instantaneous compressible controls','parameterized compressible controls')
        posts='adjoint kernels, dynamic topography, boundary densities, geoid'+(', material truth coefficients' if truth else '')
        prm=prm.replace('set List of postprocessors = instantaneous compressible prototype','set List of postprocessors = '+posts)
        prm=f'set Dimension = 3\nset Additional shared libraries = {self.args.plugin}\nset Output directory = {folder}/\n'+prm
        prm+=f'\nsubsection Material model\n subsection Parameterized controls\n set Controls = {kind}\n end\nend\n'
        geoid='geoid' in objective
        surface=objective not in ('CMB geoid','volume geoid');cmb=objective not in ('surface geoid','volume geoid')
        prm+='\nsubsection Postprocess\n subsection Geoid\n set Include surface topography contribution = '+str(surface).lower()+'\n set Include CMB topography contribution = '+str(cmb).lower()+'\n end\nend\n'
        prm+='\nsubsection Adjoint\n set List of objectives = '+('geoid' if geoid else 'conservative CBF misfit')+'\n subsection Instantaneous Stokes\n set Backend = serial native conservative\n set Frozen material state dependencies = true\n set Pressure scaling = 2.3\n end\n'
        prm+=f' subsection Material optimization\n set Mode = {mode}\n set Initial parameters = '+', '.join(format(v,'.17g') for v in parameters)+'\n set Gradient tolerance = 1e-14\n set Maximum iterations = 100\n end\n'
        if geoid:
            pairs=target or [(.03*G*math.cos(i+1),.02*G*math.sin(i+1) if order else 0) for i,(_,order) in enumerate((degree,order) for degree in range(2,5) for order in range(degree+1))]
            assert len(pairs)==12
            c=', '.join(format(v[0],'.17g') for v in pairs);s=', '.join(format(v[1],'.17g') for v in pairs)
            prm+=f' subsection Geoid\n set Minimum spherical harmonic degree = 2\n set Maximum spherical harmonic degree = 4\n set Observed cosine coefficients = {c}\n set Observed sine coefficients = {s}\n set Coefficient residual scale = {G:.17g}\n set Include surface dynamic topography contribution = {str(surface).lower()}\n set Include CMB dynamic topography contribution = {str(cmb).lower()}\n set Surface density above = 1\n set CMB density below = 3\n end\n'
        else:
            sw,cw=(1,0) if objective=='surface topography' else (0,1) if objective=='CMB topography' else (.7,1.2)
            prm+=f' subsection Conservative CBF misfit\n set Surface weight = {sw}\n set CMB weight = {cw}\n subsection Surface target\n set Function expression = 0.05+0.1*sin(2*pi*x)\n end\n subsection CMB target\n set Function expression = -0.03+0.07*cos(2*pi*x)\n end\n end\n'
        prm+='end\n'+extra
        (folder/'run.prm').write_text(prm)
        env=dict(os.environ)
        # Synthetic parameters are all in PRM; inherited prototype switches
        # must not silently affect these runs.
        for name in list(env):
            if name.startswith(('PROTOTYPE_','FRAMEWORK_')):del env[name]
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (folder/'run.log').open('w') as stream:
            subprocess.run([str(self.args.aspect),str(folder/'run.prm')],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=300)
        data=list(csv.DictReader((folder/'material_optimization.csv').open()));assert len(data)==1
        row=data[0];row={k:(v if k=='mode' else float(v)) for k,v in row.items()};row['folder']=str(folder)
        assert row['fresh_value_difference']<=1e-15 and row['fresh_gradient_difference']<=1e-15
        return row

    def run(self,label,objective='full geoid',control='rho',epsilon=0,**kwargs):
        assert control in ('eta','rho','mixed')
        parameters=[epsilon if control in ('rho','mixed') else 0,0,epsilon if control in ('eta','mixed') else 0]
        row=self.launch(label,objective,parameters)
        diagnostics={line.split()[0]:float(line.split()[1]) for line in (Path(row['folder'])/('adjoint_native_000_'+('geoid' if 'geoid' in objective else 'conservative_CBF_misfit')+'_diagnostics.txt')).read_text().splitlines() if len(line.split())==2 and line.split()[0] not in ('objective',)}
        return dict(objective=row['loss'],eta=row['gradient_2'],rho=row['gradient_0'],rho2=row['gradient_1'],mixed=row['gradient_0']+row['gradient_2'],folder=row['folder'],primal_estimated=diagnostics['primal_estimated'],primal_tolerance=diagnostics['primal_tolerance'],primal_pre_true=diagnostics['primal_before_true'],primal_post_true=diagnostics['primal_after_true'],transpose_augmented_true=diagnostics['transpose_augmented_true'],transpose_raw_true=diagnostics['transpose_raw_true'],rhs_compatibility=diagnostics['rhs_compatibility_border_pairing'],gauge_multiplier=diagnostics['gauge_multiplier'])

    def inversions(self):
        rows=[]
        for kind,truth in [('density',[.12,-.08]),('viscosity',[.1]),('mixed',[.12,-.08,.1])]:
            base=self.launch(kind+'-truth',kind=kind,parameters=truth,truth=True)
            pairs=[tuple(map(float,line.split())) for line in (Path(base['folder'])/'truth_coefficients.txt').read_text().splitlines()]
            result=self.launch(kind+'-optimize',kind=kind,mode='optimize',target=pairs)
            recovered=[result['parameter_'+str(i)] for i in range(len(truth))]
            accepted=list(csv.DictReader((Path(result['folder'])/'material_accepted.csv').open()))
            evaluations=list(csv.DictReader((Path(result['folder'])/'material_evaluations.csv').open()))
            assert len(evaluations)==int(result['callback_evaluations'])
            assert accepted and accepted[0]['event']=='initial'
            error=max(abs(x-y) for x,y in zip(recovered,truth))
            # Parameter error, final loss and optimizer status are independent
            # checks; small loss alone does not demonstrate recovery.
            passed=error<1e-5 and result['loss']<1e-16 and result['rol_status']==0
            row=dict(controls=kind,truth=truth,recovered=recovered,max_parameter_error=error,passed=passed,result=result,accepted=accepted,evaluations=evaluations)
            rows.append(row);self.save('inversion-summary',rows);print(kind,'inversion',row['passed'],recovered,flush=True)
            assert passed,row


    def parameter_taylor(self):
        point=[.06,-.04,.08];base=self.launch('parameter-base',parameters=point)
        rows=[]
        for name,direction in [('second-density',[0,1,0]),('all-parameters',[.2,-.3,.5])]:
            gradient=sum(base['gradient_'+str(i)]*d for i,d in enumerate(direction))
            def at(h):
                return self.launch('parameter-direction',parameters=[m+h*d for m,d in zip(point,direction)])['loss']
            steps=[.02,.01,.005];plus=[at(h) for h in steps]
            minus=at(-steps[-1]);hp=at(.0025);hm=at(-.0025)
            fd=(4*(hp-hm)/.005-(plus[-1]-minus)/.01)/3
            remainders=[abs(value-base['loss']-h*gradient) for value,h in zip(plus,steps)]
            orders=[math.log2(x/y) for x,y in zip(remainders,remainders[1:])]
            error=abs(fd-gradient);passed=error<1e-9+1e-5*abs(gradient) and min(orders)>1.8
            rows.append(dict(direction=name,point=point,vector=direction,gradient=gradient,fd=fd,error=error,orders=orders,passed=passed))
            self.save('parameter-taylor-summary',rows);assert passed,rows[-1]
        print('Nonzero parameter-space Taylor tests passed',flush=True)

    def extras(self):
        rows=[]
        for kind,truth,initial,extra in [
            ('density',[.12,-.08],[0,0],'\nsubsection Adjoint\nsubsection Material optimization\nset Upper bounds = 0.05,0.3\nend\nend\n'),
            ('mixed',[.12,-.08,.1],[.25,.25,-.25],'\nsubsection Adjoint\nsubsection Material optimization\nset Initial trust-region radius = 3\nend\nend\n')]:
            base=self.launch(kind+'-extra-truth',kind=kind,parameters=truth,truth=True)
            pairs=[tuple(map(float,line.split())) for line in (Path(base['folder'])/'truth_coefficients.txt').read_text().splitlines()]
            result=self.launch(kind+'-extra-optimize',kind=kind,parameters=initial,mode='optimize',target=pairs,extra=extra)
            accepted=list(csv.DictReader((Path(result['folder'])/'material_accepted.csv').open()))
            evaluations=list(csv.DictReader((Path(result['folder'])/'material_evaluations.csv').open()))
            if kind=='density':
                assert abs(result['parameter_0']-.05)<1e-12 and result['gradient_0']<0
                assert abs(result['gradient_1'])<1e-12 and result['rol_status']==0
                assert all(-.3<=float(x['parameter_0'])<=.05 and -.3<=float(x['parameter_1'])<=.3 for x in accepted)
            else:
                assert result['rol_status']==0 and max(abs(result['parameter_'+str(i)]-x) for i,x in enumerate(truth))<1e-5
                assert len(evaluations)>len(accepted),('No rejected trial exercised',result)
            rows.append(dict(controls=kind,result=result,accepted=accepted,evaluations=evaluations,checks_passed=True))
            self.save('extra-summary',rows);print(kind,'bound/revert test passed',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aspect',type=Path,required=True);p.add_argument('--plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--objective');p.add_argument('--suite',choices=['smoke','taylor','inversions','extras','parameter_taylor','all'],default='all');a=p.parse_args();runs=Runs(a)
    if a.suite=='smoke':print(json.dumps(runs.run('smoke'),indent=2));return
    if a.suite in ('taylor','all'):runs.taylor()
    if a.suite in ('inversions','all'):runs.inversions()
    if a.suite in ('extras','all'):runs.extras()
    if a.suite in ('parameter_taylor','all'):runs.parameter_taylor()
if __name__=='__main__':main()
