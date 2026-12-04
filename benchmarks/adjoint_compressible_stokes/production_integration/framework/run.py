#!/usr/bin/env python3
"""Parameter-driven framework validation; reuses the frozen test acceptance driver."""
import argparse,importlib.util,json,math,os,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
spec=importlib.util.spec_from_file_location('prototype_driver',HERE.parents[1]/'instantaneous_prototype/run.py')
prototype=importlib.util.module_from_spec(spec);spec.loader.exec_module(prototype)
G=float(re.search(r'big_g\s*=\s*([^;]+);',(ROOT/'include/aspect/global.h').read_text()).group(1))

class FrameworkRuns(prototype.Runs):
    def run(self,label,objective='full geoid',control='rho',epsilon=0,phase='reduced',tolerance='1e-12',pressure_scale=2.3,initial_pressure=0,m1=0,m2=0,target='',extra='',multi=False,report=None):
        if phase=='fixed':raise RuntimeError('Original fixed-state operator tests are retained separately; framework driver validates reduced path.')
        self.count+=1;folder=self.args.output/f'{self.count:04d}-{label}';folder.mkdir(exist_ok=True)
        prm=(HERE.parents[1]/'instantaneous_prototype/base.prm').read_text()
        prm=prm.replace('no Advection, single Stokes','no Advection, adjoint Stokes').replace('Linear solver tolerance = 1e-12',f'Linear solver tolerance = {tolerance}')
        prm=prm.replace('set List of postprocessors = instantaneous compressible prototype','set List of postprocessors = native framework report, dynamic topography, boundary densities, geoid')
        geoid='geoid' in objective
        selected='geoid' if geoid else 'conservative CBF misfit'
        if multi:selected='geoid, conservative CBF misfit'
        surface=objective!='CMB geoid' and objective!='volume geoid';cmb=objective!='surface geoid' and objective!='volume geoid'
        prm+='\nsubsection Postprocess\n subsection Geoid\n set Include surface topography contribution = '+str(surface).lower()+'\n set Include CMB topography contribution = '+str(cmb).lower()+'\n end\nend\n'
        prm+=f'\nsubsection Adjoint\n set List of objectives = {selected}\n subsection Instantaneous Stokes\n set Backend = serial native conservative\n set Frozen material state dependencies = true\n set Pressure scaling = {pressure_scale}\n end\n'
        if geoid or multi:
            pairs=[]
            if target:pairs=[tuple(map(float,line.split())) for line in Path(target).read_text().splitlines()]
            else:
                for degree in range(2,5):
                    for order in range(degree+1):
                        i=len(pairs);pairs.append((.03*G*math.cos(i+1),.02*G*math.sin(i+1) if order else 0))
            assert len(pairs)==12
            c=', '.join(format(v[0],'.17g') for v in pairs);s=', '.join(format(v[1],'.17g') for v in pairs)
            prm+=f' subsection Geoid\n set Minimum spherical harmonic degree = 2\n set Maximum spherical harmonic degree = 4\n set Observed cosine coefficients = {c}\n set Observed sine coefficients = {s}\n set Coefficient residual scale = {G:.17g}\n set Include surface dynamic topography contribution = {str(surface).lower()}\n set Include CMB dynamic topography contribution = {str(cmb).lower()}\n set Surface density above = 1\n set CMB density below = 3\n end\n'
        if not geoid or multi:
            sw,cw=(1,0) if objective=='surface topography' else (0,1) if objective=='CMB topography' else (.7,1.2)
            prm+=f' subsection Conservative CBF misfit\n set Surface weight = {sw}\n set CMB weight = {cw}\n subsection Surface target\n set Function expression = 0.05+0.1*sin(2*pi*x)\n end\n subsection CMB target\n set Function expression = -0.03+0.07*cos(2*pi*x)\n end\n end\n'
        prm+='end\n'+extra
        prm=f'set Dimension = 3\nset Additional shared libraries = {self.args.plugin}\nset Output directory = {folder}/\n'+prm
        (folder/'run.prm').write_text(prm)
        settings=dict(PROTOTYPE_OBJECTIVE=objective,PROTOTYPE_CONTROL=control,PROTOTYPE_EPSILON=str(epsilon),PROTOTYPE_INITIAL_PRESSURE=str(initial_pressure),PROTOTYPE_M1=str(m1),PROTOTYPE_M2=str(m2),FRAMEWORK_REPORT_OBJECTIVE=report or ('geoid' if geoid else 'conservative CBF misfit'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        env=dict(os.environ);env.update(settings)
        (folder/'environment.json').write_text(json.dumps(settings,indent=2)+'\n')
        with (folder/'run.log').open('w') as log:
            subprocess.run([str(self.args.aspect),str(folder/'run.prm')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        result=json.loads((folder/'prototype.json').read_text());result['folder']=str(folder)
        frame=json.loads((folder/'capture.json').read_text());assert frame['accepted_snapshots']==1 and frame['normalization_replay_error']==0
        return result
    def extras(self):
        rows=[]
        for objective in ('volume geoid','mixed topography'):
            base=self.run('extra-base',objective)
            plus=self.run('extra-plus',objective,epsilon=.005);minus=self.run('extra-minus',objective,epsilon=-.005)
            hp=self.run('extra-half-plus',objective,epsilon=.0025);hm=self.run('extra-half-minus',objective,epsilon=-.0025)
            fd=(4*(hp['objective']-hm['objective'])/.005-(plus['objective']-minus['objective'])/.01)/3
            rows.append(dict(objective=objective,gradient=base['rho'],fd=fd,error=abs(fd-base['rho']),passed=abs(fd-base['rho'])<1e-9+1e-5*abs(base['rho'])))
        # Nonzero prescribed adiabatic pressure checks actual native initial
        # guess capture, rather than the old fixture's zero-pressure assumption.
        pressure='\nsubsection Adiabatic conditions model\n subsection Function\n set Function expression = 0;0.2*depth;exp(0.8*depth)\n end\nend\n'
        base=self.run('initial-profile',extra=pressure)
        plus=self.run('initial-profile-plus',epsilon=.005,extra=pressure);minus=self.run('initial-profile-minus',epsilon=-.005,extra=pressure)
        hp=self.run('initial-profile-half-plus',epsilon=.0025,extra=pressure);hm=self.run('initial-profile-half-minus',epsilon=-.0025,extra=pressure)
        fd=(4*(hp['objective']-hm['objective'])/.005-(plus['objective']-minus['objective'])/.01)/3
        rows.append(dict(objective='nonzero initial pressure profile',gradient=base['rho'],fd=fd,error=abs(fd-base['rho']),passed=abs(fd-base['rho'])<1e-9+1e-5*abs(base['rho'])))
        ep=self.run('initial-eta-plus',control='eta',epsilon=.02,extra=pressure);em=self.run('initial-eta-minus',control='eta',epsilon=-.02,extra=pressure)
        hp=self.run('initial-eta-half-plus',control='eta',epsilon=.01,extra=pressure);hm=self.run('initial-eta-half-minus',control='eta',epsilon=-.01,extra=pressure)
        fd=(4*(hp['objective']-hm['objective'])/.02-(ep['objective']-em['objective'])/.04)/3
        rows.append(dict(objective='nonzero initial pressure profile eta',gradient=base['eta'],fd=fd,error=abs(fd-base['eta']),passed=abs(fd-base['eta'])<1e-9+1e-5*abs(base['eta'])))
        combined=self.run('multi-objective',multi=True)
        other=self.run('multi-objective-cbf',multi=True,report='conservative CBF misfit')
        separate_geoid=self.run('separate-geoid');separate_cbf=self.run('separate-cbf','mixed topography')
        for result,reference in ((combined,separate_geoid),(other,separate_cbf)):
            for k in ('objective','eta','rho','rho2','mixed'):assert result[k]==reference[k],('multi-objective',k)
        self.save('extra-summary',dict(rows=rows,multiple_objectives_match=True));assert all(r['passed'] for r in rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aspect',type=Path,required=True);p.add_argument('--plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--suite',choices=['smoke','taylor','sensitivity','density_point','inversion','extra','all'],default='all');p.add_argument('--objective')
    a=p.parse_args();runs=FrameworkRuns(a)
    if a.suite=='smoke':print(json.dumps(runs.run('smoke',a.objective or 'full geoid'),indent=2));return
    for suite in ('taylor','sensitivity','density_point','inversion','extras'):
        if a.suite=='all' or a.suite==suite or (a.suite=='extra' and suite=='extras'):getattr(runs,suite)()
if __name__=='__main__':main()
