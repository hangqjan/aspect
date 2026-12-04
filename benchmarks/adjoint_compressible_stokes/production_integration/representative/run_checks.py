#!/usr/bin/env python3
"""Independent pressure-mass partial VJP and multi-coordinate reduced tests."""
import argparse,csv,json,math,os,random,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

class Checks:
    def __init__(self,a):
        self.a=a;self.count=0;a.output.mkdir(parents=True,exist_ok=False)
        n=96;rng=random.Random(31)
        dense=[math.sin(1.7*i)+.4*math.cos(.3*i) for i in range(n)]
        self.directions={'dense_a':[v/max(map(abs,dense)) for v in dense],
                         'dense_b':[rng.uniform(-1,1) for i in range(n)],
                         'cell_0':[float(i==0) for i in range(n)],
                         'cell_48':[float(i==48) for i in range(n)]}
        self.files={}
        for name,values in self.directions.items():
            path=a.output/f'{name}.txt';path.write_text(''.join(f'{i} {v:.17g}\n' for i,v in enumerate(values)));self.files[name]=path
    def run(self,name,direction,kind='eta',epsilon=0,objective='full geoid',scale=2.3,fixed_sum=None):
        self.count+=1;folder=self.a.output/f'{self.count:04d}-{name}';folder.mkdir()
        base=(HERE.parents[1]/'instantaneous_prototype/base.prm').read_text()
        if 'geoid' in objective:
            base+='\nsubsection Postprocess\n subsection Geoid\n set Include surface topography contribution = '+str(objective!='CMB geoid').lower()+'\n set Include CMB topography contribution = '+str(objective!='surface geoid').lower()+'\n end\nend\n'
        prm=f'set Dimension = 3\nset Additional shared libraries = {self.a.plugin}\nset Output directory = {folder}/\n'+base
        (folder/'run.prm').write_text(prm)
        settings=dict(PROTOTYPE_PHASE='representative fixed' if self.a.suite=='fixed' else 'reduced',
                      PROTOTYPE_REPRESENTATIVE='weighted mass',PROTOTYPE_CONTROL=kind,PROTOTYPE_EPSILON=str(epsilon),
                      PROTOTYPE_OBJECTIVE=objective,PROTOTYPE_PRESSURE_SCALE=str(scale),
                      PROTOTYPE_P0_DIRECTION_FILE=str(self.files[direction]),PROTOTYPE_M1='0',PROTOTYPE_M2='0',
                      PROTOTYPE_INITIAL_PRESSURE='0',PROTOTYPE_TARGET_COEFFICIENTS='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if fixed_sum is not None:settings['PROTOTYPE_FIXED_MASS_SUM']=repr(fixed_sum)
        env=dict(os.environ);env.pop('PROTOTYPE_FIXED_MASS_SUM',None);env.update(settings)
        (folder/'environment.json').write_text(json.dumps(settings,indent=2)+'\n')
        with (folder/'run.log').open('w') as log:
            subprocess.run([str(self.a.aspect),str(folder/'run.prm')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        result=json.loads((folder/('representative-fixed.json' if self.a.suite=='fixed' else 'prototype.json')).read_text())
        if self.a.suite=='reduced':
            cells=list(csv.DictReader((folder/'p0-viscosity-duals.csv').open()));assert len(cells)==96
            for key,field in (('eta','additive'),('log_eta','log')):
                terms=[float(c[field])*self.directions[direction][int(c['cell'])] for c in cells]
                assert abs(sum(terms)-result[key])<=64*sys.float_info.epsilon*(sum(map(abs,terms))+1e-30)
        return result
    def fixed(self):
        rows=[]
        for scale in (.7,2.3,7.1):
            for name in self.directions:
                base=self.run('fixed-base',name,scale=scale)
                for kind,key in (('eta','additive'),('log eta','logarithmic')):
                    h=.0001
                    plus=self.run('fixed-plus',name,kind,h,scale=scale,fixed_sum=base['mass_sum'])
                    minus=self.run('fixed-minus',name,kind,-h,scale=scale,fixed_sum=base['mass_sum'])
                    fd=(plus['functional']-minus['functional'])/(2*h);g=base[key];error=abs(fd-g)
                    passed=error<1e-9+1e-6*abs(g)
                    rows.append(dict(scale=scale,direction=name,control=kind,gradient=g,fd=fd,error=error,passed=passed))
                    self.save(rows)
                    if not passed:raise RuntimeError(('Independent mass VJP failed',rows[-1]))
        assert len(rows)==24
    def reduced(self):
        rows=[]
        for objective in ('surface geoid','CMB geoid','full geoid'):
            for name in self.directions:
                base=self.run('reduced-base',name,objective=objective)
                for kind,key in (('eta','eta'),('log eta','log_eta')):
                    steps=[.08,.04,.02] if name.startswith('dense') else [.01,.005]
                    positive=[self.run('reduced-plus',name,kind,h,objective) for h in steps]
                    negative=self.run('reduced-minus',name,kind,-steps[-1],objective)
                    fd=(positive[-1]['objective']-negative['objective'])/(2*steps[-1])
                    hp=self.run('reduced-half-plus',name,kind,steps[-1]/2,objective)
                    hm=self.run('reduced-half-minus',name,kind,-steps[-1]/2,objective)
                    richardson=(4*(hp['objective']-hm['objective'])/steps[-1]-fd)/3
                    g=base[key];error=abs(richardson-g)
                    remainder=[abs(p['objective']-base['objective']-h*g) for p,h in zip(positive,steps)]
                    orders=[math.log2(remainder[i]/remainder[i+1]) for i in range(len(steps)-1)]
                    passed=error<1e-9+1e-5*abs(g) and (not name.startswith('dense') or min(orders)>1.8)
                    rows.append(dict(objective=objective,direction=name,control=kind,gradient=g,fd=fd,richardson=richardson,error=error,remainders=remainder,orders=orders,taylor_required=name.startswith('dense'),passed=passed))
                    self.save(rows)
                    print(rows[-1],flush=True)
                    if not passed:raise RuntimeError(('Multi-coordinate reduced VJP failed',rows[-1]))
        assert len(rows)==24
    def save(self,rows):
        (self.a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aspect',type=Path,required=True);p.add_argument('--plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--suite',choices=['fixed','reduced'],required=True)
    a=p.parse_args();getattr(Checks(a),a.suite)()
if __name__=='__main__':main()
