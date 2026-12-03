#!/usr/bin/env python3
"""Regenerate the exact 2D mass-flux manufactured solution (extruded in 3D)."""
from pathlib import Path
import sympy as s
x,z,b=s.symbols("x z beta",real=True)
a=x*x*(1-x)**2;c=z*z*(1-z)**2;rho0=s.exp(b*(1-z))
u=[a*s.diff(c,z)/rho0,-s.diff(a,x)*c/rho0]
div=s.diff(u[0],x)+s.diff(u[1],z)
stressdiv=[s.diff(v,x,2)+s.diff(v,z,2)+s.diff(div,coord)/3 for v,coord in zip(u,[x,z])]
p=s.integrate(stressdiv[0],x);p=p-p.subs(x,s.Rational(1,2))+10*(1-z)
rho=s.simplify(stressdiv[1]-s.diff(p,z))
assert s.simplify(s.diff(rho0*u[0],x)+s.diff(rho0*u[1],z))==0
assert s.simplify(s.diff(p,x)-stressdiv[0])==0
out=["// Generated from the documented polynomial mass-flux streamfunction.\n#pragma once\n#include <cmath>\nnamespace manufactured {"]
for name,e in [("ux",u[0]),("uz",u[1]),("pressure",p),("density",rho)]:
 out.append("inline double "+name+"(const double x,const double z,const double beta) { using std::exp; using std::pow; return "+s.ccode(s.simplify(e))+"; }")
out.append("}")
Path(__file__).with_name("manufactured.h").write_text("\n".join(out)+"\n")
