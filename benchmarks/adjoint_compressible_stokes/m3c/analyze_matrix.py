#!/usr/bin/env python3
"""Independent tiny-shell SVD; never alter a native state or RHS."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import svd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    rows=list(csv.DictReader((args.folder/'vectors.csv').open()))
    n=len(rows)
    assert 0<n<=4000,'Refusing a large dense matrix'
    matrix=np.zeros((n,n))
    for row in csv.DictReader((args.folder/'matrix.csv').open()):matrix[int(row['row']),int(row['column'])]=float(row['value'])
    vectors={key:np.array([float(row[key]) for row in rows]) for key in ('rhs','pre','post','mean','is_pressure')}
    left,singular,right=svd(matrix,full_matrices=True,lapack_driver='gesdd')
    threshold=1e-11*singular[0]
    mask=singular<threshold
    count=int(mask.sum())
    assert count>0
    L=left[:,mask];R=right[mask,:].T
    rhs=vectors['rhs'];constant=vectors['is_pressure'];constant/=np.linalg.norm(constant)
    floor=float(np.linalg.norm(L.T@rhs))
    result=dict(size=n,numerical_left_nullity=count,numerical_right_nullity=count,
                threshold=threshold,largest_singular=singular[0],smallest_singular=singular[-min(8,n):].tolist(),
                theoretical_absolute_residual_floor=floor,
                pre_true=float(np.linalg.norm(matrix@vectors['pre']-rhs)),
                post_true=float(np.linalg.norm(matrix@vectors['post']-rhs)),
                actual_left_action=float(np.linalg.norm(matrix.T@L)),
                actual_right_action=float(np.linalg.norm(matrix@R)),
                constant_right_action=float(np.linalg.norm(matrix@constant)),
                constant_left_action=float(np.linalg.norm(matrix.T@constant)),
                constant_distance_from_right_nullspace=float(np.linalg.norm(constant-R@(R.T@constant))),
                constant_distance_from_left_nullspace=float(np.linalg.norm(constant-L@(L.T@constant))),
                pressure_mean_pair_with_right_modes=(vectors['mean']@R).tolist())
    nv=int(np.count_nonzero(vectors['is_pressure']==0))
    coupling=matrix[:nv,nv:]
    quadrature=[]
    for order in (3,4,5,6):
        path=args.folder/f'pressure-q{order}.csv'
        if not path.exists():continue
        divergence=np.zeros_like(coupling);gradient=np.zeros_like(coupling)
        for row in csv.DictReader(path.open()):
            i,j=int(row['row']),int(row['column'])-nv
            divergence[i,j]=float(row['divergence']);gradient[i,j]=float(row['gradient'])
        if order==3:assert np.linalg.norm(divergence-coupling)<1e-10*np.linalg.norm(coupling)
        entry=dict(order=order,native_up_difference=float(np.linalg.norm(divergence-coupling)),
                   integration_by_parts_defect=float(np.linalg.norm(divergence-gradient)))
        for name,block in [('divergence',divergence),('gradient',gradient)]:
            action=matrix@constant;action[:nv]+=(block-coupling)@constant[nv:]
            entry[name+'_constant_right_action']=float(np.linalg.norm(action))
        quadrature.append(entry)
    result['independent_pressure_quadrature_experiments']=quadrature
    result['quadrature_experiments_replace_native_forward']=False
    native=json.loads((args.folder/'density-audit.json').read_text())
    assert abs(result['pre_true']-native['pre_normalization_true_residual'])<1e-12
    assert abs(result['post_true']-native['true_residual'])<1e-12
    np.savez_compressed(args.folder/'nullspaces.npz',left=L,right=R,singular_values=singular)
    (args.folder/'svd.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
