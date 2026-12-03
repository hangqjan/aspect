#!/usr/bin/env python3
"""Summarize native graph tests; reference null-mode calculation does not modify forward."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve

RUNTIME=Path('/tmp/aspect-m2-shell')

def key(row):return tuple(round(float(row[k]),12) for k in ('x','y','z'))

def latest_trace(build,ranks):
    paths=[]
    for path in RUNTIME.glob(f'{build}-assembly-only-*-r1-np{ranks}-*tracegraph*/trace-audit.json'):
        definition=json.loads((path.parent/'definition.json').read_text())
        if definition.get('gauge','surface')=='surface' and definition.get('reference_density_discretization','conservative')=='conservative':paths.append(path.parent)
    return max(paths,key=lambda p:(p/'trace-audit.json').stat().st_mtime)

def trace_dataset(folder):
    owners={};selected={};by_tag={};candidates={};counts=[]
    for path in folder.glob('cbf-support-rank*.csv'):
        rows=list(csv.DictReader(path.open()));counts.append(len(rows))
    stride=max(counts)+1
    for path in folder.glob('cbf-support-rank*.csv'):
        rank=int(path.stem.split('rank')[-1])
        for i,row in enumerate(csv.DictReader(path.open())):candidates.setdefault(key(row),[]).append((rank,1+rank*stride+i))
    for path in folder.glob('trace-owner-rank*.csv'):
        rank=int(path.stem.split('rank')[-1])
        for row in csv.DictReader(path.open()):assert key(row) not in owners;owners[key(row)]=dict(row,owner_rank=rank)
    for path in folder.glob('trace-selected-rank*.csv'):
        for row in csv.DictReader(path.open()):assert key(row) not in selected;selected[key(row)]=row;by_tag[int(float(row['tag']))]=row
    assert owners.keys()==selected.keys()==candidates.keys()
    local_last=0;multi_rank=0;rules={name:0 for name in ('highest_rank','lowest_rank','owner_if_present','highest_remote','lowest_remote')}
    for point,row in owners.items():
        tag=int(float(row['tag']));writer=by_tag[tag]
        assert key(writer)==point
        last={}
        for rank,value in candidates[point]:last[rank]=max(last.get(rank,0),value)
        local_last+=tag==last[int(writer['rank'])]
        if len(last)<2:continue
        multi_rank+=1;owner=row['owner_rank'];remote={rank:value for rank,value in last.items() if rank!=owner}
        predictions=dict(highest_rank=last[max(last)],lowest_rank=last[min(last)],owner_if_present=last.get(owner,last[max(last)]),highest_remote=remote[max(remote)] if remote else last[owner],lowest_remote=remote[min(remote)] if remote else last[owner])
        for name,value in predictions.items():rules[name]+=value==tag
    return owners,selected,dict(nodes=len(owners),local_last_write_matches=local_last,multi_rank_nodes=multi_rank,observed_rule_match_counts=rules,folder=folder.name)

def load_matrix(folder):
    rows=list(csv.DictReader((folder/'vectors.csv').open()));n=len(rows);matrix=np.zeros((n,n))
    for row in csv.DictReader((folder/'matrix.csv').open()):matrix[int(row['row']),int(row['column'])]=float(row['value'])
    fields={name:np.array([float(row[name]) for row in rows]) for name in ('rhs','pre','post','mean','is_pressure')}
    return matrix,fields

def main():
    results={};traces=[]
    for ranks in (1,2,3):
        folder=latest_trace('release',ranks);owners,selected,rules=trace_dataset(folder);traces.append((owners,selected))
        rules['checks']=json.loads((folder/'trace-audit.json').read_text());results[f'trace_np{ranks}']=rules
    comparisons=[]
    for j in (1,2):
        a,s=traces[0];b,t=traces[j];assert a.keys()==b.keys()
        comparisons.append(dict(ranks=[1,j+1],fixed_state_native_max_gap=max(abs(float(a[k]['native_h'])-float(b[k]['native_h'])) for k in a),synthetic_traction_max_gap=max(abs(float(a[k]['synthetic_h'])-float(b[k]['synthetic_h'])) for k in a),different_selected_faces=sum((s[k]['cell_id'],s[k]['face'],s[k]['q'])!=(t[k]['cell_id'],t[k]['face'],t[k]['q']) for k in a)))
    results['partition_comparisons']=comparisons
    normalizations={};losses={}
    for build in ('debug','release'):
        rows=json.loads((RUNTIME/f'native-graph-summary-{build}.json').read_text());checks=[json.loads((RUNTIME/row['name']/'normalization-graph.json').read_text()) for row in rows];volume=[json.loads((RUNTIME/row['name']/'volume-loss.json').read_text()) for row in rows]
        normalizations[build]=dict(cases=len(checks),**{name:max(c[name] for c in checks) for name in ('native_forward_error','dot_error','native_jvp_fd_error','native_vjp_fd_error','coordinate_scaling_error')})
        losses[build]=dict(cases=len(volume),max_fd_error=max(e for c in volume for e in c['fd_errors']),taylor_min=min(a for c in volume for a in c['taylor_rates']),taylor_max=max(a for c in volume for a in c['taylor_rates']),full_primal_resolve_performed=False)
    results['normalization']=normalizations;results['volume_observation_only_loss']=losses
    compositions={}
    for build in ('debug','release'):
        path=RUNTIME/f'native-composition-summary-{build}.json'
        if path.exists():
            rows=json.loads(path.read_text());checks=[json.loads((RUNTIME/row['name']/'cbf-pressure-shift.json').read_text()) for row in rows]
            assert all(c['normalization_omission_mutation_killed'] for c in checks)
            compositions[build]=dict(cases=len(rows),max_native_H_pressure_derivative=max(c['max_topography_pressure_shift_derivative'] for c in checks),max_native_HN_constant_input_shift_gap=max(c['native_normalization_composition_h_gap'] for c in checks),normalization_omission_mutations_killed=len(checks))
    results['actual_native_composition']=compositions
    probes={}
    for path in RUNTIME.glob('release-forward-*normgraph*/definition.json'):
        definition=json.loads(path.read_text())
        if definition.get('initial_guess_history_included') and (path.parent/'result.json').exists():probes.setdefault(definition['initial_pressure_shift'],[]).append(path.parent)
    for paths in probes.values():paths.sort(key=lambda p:(p/'definition.json').stat().st_mtime)
    base=probes[0][-1];shifted=probes[.1][-1]
    K,x=load_matrix(base);other,y=load_matrix(shifted)
    assert np.linalg.norm(K-other)==0 and np.linalg.norm(x['rhs']-y['rhs'])==0
    n=x['is_pressure'];L=n/np.linalg.norm(n);F=x['mean']
    border=np.zeros((len(n)+1,len(n)+1));border[:-1,:-1]=K;border[:-1,-1]=L;border[-1,:-1]=F
    rhs=np.zeros(len(n)+1);rhs[-1]=1;R=solve(border,rhs)[:-1]
    normalization_jvp=lambda v:v-n*(F@v)
    delta_pre=y['pre']-x['pre'];delta_post=y['post']-x['post'];coefficient=F@delta_pre
    physical_pressure_mask=n.astype(bool)
    probe_seed=np.zeros(len(n));probe_seed[physical_pressure_mask]=np.random.default_rng(20261203).normal(size=int(n.sum()))
    transpose_seed=probe_seed-F*(n@probe_seed)
    selection=dict(base_folder=base.name,shifted_folder=shifted.name,identical_matrix_and_rhs=True,
                   actual_right_mode_action=float(np.linalg.norm(K@R)),actual_left_mode_action=float(np.linalg.norm(K.T@L)),
                   normalized_actual_right_mode=float(np.linalg.norm(normalization_jvp(R))),
                   normalization_transpose_seed_actual_right_pairing=float(R@transpose_seed),
                   initial_pressure_shift=.1,pre_coefficient_difference=float(np.linalg.norm(delta_pre)),
                   post_coefficient_difference=float(np.linalg.norm(delta_post)),
                   post_velocity_coefficient_difference=float(np.linalg.norm(delta_post[~physical_pressure_mask])),
                   post_physical_pressure_coefficient_difference=float(2.3*np.linalg.norm(delta_post[physical_pressure_mask])),
                   pre_difference_from_actual_nullmode=float(np.linalg.norm(delta_pre-coefficient*R)),
                   normalization_composition_error=float(np.linalg.norm(delta_post-normalization_jvp(delta_pre))),
                   native_algorithm_derivative_implemented=False)
    if len(probes[0])>1:
        _,earlier=load_matrix(probes[0][-2]);selection['same_initial_guess_repeat_pre_error']=float(np.linalg.norm(earlier['pre']-x['pre']));selection['same_initial_guess_repeat_post_error']=float(np.linalg.norm(earlier['post']-x['post']))
    results['pre_solver_selection']=selection
    destination=RUNTIME/'native-graph-investigation.json';destination.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
