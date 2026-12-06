"""Claim-specific supplementary audit; no training or checkpoint writes."""
from pathlib import Path
from collections import defaultdict
from dataclasses import replace
from time import perf_counter
import csv, json, statistics
import numpy as np
import torch
from coheal.scenarios import explainability as ex
from coheal.scenarios.ai_health import damaged, weights_sha
from coheal.learning.observation import local_view, bind
from coheal.learning.health import DecisionEvidence, EvidenceState, DifficultyReference, FrozenHealthReference
from coheal.learning.conservative_health import ConservativeHealthMonitor, weights_match
from coheal.simulation.actions import ReassignTask, apply_action
from coheal.core.dependencies import EntityKind

ROOT=Path('artifacts/step3b-stabilisation')
OUT=Path('artifacts/explainability-claims-v1')
SEEDS=(7,19,31,43,59,71,83,97)

def reachable(n,a,b):
    # Independent transitive closure, not simulator reachable().
    live={k for k,v in n.nodes.items() if v.operational}
    edges={(k,k) for k in live}|{(e.source,e.target) for e in n.links if e.source in live and e.target in live and e.delivery_ratio>=n.minimum_delivery_ratio and e.latency_ms<=n.maximum_link_latency_ms}
    for k in live:
        edges |= {(a,b) for a,x in edges.copy() for y,b in edges.copy() if x==k==y}
    return (a,b) in edges

def oracle_functions(role,n):
    result={'host':role.enabled and n.nodes[role.host].operational}
    def target_ok(t):
        if t.kind==EntityKind.UAV: return reachable(n,role.host,t.identifier)
        r=n.resources.get(t.identifier)
        return bool(r and r.operational and reachable(n,role.host,r.host))
    for f in role.required_functions: result[f.name]=any(target_ok(t) for t in f.alternatives)
    for t in role.required_communication_targets: result['communication:'+t]=reachable(n,role.host,t)
    return result

def oracle_reassign(s,role,c):
    def actor_ok(r):
        i=s.instances[r]
        return s.command_owners.get(r)==i.instance_id and all(oracle_functions(i.role,s.network).values())
    if not actor_ok(role): return 'issuer_unavailable'
    if c.task_id not in s.services: return 'unknown_task'
    if c.new_role_id not in s.instances: return 'unknown_receiver'
    if not actor_ok(c.new_role_id): return 'receiver_unavailable'
    if not reachable(s.network,s.instances[role].role.host,s.instances[c.new_role_id].role.host): return 'receiver_unreachable'
    if s.services[c.task_id].task.responsible_role_ids==frozenset({c.new_role_id}): return 'assignment_unchanged'
    return 'feasible'

def local_reassign(v,role,c):
    s=v.projected
    if v.operational!=1 or c.task_id not in v.task_status: return 'unknown'
    if s.instances[c.new_role_id].role.host not in v.reporters: return 'unknown'
    r=apply_action(s,bind(c,s,role))
    if r.success: return 'feasible'
    codes={b.code for b in r.event.blockers}
    if any(b.unknown for b in r.event.blockers): return 'unknown'
    for code,label in [('command_authority_missing','receiver_unavailable'),('actor_unavailable','receiver_unavailable'),('receiving_role_unreachable','receiver_unreachable'),('assignment_unchanged','assignment_unchanged')]:
        if code in codes: return label
    return 'unknown'

def write(name,rows):
    if not rows: return
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    start=perf_counter(); rows=[]; health=[]; transfers=[]
    def add(key,kind,method,pred,actual,ms):
        rows.append(dict(**key,kind=kind,method=method,predicted=str(pred),actual=str(actual),unknown=pred=='unknown',correct=pred==actual,latency_ms=ms))
    for suite in ('c1','d'):
        _,cases=ex.reserved_cases(suite,48)
        for seed in SEEDS:
            net,opts,spec,splits=ex.load_policy(ROOT,suite,seed)
            # Controlled monitor evidence fixtures, with real copied checkpoint damage.
            ref=FrozenHealthReference(str(seed),weights_sha(net),'validation',{'default':DifficultyReference(1.,0.,(0.,),(1.,),1)})
            bad=damaged(net,.3,seed)
            for condition in ('clean','damaged','missing','stale','rejected','integrity_unknown'):
                monitor=ConservativeHealthMonitor(ref)
                integrity=None if condition=='integrity_unknown' else weights_match(bad if condition=='damaged' else net,net)
                for t in range(8):
                    item=DecisionEvidence(float(t),(0.,),condition!='missing',3. if condition=='stale' else 0.,EvidenceState.CONFIRMED,task_completed=condition not in ('rejected','missing'),rejected=condition=='rejected')
                    a=monitor.observe(item,integrity=integrity)
                expected='DEGRADED' if condition=='damaged' else 'HEALTHY' if condition=='clean' else 'UNKNOWN'
                expected_reason={'damaged':'parameter_integrity_mismatch','clean':'parameter_integrity_verified','missing':'insufficient_observation_coverage','stale':'insufficient_observation_coverage','rejected':'insufficient_verified_samples','integrity_unknown':'integrity_unverified'}[condition]
                health.append(dict(suite=suite,seed=seed,condition=condition,expected=expected,actual=a.state.value,state_correct=a.state.value==expected,expected_reason=expected_reason,reasons=';'.join(a.evidence),reason_correct=expected_reason in a.evidence))
            for case in cases:
                env=case.environment(**opts); obs=env.reset(); masks=env.get_available_actions(); prev={}; step=0; done=False
                controllers={r:ex.LocalController(net,i,spec.evaluation_seed+i) for i,r in enumerate(ex.ROLES)}
                while not done:
                    g=env.get_global_state(include_history=False); s=g['snapshot']; joint={}; pending=[]
                    for role in ex.ROLES:
                        instance=env.get_local_instance_id(role)
                        if prev.get(role)!=instance: controllers[role].restore_instance(instance)
                        prev[role]=instance
                        key=dict(suite=suite,seed=seed,case=case.name,step=step,role=role)
                        t=perf_counter(); trace=ex.trace_step(env,role); v=local_view(s,role); ms=(perf_counter()-t)*1000
                        real=oracle_functions(s.instances[role].role,s.network)
                        seen=ex._functions(v.projected.instances[role].role,v.projected.network)
                        for name,actual in real.items():
                            # Conservative adapter: missing evidence is not a confirmed fault.
                            pred=seen.get(name,False)
                            if not pred and name!='host' and not ex._delivered(s.instances[role].role,name,s,v.reporters): pred='unknown'
                            add(key,'agent_prerequisite','dependency_adapter',pred,actual,ms)
                            add(key,'agent_prerequisite','host_only',real['host'] if name=='host' else True,actual,0.)
                        for idx,c in enumerate(env._catalog[role],1):
                            if isinstance(c,ReassignTask):
                                t=perf_counter(); pred=local_reassign(v,role,c); elapsed=(perf_counter()-t)*1000
                                actual=oracle_reassign(s,role,c)
                                add(key,'reassignment_preflight','dependency_adapter',pred,actual,elapsed)
                                add(key,'reassignment_preflight','assignment_only','assignment_unchanged' if c.task_id in v.task_status and v.projected.services[c.task_id].task.responsible_role_ids==frozenset({c.new_role_id}) else 'feasible',actual,0.)
                            # Actual simulator preflight is a usefulness proxy, not independent oracle.
                            actual=apply_action(s,bind(c,s,role)).success
                            if masks[role][idx]: add(key,'recommended_action_preflight','native_mask',True,actual,ms)
                        action=controllers[role].select(obs[role],masks[role]);joint[role]=action
                        if action and isinstance(env._catalog[role][action-1],ReassignTask):
                            c=env._catalog[role][action-1];pending.append((role,c,oracle_reassign(s,role,c)))
                        # Explicit evidence-age adapter stress test (not native telemetry replay).
                        for age in (0.,3.):
                            pred='unknown' if age>2 else ('available' if v.operational==1 else 'unknown' if v.operational==-1 else 'unavailable')
                            actual='unknown' if age>2 else ('available' if all(real.values()) else 'unavailable')
                            add(key,'age_gate_'+str(int(age)),'age_adapter',pred,actual,0.)
                    obs,_,done,masks=env.step(joint); after=env.get_global_state(include_history=False)['snapshot']
                    for role,c,reason in pending:
                        transfers.append(dict(suite=suite,seed=seed,case=case.name,step=step,role=role,task=c.task_id,receiver=c.new_role_id,preflight=reason,assignment_observed=after.services[c.task_id].task.responsible_role_ids==frozenset({c.new_role_id})))
                    step+=1
            print(suite,seed,'records',len(rows),'health',len(health),flush=True)
    write('raw.csv',rows);write('health_fixtures.csv',health);write('selected_transfers.csv',transfers)
    groups=defaultdict(list)
    for r in rows: groups[r['kind'],r['method']].append(r)
    summary=[]
    for (kind,method),rr in groups.items():
        known=[r for r in rr if not r['unknown']]; vals=[r['correct'] for r in rr]
        rng=np.random.default_rng(42); per={s:[r for r in rr if r['seed']==s] for s in SEEDS}; counts=np.array([[sum(r['correct'] for r in per[s]),len(per[s])] for s in SEEDS]); draws=rng.integers(0,8,(2000,8)); totals=counts[draws].sum(axis=1); ci=np.percentile(totals[:,0]/totals[:,1],[2.5,97.5])
        summary.append(dict(kind=kind,method=method,n=len(rr),accuracy=statistics.mean(vals),coverage=len(known)/len(rr),known_accuracy=statistics.mean(r['correct'] for r in known) if known else None,ci_low=float(ci[0]),ci_high=float(ci[1])))
    write('summary.csv',summary)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for kind in sorted({r['kind'] for r in summary}):
        rr=[r for r in summary if r['kind']==kind];plt.figure(figsize=(7,4));plt.bar([r['method'] for r in rr],[r['accuracy'] for r in rr]);plt.ylim(0,1.05);plt.ylabel('Exact label agreement');plt.xticks(rotation=15);plt.tight_layout();plt.savefig(OUT/(kind+'.png'),dpi=200);plt.close()
    result=dict(status='complete',records=len(rows),health_fixtures=len(health),health_state_correct=sum(r['state_correct'] for r in health),health_reason_correct=sum(r['reason_correct'] for r in health),selected_transfers=len(transfers),minutes=(perf_counter()-start)/60,limitations=['Health fixtures use synthetic evidence and a fixture reference, not empirical calibration or causal diagnosis.','Age gate is a new adapter, not native delayed telemetry validation.','Reassignment preflight excludes scheduling conflicts and does not explain learned preference.','Observed assignment at next step is not proof of completed transfer.','Native mask usefulness shares action validator.','Seed bootstrap intervals are descriptive, not paired contrasts.'])
    (OUT/'completion.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print(OUT.resolve())
if __name__=='__main__': main()

