"""Read-only final A-v2 statistics; selection exactly matches the training rule."""
from collections import defaultdict
import math
import numpy as np
from skd.training.a_v2_gate import compare_groups

REP_METRICS=('correspondence_accuracy','loss','positive_similarity','hardest_negative_similarity','mean_margin')


def representation_summary(rows):
    if not rows: raise ValueError('Empty candidate evaluation')
    pair={k:float(np.mean([float(r[k]) for r in rows])) for k in REP_METRICS}
    if not all(math.isfinite(v) for v in pair.values()): raise ValueError('Nonfinite candidate metric')
    grouped=defaultdict(list)
    for r in rows:
        if r.get('pose_group_id'): grouped[r['pose_group_id']].append(r)
    macro={k:float(np.mean([np.mean([float(r[k]) for r in rs]) for rs in grouped.values()])) for k in REP_METRICS} if grouped else {}
    return dict(pairs=len(rows),independent_pose_groups=len(grouped),pair_weighted=pair,macro_pose_group=macro)


def selection_audit(rows,expected_carla_ids,expected_synthetic_ids,expected_steps=tuple(range(2000,40001,2000))):
    by_step=defaultdict(list)
    for r in rows: by_step[int(r['step'])].append(r)
    if set(by_step)!=set(expected_steps): raise ValueError('Incomplete epoch validation history')
    results=[]
    for step,rs in sorted(by_step.items()):
        c=[r for r in rs if r['category']=='carla']; s=[r for r in rs if r['category']=='synthetic']
        if len(c)!=len(expected_carla_ids) or {r['pair_id'] for r in c}!=set(expected_carla_ids): raise ValueError('CARLA selection cohort changed')
        if len(s)!=len(expected_synthetic_ids) or {r['pair_id'] for r in s}!=set(expected_synthetic_ids): raise ValueError('Synthetic selection cohort changed')
        cs,ss=representation_summary(c),representation_summary(s)
        cp,sp=cs['pair_weighted'],ss['pair_weighted']
        score=.6*cp['correspondence_accuracy']+.4*sp['correspondence_accuracy']
        margin=.5*(cp['mean_margin']+sp['mean_margin']); loss=.5*(cp['loss']+sp['loss'])
        results.append(dict(epoch=step//2000,step=step,CARLA_accuracy=cp['correspondence_accuracy'],
                            CARLA_macro_group_accuracy=cs['macro_pose_group']['correspondence_accuracy'],
                            synthetic_accuracy=sp['correspondence_accuracy'],primary_score=score,
                            average_correspondence_margin=margin,average_calibration_loss=loss,
                            CARLA_positive_cosine=cp['positive_similarity'],CARLA_hardest_negative_cosine=cp['hardest_negative_similarity'],
                            CARLA_margin=cp['mean_margin'],CARLA_loss=cp['loss'],
                            synthetic_positive_cosine=sp['positive_similarity'],synthetic_hardest_negative_cosine=sp['hardest_negative_similarity'],
                            synthetic_margin=sp['mean_margin'],synthetic_loss=sp['loss']))
    best=max(results,key=lambda r:(r['primary_score'],r['average_correspondence_margin'],-r['average_calibration_loss']))
    return best,results


def carla_uncertainty(before,after,dense_before,dense_after):
    candidate,metric_rows,group_rows=compare_groups(before,after,seed=42,replicates=10000)
    if candidate['directed_pairs']!=98 or candidate['independent_pose_groups']!=42: raise ValueError('Final CARLA cohort must be98pairs /42groups')
    def dense_rows(rows,values):
        if set(values)!={r['pair_id'] for r in rows}: raise ValueError('Dense and candidate cohorts differ')
        return [dict(r,correspondence_accuracy=float(values[r['pair_id']])) for r in rows]
    dense,dr,_=compare_groups(dense_rows(before,dense_before),dense_rows(after,dense_after),seed=42,replicates=10000)
    intervals={weighting:dict(candidate_accuracy=candidate['statistics'][weighting]['correspondence_accuracy'],
                              dense_at_5=dense['statistics'][weighting]['correspondence_accuracy'],
                              correspondence_margin=candidate['statistics'][weighting]['mean_margin'])
               for weighting in ('pair_weighted','macro_pose_group')}
    extra=[dict(r,metric='dense_at_5') for r in dr if r['metric']=='correspondence_accuracy']
    return dict(directed_pairs=98,independent_pose_groups=42,bootstrap=candidate['bootstrap'],statistics=intervals),metric_rows+extra,group_rows


def interpretation(carla_gain,macro_gain,synthetic_drop,illum_dense_gain,illum_kva_gain,illum_precision_gain,illum_conditional_gain):
    """Fixed interpretation registered before final evaluation, never changes settings."""
    carla_learned=carla_gain>=.02 and macro_gain>0
    retained=synthetic_drop<=.03
    contribution_dominated=illum_precision_gain<0 and illum_conditional_gain<0
    if carla_gain<=0 or macro_gain<=0 or not retained or contribution_dominated:
        return dict(result='FAILURE',teacher='NO',ready_for_distillation='NO',CARLA_learned=carla_learned,synthetic_retained=retained,
                    reason='No held-out CARLA gain, material synthetic forgetting, or lower illumination precision and conditional rescue.')
    if carla_learned and retained and illum_dense_gain>0 and illum_kva_gain>0 and illum_precision_gain>0 and illum_conditional_gain>=0:
        return dict(result='STRONG SUCCESS',teacher='YES',ready_for_distillation='AWAIT SEPARATE RESEARCHER DECISION',
                    CARLA_learned=True,synthetic_retained=True,reason='CARLA and synthetic gates retained; illumination own-source prediction, KVA coverage and added precision improved.')
    return dict(result='PARTIAL / MIXED TRANSFER',teacher='PARTIAL',ready_for_distillation='NO',
                CARLA_learned=carla_learned,synthetic_retained=retained,reason='Held-out adaptation improved, but not every illumination transfer/complementarity measure improved; inspect proposal-count trade-offs.')
