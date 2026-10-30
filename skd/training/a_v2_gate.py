"""Paired group-bootstrap diagnostics for the amended A-v2 held-out gate."""
from collections import defaultdict
import numpy as np

METRICS = ('correspondence_accuracy', 'loss', 'positive_similarity',
           'hardest_negative_similarity', 'mean_margin')
POLICY = dict(version='gate2_all_eligible_pose_group_bootstrap_v1',
              cohort='ALL nonprotected eligible CARLA calibration pairs',
              expected_directed_pairs=98, expected_independent_pose_groups=42,
              bootstrap_unit='pose_group_id', bootstrap_seed=42,
              bootstrap_replicates=10000, confidence_level=.95,
              paired_resampling=True, meaningful_pair_accuracy_gain_min=.02,
              macro_group_accuracy_gain_min=0., margin_gain_min=0.,
              synthetic_accuracy_drop_max=.03,
              ClearNoon='Tier-0 cross-condition supervision unavailable: all qualifying ClearNoon candidates involved preserved pair_05',
              uncertainty_is_diagnostic='confidence intervals reported; no additional significance threshold added')


def compare_groups(initial_rows, adapted_rows, seed=42, replicates=10000, confidence=.95):
    """Resample whole locations with replacement, identically for both models.

    The pair-weighted statistic retains every sampled group's full directed-pair
    multiplicity; the macro statistic gives each sampled group equal weight.
    """
    initial={r['pair_id']:r for r in initial_rows}
    adapted={r['pair_id']:r for r in adapted_rows}
    if len(initial)!=len(initial_rows) or len(adapted)!=len(adapted_rows):
        raise ValueError('Duplicate directed pair IDs')
    if not initial or initial.keys()!=adapted.keys():
        raise ValueError('Initial/adapted calibration cohorts differ or are empty')
    grouped=defaultdict(list)
    for pair_id in sorted(initial):
        a,b=initial[pair_id],adapted[pair_id]
        if not a.get('pose_group_id') or a['pose_group_id']!=b.get('pose_group_id'):
            raise ValueError('Missing or changed pose-group assignment')
        grouped[a['pose_group_id']].append(pair_id)
    groups=sorted(grouped); counts=np.array([len(grouped[g]) for g in groups],np.float64)
    before=np.array([[np.mean([float(initial[p][k]) for p in grouped[g]]) for k in METRICS] for g in groups])
    after=np.array([[np.mean([float(adapted[p][k]) for p in grouped[g]]) for k in METRICS] for g in groups])
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Nonfinite calibration metric')
    rng=np.random.default_rng(seed)
    draws=rng.integers(len(groups),size=(replicates,len(groups)))
    sample_counts=counts[draws]; denominators=sample_counts.sum(axis=1)
    results={}; records=[]; alpha=(1-confidence)/2
    for label in ('pair_weighted','macro_pose_group'):
        if label=='pair_weighted':
            a=(before*counts[:,None]).sum(axis=0)/counts.sum()
            b=(after*counts[:,None]).sum(axis=0)/counts.sum()
            bs_a=(before[draws]*sample_counts[:,:,None]).sum(axis=1)/denominators[:,None]
            bs_b=(after[draws]*sample_counts[:,:,None]).sum(axis=1)/denominators[:,None]
        else:
            a,b=before.mean(axis=0),after.mean(axis=0)
            bs_a,bs_b=before[draws].mean(axis=1),after[draws].mean(axis=1)
        results[label]={}
        for i,key in enumerate(METRICS):
            interval=lambda values: np.quantile(values,[alpha,1-alpha]).tolist()
            metric=dict(initial=float(a[i]),adapted=float(b[i]),delta=float(b[i]-a[i]),
                        initial_ci95=interval(bs_a[:,i]),adapted_ci95=interval(bs_b[:,i]),
                        paired_delta_ci95=interval(bs_b[:,i]-bs_a[:,i]))
            results[label][key]=metric
            records.append(dict(weighting=label,metric=key,initial=metric['initial'],adapted=metric['adapted'],delta=metric['delta'],
                                initial_ci_low=metric['initial_ci95'][0],initial_ci_high=metric['initial_ci95'][1],
                                adapted_ci_low=metric['adapted_ci95'][0],adapted_ci_high=metric['adapted_ci95'][1],
                                delta_ci_low=metric['paired_delta_ci95'][0],delta_ci_high=metric['paired_delta_ci95'][1]))
    group_records=[]
    for i,group in enumerate(groups):
        record=dict(pose_group_id=group,directed_pairs=int(counts[i]))
        for j,key in enumerate(METRICS):
            record.update({f'initial_{key}':float(before[i,j]),f'adapted_{key}':float(after[i,j]),f'delta_{key}':float(after[i,j]-before[i,j])})
        group_records.append(record)
    return dict(directed_pairs=len(initial),independent_pose_groups=len(groups),statistics=results,
                bootstrap=dict(seed=seed,replicates=replicates,confidence_level=confidence,
                               unit='pose_group_id',paired=True,group_ids=groups,
                               pair_weighting='retain all directed pairs from each resampled group',
                               macro_weighting='equal weight per resampled pose group')),records,group_records


def gate_checks(comparison, initial_synthetic_accuracy, adapted_synthetic_accuracy, frozen_unchanged):
    pair=comparison['statistics']['pair_weighted']; macro=comparison['statistics']['macro_pose_group']
    drop=float(initial_synthetic_accuracy-adapted_synthetic_accuracy)
    checks=dict(pair_accuracy_meaningful_gain=pair['correspondence_accuracy']['delta']>=POLICY['meaningful_pair_accuracy_gain_min'],
                macro_group_accuracy_improved=macro['correspondence_accuracy']['delta']>0,
                correspondence_margin_improved=pair['mean_margin']['delta']>0,
                synthetic_retained=drop<=POLICY['synthetic_accuracy_drop_max'],frozen_hashes_unchanged=bool(frozen_unchanged))
    return checks,drop


def terminal_report(result):
    lines=['============================================================','A-v2 LEARNING GATE 2 — ALL ELIGIBLE CALIBRATION',
           '============================================================',
           f"Directed pairs: {result['directed_pairs']}; independent Tier-0 pose groups: {result['independent_pose_groups']}",
           'Paired bootstrap:10000 resamples over POSE GROUPS, seed42,95% percentile intervals.',
           POLICY['ClearNoon'],'',
           '| Metric | A-v1 | Short adaptation | Delta | Group-bootstrap95% CI for delta |',
           '|---|---:|---:|---:|---:|']
    for weighting,labels in [('pair_weighted','Pair weighted'),('macro_pose_group','Macro group')]:
        for metric in METRICS:
            m=result['statistics'][weighting][metric]; scale=100 if metric=='correspondence_accuracy' else 1
            unit=' (%)' if scale==100 else ''
            name=metric.replace('correspondence_accuracy','candidate accuracy').replace('positive_similarity','positive cosine').replace('hardest_negative_similarity','hardest-negative cosine').replace('mean_margin','correspondence margin')
            lo,hi=np.array(m['paired_delta_ci95'])*scale
            lines.append(f"| {labels} {name}{unit} | {m['initial']*scale:.3f} | {m['adapted']*scale:.3f} | {m['delta']*scale:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    retention=result['synthetic_retention']
    lines+=['',f"Synthetic calibration accuracy: {100*retention['initial_accuracy']:.3f}% -> {100*retention['adapted_accuracy']:.3f}%",
            f"Synthetic drop: {100*retention['drop']:.3f}pp (maximum allowed3pp)",
            'Gate checks: '+str(result['checks']), 'Gate2: '+result['status'],
            'Optimizer/LR/curriculum/mixture/splits/geometry/selection/protected-data/HPatches policies: unchanged.',
            '============================================================']
    return '\n'.join(lines)+'\n'
