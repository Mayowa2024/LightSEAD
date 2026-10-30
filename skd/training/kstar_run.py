"""Conservative 20k-update K* experiment, internal calibration only."""
from collections import Counter,defaultdict
import copy
import csv
import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time

import numpy as np
import torch
from torch.optim import AdamW

from skd.data.se3_cache import atomic_json,atomic_write,hash_file,digest
from skd.kstar_corpus.generation import forbid_harris
from skd.kstar_corpus.transforms import apply_recipe,apply_appearance
from skd.viewpoint.transforms import warp_image_and_mask
from skd.training.kstar_data import CorpusDataset,CLASSES,calibration_subset,uniform_indices,loader
from skd.training.kstar_engine import (initialize,model_summary,frozen_state,check_frozen,
    grouped_forward,update,save_checkpoint,restore_checkpoint,disk_guard,DiskGuardStop)
from skd.training.kstar_evaluation import evaluate,visual_audit
from skd.training.v_trainer import state_hash,rng_state,restore_rng

ROOT=Path(__file__).resolve().parents[2]
CORPUS=ROOT/'outputs/kstar_distillation_v1/full_mixed_corpus_no_harris'
OUT=ROOT/'outputs/kstar_distillation_v1/training/KSTAR_V1_HEAD_ONLY'
K_PATH=ROOT/'outputs/k_training/best_k.pt'
K_SHA='b6102bca8e1d6eba4d86178367af9f1220b640c9cea59844f2a305ed77d38779'
REUSE={
    'model':'train.SKDKModel: unchanged SKDEncoder + KHead, strict original state keys; no V/A instantiated',
    'initialization':'outputs/k_training/best_k.pt, immutable SHA256 '+K_SHA,
    'preprocessing':'skd.data.v_training_dataset.load_network_image -> existing load_manifest_image / resize_geometry, RGB float32 [0,1], max960/no upscale',
    'soft_balanced_BCE':'skd.losses.skd_loss.KLoss: target>=0.05 foreground, equal 0.5 region means; single-present-region fallback; add empty-region zero for disjoint K* masks',
    'sparse_targets':'skd.kstar_corpus.targets.render_centres: sigma1.5/radius4/fractional centres/MAX; correction support uses positive rendered patch, before 0.05 foreground split',
    'recipes':'skd.kstar_corpus.transforms.apply_recipe / apply_appearance and existing warp_image_and_mask, stored parameters/seeds only',
    'corpus_schema':'skd.kstar_corpus.io.validate and existing NPZ-in-TAR arrays; hash-check each compressed sample on read',
    'protected_data':'skd.kstar_corpus.inventory.guard_source, source-map ancestry and forbidden path/content registries',
    'postprocessing':'skd.utils.nms.extract_keypoints threshold0.65/NMS1/no Top-K; eval-only truncate sorted detections to baseline count',
    'checkpoint_AMP':'existing atomic_write, state_hash, rng_state/restore_rng, finite_optimizer; K-specific update adapts production V overflow policy (5 backoffs, same batch, successful updates only), no K gradient clipping',
    'sampling':'new exact sample-uniform permutation stream. Explicit Phase2B request overrides corpus target-index suggested sampling unit. Every sampled record renders all of its own valid centres with MAX; no correspondence-row SGD.',
    'hood':'existing hood exclusions clip real-4Seasons correction support; outside correction support still preserves original soft K per requested mask priority',
}


def setup_runtime():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(4)
    import cv2
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def directories(out=OUT):
    out=Path(out)
    for p in ('checkpoints','logs','summaries','visual_audit'): (out/p).mkdir(parents=True,exist_ok=True)
    return out


def write_status(out,status,**fields):
    atomic_json(out/'status.json',dict(status=status,experiment='KSTAR_V1_HEAD_ONLY',
        max_updates=20000,updated_unix=time.time(),external_validation_used=False,**fields))


def csv_add(path,row):
    path=Path(path);exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if not exists:w.writeheader()
        w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})
        f.flush()


def reconcile_logs(out,step):
    for p in (out/'logs').glob('*.csv'):
        with p.open() as f:r=csv.DictReader(f);fields=r.fieldnames;rows=[x for x in r if int(x['step'])<=step]
        def write(stream):
            import io
            text=io.TextIOWrapper(stream,encoding='utf-8',newline='');w=csv.DictWriter(text,fieldnames=fields)
            w.writeheader();w.writerows(rows);text.flush();text.detach()
        atomic_write(p,write)


def code_hashes():
    files=sorted((ROOT/'skd/training').glob('kstar_*.py'))+[ROOT/'skd/tools/train_kstar_head_only.py']
    return {str(p):hash_file(p) for p in files}


def verify_inputs(preflight,check_shards=False):
    for group in ('manifests','immutable_files','source_code'):
        for path,sha in preflight[group].items():
            if hash_file(path)!=sha:raise ValueError('Immutable input/hash mismatch: '+path)
    if check_shards:
        for path,sha in preflight['shards'].items():
            if hash_file(path)!=sha:raise ValueError('Corpus shard changed: '+path)


def prepare(out=OUT):
    out=directories(out);disk_guard(out)
    write_status(out,'PREPARING',step=0,training_performed=False)
    if json.loads((CORPUS/'status.json').read_text())['status']!='COMPLETE':raise ValueError('Incomplete corpus')
    integrity=json.loads((CORPUS/'summaries/split_integrity.json').read_text())
    if integrity['status']!='PASS' or integrity['harris_positives']!=0 or integrity['protected_data_used']:
        raise ValueError('Corpus integrity gate failed')
    cfg=json.loads((CORPUS/'config.json').read_text())
    hashes=dict(manifests={str(p):hash_file(p) for p in (CORPUS/'manifests').glob('*samples.csv.gz')},
        immutable_files={**cfg['teacher']['checkpoints'],str(CORPUS/'config.json'):hash_file(CORPUS/'config.json'),
            str(CORPUS/'source_map/sources.jsonl.gz'):hash_file(CORPUS/'source_map/sources.jsonl.gz'),
            str(CORPUS/'source_map/forbidden.json'):hash_file(CORPUS/'source_map/forbidden.json')},
        source_code=dict(cfg['source_code']),shards={})
    for p in sorted((CORPUS/'shards').glob('*.complete.json')):
        marker=json.loads(p.read_text());tar=p.with_name(marker['shard_id']+'.tar')
        if not marker['complete'] or hash_file(tar)!=marker['sha256']:raise ValueError('Corrupt corpus shard')
        hashes['shards'][str(tar)]=marker['sha256'];hashes['shards'][str(p)]=hash_file(p)
    verify_inputs(hashes)
    train=CorpusDataset(CORPUS,'train');cal=CorpusDataset(CORPUS,'calibration')
    if {r['lineage_group'] for r in train.rows}&{r['lineage_group'] for r in cal.rows}:raise ValueError('Lineage leakage')
    if {r['sample_id'] for r in train.rows}&{r['sample_id'] for r in cal.rows}:raise ValueError('Sample leakage')
    indices=calibration_subset(cal.rows)
    subset=dict(seed=42,count=len(indices),indices=indices,sample_ids=[cal.rows[i]['sample_id'] for i in indices],
                strata=dict(Counter(r['dataset']+'|'+r['supervision_family'] for r in [cal.rows[i] for i in indices])))
    atomic_json(out/'summaries/calibration_subset.json',subset)
    census={split:dict(samples=len(ds),families=dict(Counter(r['supervision_family'] for r in ds.rows)),
        domains=dict(Counter(r['dataset'] for r in ds.rows)),empty=sum(int(r['valid_correspondences'])==0 for r in ds.rows))
        for split,ds in [('train',train),('calibration',cal)]}
    atomic_json(out/'summaries/sampler_summary.json',dict(corpus=census,sampler='Uniform shuffled corpus samples; seed42; no per-correspondence weighting',
        frequent_calibration=subset['strata'],dominant_family_warning=False))
    hashes.update(corpus_counts=integrity,train_samples=len(train),calibration_samples=len(cal),
                  reuse=REUSE,code=code_hashes())
    atomic_json(out/'summaries/input_audit.json',hashes)
    atomic_json(out/'summaries/disk_summary.json',dict(free_bytes=shutil.disk_usage(out).free,
        hard_minimum_bytes=5*1024**3,estimated_new_storage_upper_bytes=200*1024**2,
        rationale='Only best/last small encoder+K models/optimizer/scaler, JSON/CSV logs and fixed calibration overlay PNGs; no corpus/image/feature regeneration cache'))
    (out/'KSTAR_V1_HEAD_ONLY_REPORT.md').write_text('# KSTAR_V1_HEAD_ONLY\n\nPreparation in progress; no main-run result yet.\n\n'+
        '\n'.join(f'- **{k}**: {v}' for k,v in REUSE.items())+'\n')
    print('Prepared immutable corpus, samples:',census,flush=True)
    return train,cal,indices


def new_components(device):
    student,teacher=initialize(K_PATH,K_SHA,device)
    summary=model_summary(student,teacher)
    optimizer=AdamW(student.k_head.parameters(),lr=1e-4,weight_decay=0.,betas=(.9,.999),eps=1e-8)
    scaler=torch.amp.GradScaler('cuda',enabled=str(device).startswith('cuda'),init_scale=1024.)
    return student,teacher,optimizer,scaler,summary


def select_tiny(train):
    chosen=[]
    for family in ('REAL_SE3','APPEARANCE','HOMOGRAPHY_APPEARANCE','SE3_APPEARANCE'):
        candidates=[i for i,r in enumerate(train.rows) if r['supervision_family']==family]
        candidates.sort(key=lambda i:digest([42,'overfit',train.rows[i]['sample_id']]))
        picked=None
        for i in candidates[:50]:
            s=train[i]
            if (s['classes']=='KVA_GT_MISS').any():picked=i;break
        if picked is None:raise ValueError('No tiny-subset GT-miss support')
        chosen.append(picked)
    return chosen


@torch.no_grad()
def sanity_metrics(student,teacher,samples,device):
    result=defaultdict(list)
    for s in samples:
        im=s['image'][None].to(device);z=student(im).float();tz=teacher(im).float()
        p=z.sigmoid();t=tz.sigmoid();mask=s['mask'][None].to(device)
        result['outside_mean_probability_difference'].append(float((p-t)[~mask].abs().mean()) if (~mask).any() else 0.)
        result['correction_mean_probability'].append(float(p[mask].mean()) if mask.any() else 0.)
        xy=s['centres'][s['classes']=='KVA_GT_MISS']
        if len(xy):
            ij=np.rint(xy).astype(int);ij[:,0]=ij[:,0].clip(0,z.shape[-1]-1);ij[:,1]=ij[:,1].clip(0,z.shape[-2]-1)
            result['GT_miss_centre_mean_probability'].append(float(p[0,0,ij[:,1],ij[:,0]].mean()))
    return {k:float(np.mean(v)) for k,v in result.items()}


def preflight(out=OUT):
    out=directories(out)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: use approved unsandboxed CUDA execution')
    if not (out/'summaries/input_audit.json').exists():prepare(out)
    audit=json.loads((out/'summaries/input_audit.json').read_text());verify_inputs(audit)
    if code_hashes()!=audit['code']:raise ValueError('Trainer source changed after preparation; redo prepare before training')
    train=CorpusDataset(CORPUS,'train');tiny_ids=select_tiny(train);tiny=[train[i] for i in tiny_ids]
    write_status(out,'MEMORY_PROFILING',step=0,training_performed=False)
    student,teacher,opt,scaler,summary=new_components('cuda');frozen=frozen_state(student,teacher)
    print('MODEL',summary,flush=True)
    atomic_json(out/'summaries/model_summary.json',summary)
    # Profile real worst-case spatial size, then actual heterogeneous corpus batches.
    # A frozen encoder still has full-resolution activations; never reduce resolution.
    profile=[];selected=0;total=torch.cuda.get_device_properties(0).total_memory
    synthetic=dict(image=torch.zeros(3,960,960),target=torch.zeros(1,960,960),mask=torch.zeros(1,960,960,dtype=torch.bool))
    synthetic['target'][0,476:485,476:485]=.3;synthetic['mask'][0,476:485,476:485]=True
    for batch in (1,2,4,8,12,16):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss=grouped_forward(student,teacher,[synthetic]*batch,'cuda',True)['loss']
                loss.backward();del loss
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated();free,_=torch.cuda.mem_get_info()
            safe=peak<=.80*total and free>=1024**3
            profile.append(dict(batch_size=batch,peak_allocated_bytes=peak,free_bytes=free,safe=safe))
            print('MEMORY',profile[-1],flush=True)
            if safe:selected=batch
            else:break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True);torch.cuda.empty_cache();profile.append(dict(batch_size=batch,OOM=True,safe=False));break
    if not selected:raise RuntimeError('No safe 960x960 GPU batch')
    del student,teacher,opt,scaler;torch.cuda.empty_cache()
    student,teacher,opt,scaler,summary=new_components('cuda');frozen=frozen_state(student,teacher)
    torch.cuda.reset_peak_memory_stats()
    first_batches=list(uniform_indices(len(train),0,3,selected))
    for ids in first_batches:
        samples=[train[i] for i in ids]
        m,n,events=update(student,teacher,samples,opt,scaler,'cuda',frozen)
    check_frozen(student,teacher,frozen)
    gpu=dict(name=torch.cuda.get_device_name(0),batch_size=selected,total_memory_bytes=total,
        profiles=profile,actual_batches_profiled=3,actual_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        amp='float16 autocast, FP32 BCE reductions, GradScaler init1024; at most5 overflow retries; no successful-step increment on skip',
        shape_policy='Stack exact equal H/W within a uniform logical batch; no padding/cropping/shape-weighted sampling')
    atomic_json(out/'summaries/memory_profile.json',gpu)
    # Actual CUDA/AMP resume must reproduce the next update bit-for-bit too.
    resume_cfg=dict(lr=1e-4,batch_size=selected,corpus_manifest_hash=audit['manifests'])
    probe=out/'summaries/resume_probe.pt'
    save_checkpoint(probe,student,opt,scaler,3,resume_cfg,{},frozen)
    resume_batch=[train[i] for i in first_batches[0]]
    update(student,teacher,resume_batch,opt,scaler,'cuda',frozen)
    expected=state_hash(student.state_dict());expected_scale=scaler.state_dict()
    restore_checkpoint(probe,student,opt,scaler,resume_cfg,frozen,'cuda')
    update(student,teacher,resume_batch,opt,scaler,'cuda',frozen)
    assert state_hash(student.state_dict())==expected and scaler.state_dict()==expected_scale
    probe.unlink()
    atomic_json(out/'summaries/cuda_resume.json',dict(status='PASS',model_bit_exact=True,scaler_exact=True,
        sampler_resume='successful-update index, no prefetch position',next_update_same_batch=True))
    # Recipe and label regeneration on all present synthetic families.
    regeneration=[]
    for family in ('HOMOGRAPHY','APPEARANCE','HOMOGRAPHY_APPEARANCE','SE3_APPEARANCE'):
        i=next(i for i,r in enumerate(train.rows) if r['supervision_family']==family)
        s=train[i];t=train[i]
        assert torch.equal(s['image'],t['image']) and torch.equal(s['target'],t['target']) and torch.equal(s['mask'],t['mask'])
        np.testing.assert_array_equal(s['centres'],t['centres'])
        recipe=s['meta']['target_recipe']
        if recipe.get('appearance'):
            from skd.data.v_training_dataset import load_network_image
            base=load_network_image(s['meta']['target_image'])[0]
            if recipe.get('homography'):base,_=warp_image_and_mask(base,np.array(recipe['homography']['H_network']))
            _,actual=apply_appearance(base,recipe['appearance'])
            assert actual==recipe['appearance']['legacy_parameters']
        regeneration.append(dict(family=family,sample_id=s['meta']['sample_id'],status='PASS'))
    atomic_json(out/'summaries/regeneration.json',regeneration)
    # Start both gates fresh: neither smoke nor overfit is the main initialization.
    del student,teacher,opt,scaler;torch.cuda.empty_cache()
    student,teacher,opt,scaler,_=new_components('cuda');frozen=frozen_state(student,teacher)
    write_status(out,'SMOKE_20',step=0,training_performed=True)
    smoke=[]
    for step,ids in enumerate(uniform_indices(len(train),0,20,selected),1):
        m,n,events=update(student,teacher,[train[i] for i in ids],opt,scaler,'cuda',frozen)
        smoke.append(dict(step=step,**m,gradient_norm=n,overflows=events));check_frozen(student,teacher,frozen)
        if step%5==0:print('SMOKE',smoke[-1],flush=True)
    atomic_json(out/'summaries/smoke_20.json',dict(status='PASS',updates=smoke,main_weights_reused=False))
    del student,teacher,opt,scaler;torch.cuda.empty_cache()
    student,teacher,opt,scaler,_=new_components('cuda');frozen=frozen_state(student,teacher)
    before=sanity_metrics(student,teacher,tiny,'cuda');initial=grouped_forward(student,teacher,tiny,'cuda',False)
    initial_loss={k:float(v.detach()) for k,v in initial.items()};del initial
    overfit=[];write_status(out,'OVERFIT_200',step=0,training_performed=True)
    for step in range(1,201):
        m,n,events=update(student,teacher,tiny,opt,scaler,'cuda',frozen)
        if step%20==0:
            overfit.append(dict(step=step,**m,gradient_norm=n));print('OVERFIT',overfit[-1],flush=True)
            write_status(out,'OVERFIT_200',step=step,training_performed=True)
    after=sanity_metrics(student,teacher,tiny,'cuda');check_frozen(student,teacher,frozen)
    gate=dict(status='PASS',before=before,after=after,initial_loss=initial_loss,updates=overfit,
        sample_ids=[s['meta']['sample_id'] for s in tiny],
        criterion='GT-miss centre probability rises by >0.001; corrective loss decreases; outside-correction mean |P_student-P_K| <0.05; no frozen/gradient violations',
        selected_lr=1e-4,optimizer='AdamW',weight_decay=0.,betas=[.9,.999],scheduler=None,
        lr_reason='Conservative 10x reduction from historical1e-3, no hyperparameter sweep; accept only if bounded smoke/overfit passes; main starts fresh original K',main_weights_reused=False)
    if not (after['GT_miss_centre_mean_probability']>before['GT_miss_centre_mean_probability']+.001 and
            overfit[-1]['corrective_loss']<initial_loss['corrective_loss'] and
            after['outside_mean_probability_difference']<.05):gate['status']='FAILED'
    atomic_json(out/'summaries/overfit_200.json',gate)
    atomic_json(out/'summaries/loss_summary.json',dict(objective='L_preserve_K + 1.0 * L_corrective',
        reuse=REUSE['soft_balanced_BCE'],sigma=1.5,radius=4,overlap='MAX',
        correction_support='all positive renderer patch pixels, clipped by existing real-4Seasons hood exclusion',
        preservation_support='exact Boolean complement of correction mask; unknown pixels receive detached soft K, never hard-zero GT',
        provenance_weights='equal; no numeric class weights; point-centre BCE diagnostics only',
        teacher_self_minimum='balanced soft-target entropy, not zero; gradient zero when student logits equal teacher logits',
        overfit_gate=gate['status']))
    if gate['status']!='PASS':
        write_status(out,'PREFLIGHT_GATE_FAILED',step=0,training_performed=True)
        raise RuntimeError('Scientific overfit/sanity gate failed; main run not launched')
    verify_inputs(audit)
    atomic_json(out/'summaries/preflight.json',dict(status='PASS',batch_size=selected,selected_lr=1e-4,
        code=code_hashes(),corpus_manifest_hash=audit['manifests'],smoke_updates=20,overfit_updates=200))
    write_status(out,'READY_FOR_BASELINE',step=0,training_performed=True)
    print('PREFLIGHT PASS',gpu,'OVERFIT',before,after,flush=True)


def config_for(out):
    pre=json.loads((out/'summaries/preflight.json').read_text())
    if pre['status']!='PASS' or pre['code']!=code_hashes():raise ValueError('Preflight/code mismatch')
    return dict(experiment='KSTAR_V1_HEAD_ONLY',seed=42,max_updates=20000,batch_size=pre['batch_size'],
        lr=pre['selected_lr'],optimizer='AdamW',weight_decay=0.,betas=[.9,.999],eps=1e-8,scheduler=None,
        lambda_corr=1.,sigma=1.5,radius=4,foreground_threshold=.05,positive_weight=.5,negative_weight=.5,
        amp=True,init_scale=1024.,workers=2,evaluate_every=1000,full_at=[0,5000,10000,20000],
        checkpoint_every=100,log_every=25,checkpoint_policy=['best.pt','last.pt'],
        min_free_bytes=5*1024**3,preprocessing='max960/no upscale, RGB[0,1], no new crop or padding',
        threshold=.65,nms_radius=1,top_k=None,count_match='truncate after fixed-threshold NMS to target-image original K count',
        K_checkpoint=str(K_PATH),K_sha256=K_SHA,corpus_manifest_hash=pre['corpus_manifest_hash'],code=pre['code'],
        failure_policy=dict(catastrophic_count_matched_drop_pp=20.,catastrophic_relative_drop=.5,
            detection_explosion_ratio=3.,explosion_requires_two_rising_early_evaluations=True),
        unit='sample uniform, permuted without replacement within epoch',external_validation=False)


def log_calibration(out,step,kind,result):
    path=out/'logs'/('full_calibration_metrics.csv' if kind in ('full','best_full') else 'calibration_metrics.csv')
    for family,m in result['metrics'].items():
        csv_add(path,dict(step=step,kind=kind,family=family,selection_score=result['selection_score'],
            samples=m['samples'],points=m['points'],native_2=m['native_recall_2'],native_5=m['native_recall_5'],native_10=m['native_recall_10'],
            matched_2=m['matched_recall_2'],matched_5=m['matched_recall_5'],matched_10=m['matched_recall_10'],
            mean_detections=m['native_mean_detections'],retention_2=m['retention_2'],retention_5=m['retention_5'],
            K_REPEAT_5=m['native_K_REPEAT_recall_5'],KVA_RESCUE_5=m['native_KVA_RESCUE_recall_5'],
            KVA_GT_MISS_2=m['native_KVA_GT_MISS_recall_2'],KVA_GT_MISS_5=m['native_KVA_GT_MISS_recall_5'],
            matched_KVA_GT_MISS_5=m['matched_KVA_GT_MISS_recall_5'],loss=result['losses']['loss'],
            preserve_loss=result['losses']['preserve_loss'],corrective_loss=result['losses']['corrective_loss'],
            provenance_centre_BCE=result['provenance_centre_BCE']))


def choose_visuals(dataset):
    chosen=[]
    for family in ('REAL_SE3','APPEARANCE','HOMOGRAPHY_APPEARANCE','SE3_APPEARANCE'):
        candidates=[i for i,r in enumerate(dataset.rows) if r['supervision_family']==family]
        candidates.sort(key=lambda i:digest([42,'visual',dataset.rows[i]['sample_id']]))
        best=max(candidates[:30],key=lambda i:len(set(dataset.entry(i)[1]['primary_class'].tolist())))
        chosen.append(best)
    return chosen


def run(out=OUT):
    out=directories(out);cfg=config_for(out)
    if (out/'best_checkpoint_frozen.json').exists():
        marker=json.loads((out/'best_checkpoint_frozen.json').read_text())
        assert hash_file(out/'checkpoints/best.pt')==marker['sha256']
        print('Already COMPLETE and frozen; no additional training.',flush=True);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    audit=json.loads((out/'summaries/input_audit.json').read_text());verify_inputs(audit,check_shards=True)
    disk_guard(out)
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=cfg:raise ValueError('Existing run configuration differs')
    atomic_json(out/'config.json',cfg)
    (out/'KSTAR_V1_HEAD_ONLY_REPORT.md').write_text('# KSTAR_V1_HEAD_ONLY\n\n'
        'The internal-only baseline/training pipeline is running. Read status.json for the live stage. '
        'No completed-main-run results or external validation are claimed yet.\n\n'
        '## Frozen configuration\n\n```json\n'+json.dumps(cfg,indent=2)+'\n```\n\n## Reuse map\n\n'+
        '\n'.join(f'- **{k}**: {v}' for k,v in REUSE.items())+'\n')
    train=CorpusDataset(CORPUS,'train');cal=CorpusDataset(CORPUS,'calibration')
    subset=json.loads((out/'summaries/calibration_subset.json').read_text());frequent=subset['indices']
    assert [cal.rows[i]['sample_id'] for i in frequent]==subset['sample_ids']
    visuals=choose_visuals(cal)
    student,teacher,opt,scaler,summary=new_components('cuda');frozen=frozen_state(student,teacher)
    best_score=None;best_step=0;step=0;composition=Counter();loss_window=[];samples_seen=0
    def frozen_check():
        check_frozen(student,teacher,frozen);verify_inputs(audit)
    def calibrate(at,kind,indices):
        def progress(n,total):
            disk_guard(out)
            write_status(out,'CALIBRATING',step=at,calibration_kind=kind,calibration_completed=n,
                calibration_total=total,training_performed=at>0,best_step=best_step,best_score=best_score)
            if n%1000==0 or n==total:print('CALIBRATION',kind,at,n,'/',total,flush=True)
        write_status(out,'CALIBRATING',step=at,calibration_kind=kind,calibration_completed=0,
            calibration_total=len(indices),training_performed=at>0)
        result=evaluate(student,teacher,cal,indices,'cuda',cfg['batch_size'],cfg['workers'],progress)
        frozen_check();atomic_json(out/'summaries'/f'calibration_{kind}_step{at:05d}.json',result)
        log_calibration(out,at,kind,result)
        print('EVALUATED',kind,at,'selection',result['selection_score'],'native@5',result['metrics']['all']['native_recall_5'],flush=True)
        return result
    def bundle():
        return dict(selection=latest,best_score=best_score,best_step=best_step,composition=dict(composition),
            samples_seen=samples_seen,previous_count_ratio=previous_count_ratio,baseline_subset=baseline_subset['selection_score'])
    candidates=[]
    for name in ('last.pt','best.pt'):
        path=out/'checkpoints'/name
        if path.exists():
            payload=torch.load(path,map_location='cpu',weights_only=False);candidates.append((payload['step'],name))
    if candidates:
        _,name=max(candidates)
        saved=restore_checkpoint(out/'checkpoints'/name,student,opt,scaler,cfg,frozen,'cuda')
        step=saved['step'];state=saved['calibration_metrics'];latest=state['selection']
        best_score=state['best_score'];best_step=state['best_step'];composition=Counter(state['composition']);samples_seen=state['samples_seen']
        previous_count_ratio=state['previous_count_ratio'];reconcile_logs(out,step)
        baseline_subset=json.loads((out/'summaries/calibration_subset_step00000.json').read_text())
        print('RESUMED',name,'step',step,flush=True)
    else:
        previous_count_ratio=1.
        latest=calibrate(0,'subset',frequent);baseline_subset=latest
        best_score=list(latest['selection_score']);best_step=0
        visual_audit(student,teacher,cal,visuals,'cuda',out/'visual_audit/step00000')
        baseline=calibrate(0,'full',list(range(len(cal))))
        for family,m in baseline['metrics'].items():
            assert all(m[f'native_{t}']==m[f'baseline_{t}'] for t in (2,5,10)), 'Initialized student differs from frozen K'
        save_checkpoint(out/'checkpoints/best.pt',student,opt,scaler,0,cfg,bundle(),frozen)
        save_checkpoint(out/'checkpoints/last.pt',student,opt,scaler,0,cfg,bundle(),frozen)
    started=time.monotonic();stop_requested=False;finalizing=False
    def request_stop(signum,frame):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    try:
        # A crash during a scheduled full evaluation must not silently skip it
        # when the optimizer checkpoint at that step is resumed.
        if step in cfg['full_at'] and not (out/'summaries'/f'calibration_full_step{step:05d}.json').exists():
            calibrate(step,'full',list(range(len(cal))))
        batches=uniform_indices(len(train),step,cfg['max_updates'],cfg['batch_size'])
        for samples in loader(train,batches=batches,workers=cfg['workers']):
            if stop_requested:
                save_checkpoint(out/'checkpoints/last.pt',student,opt,scaler,step,cfg,bundle(),frozen)
                write_status(out,'STOPPED_RESUMABLE',step=step,training_performed=step>0);return
            disk_guard(out)
            metrics,norm,overflows=update(student,teacher,samples,opt,scaler,'cuda',frozen);step+=1
            samples_seen+=len(samples);loss_window.append(metrics)
            for s in samples:
                for field in ('dataset','supervision_family','geometry_difficulty','appearance_difficulty'):
                    composition[field+'|'+s['meta'][field]]+=1
                composition['persistent_centres']+=len(s['centres'])
                for cls in CLASSES:composition['provenance|'+cls]+=int((s['classes']==cls).sum())
            for e in overflows:csv_add(out/'logs/amp_events.csv',dict(step=step,**e))
            if step%cfg['log_every']==0:
                from skd.training.kstar_loss import centre_losses
                with torch.no_grad():
                    centre_bce=defaultdict(list)
                    for s in samples:
                        z=student(s['image'][None].to('cuda'))
                        for k,v in centre_losses(z,[s]).items():
                            if v is not None:centre_bce[k].append(v)
                mean={k:float(np.mean([r[k] for r in loss_window])) for k in metrics};loss_window=[]
                record=dict(step=step,**mean,learning_rate=cfg['lr'],gradient_norm=norm,samples_seen=samples_seen,
                    batch_size=len(samples),persistent_centres=sum(len(s['centres']) for s in samples),
                    K_REPEAT=sum(int((s['classes']=='K_REPEAT').sum()) for s in samples),
                    KVA_RESCUE=sum(int((s['classes']=='KVA_RESCUE').sum()) for s in samples),
                    KVA_GT_MISS=sum(int((s['classes']=='KVA_GT_MISS').sum()) for s in samples),
                    correction_mask_fraction=float(np.mean([s['mask'].float().mean().item() for s in samples])),
                    provenance_centre_BCE={k:float(np.mean(v)) for k,v in centre_bce.items()},
                    amp_scale=scaler.get_scale(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
                csv_add(out/'logs/train_metrics.csv',record)
                csv_add(out/'logs/batch_composition.csv',dict(step=step,samples_seen=samples_seen,
                    batch=[dict(sample_id=s['meta']['sample_id'],dataset=s['meta']['dataset'],family=s['meta']['supervision_family'],
                        geometry=s['meta']['geometry_difficulty'],appearance=s['meta']['appearance_difficulty']) for s in samples],
                    cumulative=dict(composition)))
                check_frozen(student,teacher,frozen)
                print('TRAIN',step,'/',cfg['max_updates'],mean,flush=True)
                write_status(out,'TRAINING',step=step,training_performed=True,**mean,best_step=best_step,
                    best_score=best_score,samples_seen=samples_seen,elapsed_training_seconds=time.monotonic()-started)
            if step%cfg['checkpoint_every']==0:
                frozen_check();save_checkpoint(out/'checkpoints/last.pt',student,opt,scaler,step,cfg,bundle(),frozen)
            if step%cfg['evaluate_every']==0:
                latest=calibrate(step,'subset',frequent)
                score=list(latest['selection_score'])
                ratio=latest['metrics']['all']['native_mean_detections']/latest['metrics']['all']['baseline_mean_detections']
                if step<=2000 and ratio>3 and previous_count_ratio>3 and ratio>previous_count_ratio:
                    raise RuntimeError('DETECTION_EXPLOSION_STOP: >3x baseline at two rising early evaluations')
                if score[0]<baseline_subset['selection_score'][0]-20 or score[0]<.5*baseline_subset['selection_score'][0]:
                    raise RuntimeError('CALIBRATION_CATASTROPHIC_DEGRADATION')
                previous_count_ratio=ratio
                if tuple(score)>tuple(best_score):
                    best_score=score;best_step=step
                    save_checkpoint(out/'checkpoints/best.pt',student,opt,scaler,step,cfg,bundle(),frozen)
                save_checkpoint(out/'checkpoints/last.pt',student,opt,scaler,step,cfg,bundle(),frozen)
                if step in cfg['full_at']:calibrate(step,'full',list(range(len(cal))))
        visual_audit(student,teacher,cal,visuals,'cuda',out/'visual_audit/step20000')
        finalizing=True
        saved=torch.load(out/'checkpoints/best.pt',map_location='cuda',weights_only=False)
        student.load_state_dict(saved['student']);frozen_check()
        best_full=calibrate(best_step,'best_full',list(range(len(cal))))
        visual_audit(student,teacher,cal,visuals,'cuda',out/'visual_audit/best')
        verify_inputs(audit,check_shards=True)
        integrity=dict(status='PASS',encoder_changed=False,frozen_K_changed=False,V_A_changed=False,
            V_A_instantiated=False,harris_positives=0,teacher_coordinates_as_labels=False,
            protected_external_validation_used=False,corpus_modified=False,disk_guard='PASS',
            frozen_encoder_hash=frozen['encoder'],frozen_teacher_hash=frozen['teacher'],
            successful_updates=step,best_step=best_step,free_disk_bytes=shutil.disk_usage(out).free)
        atomic_json(out/'summaries/integrity.json',integrity)
        dominant={k:v/samples_seen for k,v in composition.items() if k.startswith('supervision_family|') and v/samples_seen>.5}
        atomic_json(out/'summaries/observed_sampler.json',dict(samples_seen=samples_seen,composition=dict(composition),
            families_exceeding_50_percent=dominant,warning=bool(dominant)))
        final_report(out,cfg,best_step,best_full,integrity)
        atomic_json(out/'best_checkpoint_frozen.json',dict(path=str(out/'checkpoints/best.pt'),
            sha256=hash_file(out/'checkpoints/best.pt'),best_step=best_step,selection_score=best_score,
            selection='Fixed internal2048 subset only',full_internal_calibration=best_full,
            external_validation_permitted_automatically=False))
        write_status(out,'COMPLETE',step=step,best_step=best_step,best_score=best_score,training_performed=True)
    except Exception as e:
        # During finalization, student has best-step weights while optimizer and
        # sampler still belong to 20k. Preserve the coherent existing last.pt.
        checkpoint_error=None
        if not finalizing:
            try:save_checkpoint(out/'checkpoints/last.pt',student,opt,scaler,step,cfg,bundle(),frozen)
            except Exception as save_error:checkpoint_error=repr(save_error)
        write_status(out,'DISK_GUARD_STOP' if isinstance(e,DiskGuardStop) else 'FAILED',step=step,
            error=repr(e),training_performed=step>0,best_step=best_step,checkpoint_save_error=checkpoint_error)
        raise


def final_report(out,cfg,best_step,best,integrity):
    baseline=json.loads((out/'summaries/calibration_full_step00000.json').read_text())
    bm=baseline['metrics']['all'];km=best['metrics']['all']
    lines=['============================================================','SKD K* — KSTAR_V1_HEAD_ONLY',
        '============================================================','Training completed: YES','Maximum updates: 20,000',f'Best step: {best_step}',
        '', 'MODEL',f'Initialization: {K_PATH} (SHA256 {K_SHA})','Encoder frozen: YES',
        'Trainable parameters: '+str(json.loads((out/'summaries/model_summary.json').read_text())['trainable_parameters']),
        '', 'LOSS','Objective: frozen-K soft preservation + GT corrective persistence; disjoint masks',
        'lambda_corr: 1.0; sigma:1.5; radius:4; foreground threshold:0.05; equal foreground/background region means',
        'Harris supervision: NONE','Teacher coordinates used as labels: NO','', 'TRAINING',
        f'Optimizer: AdamW; LR:{cfg["lr"]}; weight_decay:0; betas:(0.9,0.999); eps:1e-8; scheduler:none',
        f'Batch size: {cfg["batch_size"]}; AMP: float16 forward / FP32 BCE / GradScaler',
        f'GPU: {torch.cuda.get_device_name(0)}',f'Peak memory bytes: {torch.cuda.max_memory_allocated()}',
        '', '| Full internal calibration | Baseline K | Best K* |','|---|---:|---:|']
    for label,key in [('Native @2','native_recall_2'),('Native @5','native_recall_5'),('Native @10','native_recall_10'),
        ('Mean detections','native_mean_detections'),('Count-matched @2','matched_recall_2'),('Count-matched @5','matched_recall_5'),
        ('Count-matched @10','matched_recall_10'),('KVA_GT_MISS recovery @2','native_KVA_GT_MISS_recall_2'),
        ('KVA_GT_MISS recovery @5','native_KVA_GT_MISS_recall_5')]:
        lines.append(f'| {label} | {bm[key]:.6f} | {km[key]:.6f} |')
    lines+=['','PROVENANCE @5','| Class | Baseline K | K* native | K* count-matched |','|---|---:|---:|---:|']
    for p in CLASSES:lines.append(f'| {p} | {bm["native_"+p+"_recall_5"]:.6f} | {km["native_"+p+"_recall_5"]:.6f} | {km["matched_"+p+"_recall_5"]:.6f} |')
    lines+=['','FAMILY @5 COUNT-MATCHED','| Family | Baseline K | Best K* |','|---|---:|---:|']
    for family,m in best['metrics'].items():
        if family!='all':lines.append(f'| {family} | {baseline["metrics"][family]["matched_recall_5"]:.6f} | {m["matched_recall_5"]:.6f} |')
    ratio=km['native_mean_detections']/bm['native_mean_detections']
    improves=best['selection_score'][0]>baseline['selection_score'][0]
    miss=km['native_KVA_GT_MISS_recall_5']>bm['native_KVA_GT_MISS_recall_5']
    retained=km['retention_5']>=90
    lines+=['','K RETENTION',f'Original-K detections retained @2: {km["retention_2"]:.6f}%',
        f'Original-K detections retained @5: {km["retention_5"]:.6f}%',
        f'Native detection-count ratio to baseline: {ratio:.6f}', '', 'INTEGRITY',json.dumps(integrity,indent=2),
        '', 'CONCLUSION',f'Did K* improve count-matched persistent recall over K? {"YES" if improves else "NO"}',
        f'Did K* improve KVA_GT_MISS recovery? {"YES" if miss else "NO"}',
        f'Did K* retain original K behaviour (>=90% @5 retention)? {"YES" if retained else "NO"}',
        f'Did native detection count inflate substantially (>1.5x)? {"YES" if ratio>1.5 else "NO"}',
        f'Is head-only distillation promising? {"YES" if improves and miss and retained else "NO"}',
        'Recommended next action: '+('external evaluation of frozen checkpoint' if improves and miss and retained else 'review internal loss/retention evidence before a separate new experiment'),
        'No next experiment or external validation was performed.', '', 'REUSE MAP']
    lines.extend(k+': '+v for k,v in REUSE.items())
    text='\n'.join(lines)+'\n'
    (out/'terminal_report.txt').write_text(text);(out/'KSTAR_V1_HEAD_ONLY_REPORT.md').write_text(text)
    atomic_json(out/'files_created.json',dict(code=list(code_hashes()),outputs=[str(p) for p in out.rglob('*') if p.is_file()],corpus_files_modified=[]))
    print(text,flush=True)
