"""Head-only optimization, deterministic resume and frozen-component checks."""
from collections import defaultdict
from contextlib import nullcontext
import copy
import math
from pathlib import Path
import shutil

import torch
from train import SKDKModel
from skd.data.se3_cache import hash_file,atomic_write
from skd.training.v_trainer import state_hash,rng_state,restore_rng,finite_optimizer
from skd.training.kstar_loss import CorrectiveKLoss


class DiskGuardStop(RuntimeError):pass


def disk_guard(path,minimum=5*1024**3):
    if shutil.disk_usage(path).free < minimum:raise DiskGuardStop('DISK_GUARD_STOP: free storage below 5 GiB')


def initialize(checkpoint,expected_hash,device):
    if hash_file(checkpoint)!=expected_hash:raise ValueError('Baseline K checkpoint hash mismatch')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    student=SKDKModel();student.load_state_dict(saved['model_state_dict'],strict=True)
    teacher=copy.deepcopy(student).eval().requires_grad_(False)
    student.encoder.eval().requires_grad_(False)
    student.k_head.train().requires_grad_(True)
    student.to(device);teacher.to(device)
    assert state_hash(student.state_dict())==state_hash(teacher.state_dict())
    return student,teacher


def model_summary(student,teacher):
    trainable=[dict(name=n,shape=list(p.shape),count=p.numel()) for n,p in student.named_parameters() if p.requires_grad]
    assert trainable and all(r['name'].startswith('k_head.') for r in trainable)
    assert not any(p.requires_grad for p in student.encoder.parameters())
    assert not any(p.requires_grad for p in teacher.parameters())
    assert set(student._modules)=={'encoder','k_head'} and set(teacher._modules)=={'encoder','k_head'}
    total=sum(p.numel() for p in student.parameters());trained=sum(r['count'] for r in trainable)
    return dict(total_model_parameters=total,frozen_parameters=total-trained,trainable_parameters=trained,
                trainable=trainable,teacher_parameters=sum(p.numel() for p in teacher.parameters()),
                V_A_instantiated=False)


def frozen_state(student,teacher):
    return dict(encoder=state_hash(student.encoder.state_dict()),teacher=state_hash(teacher.state_dict()))


def check_frozen(student,teacher,expected,hashes=True):
    if any(p.requires_grad or p.grad is not None for p in student.encoder.parameters()):raise RuntimeError('Encoder gradient/parameter violation')
    if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):raise RuntimeError('Frozen K teacher violation')
    if hashes and frozen_state(student,teacher)!=expected:raise RuntimeError('FROZEN_COMPONENT_CHANGED')


def grouped_forward(student,teacher,samples,device,amp):
    """Batch equal shapes only: padding would alter GroupNorm and K preprocessing.

    A logical update remains the equally weighted mean over all shuffled samples,
    regardless of how many exact-resolution groups it requires.
    """
    criterion=CorrectiveKLoss();groups=defaultdict(list)
    for sample in samples:groups[tuple(sample['image'].shape)].append(sample)
    totals={k:None for k in ('loss','preserve_loss','corrective_loss')}
    mean_logits=[];max_logits=[]
    for group in groups.values():
        image=torch.stack([s['image'] for s in group]).to(device)
        target=torch.stack([s['target'] for s in group]).to(device)
        mask=torch.stack([s['mask'] for s in group]).to(device)
        context=torch.amp.autocast('cuda',dtype=torch.float16) if amp else nullcontext()
        with context:
            with torch.no_grad():teacher_logits=teacher(image)
            logits=student(image)
        result=criterion(logits,teacher_logits.float().sigmoid(),target,mask)
        mean_logits.append(logits.detach().float().abs().mean()*(len(group)/len(samples)))
        max_logits.append(logits.detach().float().abs().max())
        for key in totals:
            weighted=result[key]*(len(group)/len(samples))
            totals[key]=weighted if totals[key] is None else totals[key]+weighted
    totals.update(mean_abs_logits=torch.stack(mean_logits).sum(),max_abs_logits=torch.stack(max_logits).max())
    return totals


def update(student,teacher,samples,optimizer,scaler,device,frozen):
    """Reuse V trainer overflow policy: skip, back off, retry the identical batch.

    K metrics and the no-clipping historical K optimizer differ from V, so the
    update loop is K-specific; RNG/checkpoint and finite-optimizer helpers reuse
    the existing production trainer. Only successful updates count toward 20k.
    """
    if not samples or any(s.get('meta',{}).get('split')!='train' for s in samples):
        raise ValueError('Only internal corpus train samples may enter SGD')
    student.k_head.train();student.encoder.eval();teacher.eval()
    overflows=[]
    for attempt in range(5):
        optimizer.zero_grad(set_to_none=True)
        result=grouped_forward(student,teacher,samples,device,scaler.is_enabled())
        scaler.scale(result['loss']).backward();scaler.unscale_(optimizer)
        check_frozen(student,teacher,frozen,hashes=False)
        grads=[p.grad for p in student.k_head.parameters()]
        if any(g is None for g in grads):raise RuntimeError('Missing K-head gradient')
        finite=all(torch.isfinite(g).all().item() for g in grads)
        if not finite:
            if not scaler.is_enabled():raise FloatingPointError('Nonfinite FP32 K gradient')
            before=state_hash(student.state_dict());old=scaler.get_scale()
            scaler.step(optimizer);scaler.update()
            assert state_hash(student.state_dict())==before and scaler.get_scale()<old
            overflows.append(dict(attempt=attempt+1,scale_before=old,scale_after=scaler.get_scale()))
            continue
        norm=math.sqrt(sum(float(g.float().square().sum()) for g in grads))
        if not math.isfinite(norm) or norm<=0:raise FloatingPointError('Invalid K-head gradient norm')
        scaler.step(optimizer);scaler.update();finite_optimizer(optimizer)
        if not all(torch.isfinite(p).all() for p in student.parameters()):raise FloatingPointError('Nonfinite K* weights')
        return {k:float(v.detach()) for k,v in result.items()},norm,overflows
    optimizer.zero_grad(set_to_none=True)
    raise FloatingPointError('AMP_RECOVERY_STOP: five consecutive overflow attempts; no scientific change applied')


def save_checkpoint(path,student,optimizer,scaler,step,config,metrics,frozen):
    if not all(torch.isfinite(p).all().item() for p in student.parameters()):
        raise FloatingPointError('Refusing to overwrite a checkpoint with nonfinite weights')
    if state_hash(student.encoder.state_dict())!=frozen['encoder']:
        raise RuntimeError('Refusing to checkpoint a changed frozen encoder')
    finite_optimizer(optimizer)
    payload=dict(version=1,student=student.state_dict(),optimizer=optimizer.state_dict(),
        scaler=scaler.state_dict(),step=step,config=config,selected_lr=config['lr'],
        calibration_metrics=metrics,rng=rng_state(),frozen=frozen,
        corpus_manifest_hash=config['corpus_manifest_hash'],student_hash=state_hash(student.state_dict()),
        sampler=dict(next_draw=step*config['batch_size'],seed=42))
    atomic_write(Path(path),lambda f:torch.save(payload,f))


def restore_checkpoint(path,student,optimizer,scaler,config,frozen,device):
    payload=torch.load(path,map_location=device,weights_only=False)
    if payload['version']!=1 or payload['config']!=config or payload['frozen']!=frozen:raise ValueError('Resume configuration mismatch')
    if payload['corpus_manifest_hash']!=config['corpus_manifest_hash']:raise ValueError('Manifest changed')
    assert state_hash(payload['student'])==payload['student_hash']
    assert payload['sampler']['next_draw']==payload['step']*config['batch_size']
    student.load_state_dict(payload['student']);optimizer.load_state_dict(payload['optimizer']);scaler.load_state_dict(payload['scaler'])
    restore_rng(payload['rng']);finite_optimizer(optimizer)
    if state_hash(student.encoder.state_dict())!=frozen['encoder']:raise RuntimeError('Checkpoint encoder changed')
    return payload
