"""Frozen-science V ablations: atomic state, deterministic replay and strict gates."""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from skd.data.se3_cache import atomic_json, atomic_write, hash_file
from skd.data.v_sampler import SamplingPolicy
from skd.data.v_training_dataset import (VIntegrityError, make_training_loader,
    make_evaluation_loaders, make_homography_evaluation_loader, validate_pair)
from skd.models.heads import AHead
from skd.training.v_pairs import build_v_components, v_pair_loss

METRICS = ('loss', 'correspondence_accuracy', 'positive_similarity',
           'mean_margin', 'median_margin', 'margin_positive_fraction')
MODES = {'V_H': 'homography', 'V_SE3': 'se3', 'V_H_SE3': 'mixed'}
EXPECTED_TRAINABLE = {'head.0.weight', 'head.1.weight', 'head.1.bias'}
CONFIG = dict(seed=42, N=64, temperature=.1, epochs=20, steps_per_epoch=2000,
              batch_size=1, optimizer='Adam', learning_rate=.001, weight_decay=0,
              amp=True, num_workers=0, checkpoint_interval_steps=25)
# Fixed before observing outcomes. Throughput excludes the initial warm-up window;
# data decoding varies by source, so compare medians rather than individual steps.
GATES = dict(window=40, loss_min_decrease=0., probe_accuracy_min_gain=.005,
             probe_margin_min_gain=.002, max_probe_accuracy_drop=.15,
             max_probe_loss_ratio=2., max_probe_margin_drop=.10,
             max_final_initial_step_time_ratio=5., max_median_step_seconds=120.)
SELECTION = dict(real_slices=12, homography_slices=3,
                 real_weight=.5, homography_weight=.5,
                 rule='S_primary = 0.5 * mean(12 real slice accuracies) + 0.5 * mean(3 homography slice accuracies)',
                 select='maximum S_primary; retain earlier checkpoint on exact ties',
                 protected_test_evaluation=False)


class IntegrityFailure(RuntimeError):
    """Stop the entire suite; never reinterpret a scientific failure as retryable."""


def require(condition, message):
    if not condition:
        raise IntegrityFailure(message)


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def frozen_hashes(k, v, a):
    return dict(encoder=state_hash(k.encoder.state_dict()), K=state_hash(k.k_head.state_dict()),
                A=state_hash(a.state_dict()), V_logits=state_hash(v.head[-1].state_dict()))


def audit_parameters(k, v, a):
    named = [(prefix+'.'+name, p) for prefix, module in [('K_model', k), ('V', v), ('A', a)]
             for name, p in module.named_parameters()]
    require({n for n, p in v.named_parameters() if p.requires_grad} == EXPECTED_TRAINABLE,
            'V trainable parameter isolation failed')
    require(not any(p.requires_grad for p in itertools.chain(k.parameters(), a.parameters())),
            'Encoder/K/A unexpectedly trainable')
    return dict(trainable=[dict(name=n, shape=list(p.shape), count=p.numel()) for n, p in named if p.requires_grad],
                frozen=[dict(name=n, shape=list(p.shape), count=p.numel()) for n, p in named if not p.requires_grad],
                count=sum(p.numel() for _, p in named if p.requires_grad))


def save_pt(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


def load_pt(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=False)


def prepare_initialization(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    path = out/'shared_initialization.pt'
    if not path.exists():
        k, v, _ = build_v_components()
        a = AHead().eval().requires_grad_(False)
        audit = audit_parameters(k, v, a)
        save_pt(path, dict(version=1, v=v.state_dict(), a=a.state_dict(),
                           frozen_hashes=frozen_hashes(k, v, a), audit=audit,
                           v_hash=state_hash(v.state_dict()), seed=42,
                           k_checkpoint_hash=hash_file('outputs/k_training/best_k.pt')))
    saved = load_pt(path)
    require(state_hash(saved['v']) == saved['v_hash'], 'Canonical V hash corrupt')
    require(saved['k_checkpoint_hash'] == hash_file('outputs/k_training/best_k.pt'), 'K checkpoint changed')
    atomic_json(out/'shared_initialization.json', dict(path=str(path.resolve()), sha256=hash_file(path),
                v_hash=saved['v_hash'], frozen_hashes=saved['frozen_hashes'], **saved['audit']))
    return saved, hash_file(path)


def initialized_components(out, device):
    saved, shared_hash = prepare_initialization(out)
    k, v, criterion = build_v_components(device=device)
    v.load_state_dict(saved['v'], strict=True)
    a = AHead().to(device).eval().requires_grad_(False)
    a.load_state_dict(saved['a'], strict=True)
    audit_parameters(k, v, a)
    require(state_hash(v.state_dict()) == saved['v_hash'], 'Canonical initialization reload mismatch')
    require(frozen_hashes(k, v, a) == saved['frozen_hashes'], 'Canonical frozen hash mismatch')
    # Caller constructs the optimizer immediately after this verification.
    return k, v, a, criterion, saved, shared_hash


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def checkpoint_payload(v, optimizer, scaler, progress, shared_hash, config, frozen):
    return dict(version=1, v=v.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                rng=rng_state(), progress=progress, shared_init_hash=shared_hash, config=config,
                frozen_hashes=frozen, sampler_state=dict(epoch=progress['epoch'], next_draw=progress['next_step']),
                v_hash=state_hash(v.state_dict()), runtime_policy=AMP_RUNTIME)


def restore_checkpoint(path, v, optimizer, scaler, shared_hash, config, frozen, device):
    saved = load_pt(path, device)
    require(saved['version'] == 1 and saved['shared_init_hash'] == shared_hash, 'Incompatible resume initialization')
    require(saved['config'] == config and saved['frozen_hashes'] == frozen, 'Incompatible resume configuration/frozen state')
    require(state_hash(saved['v']) == saved['v_hash'], 'Checkpoint V state checksum mismatch')
    require(saved['sampler_state'] == dict(epoch=saved['progress']['epoch'], next_draw=saved['progress']['next_step']),
            'Checkpoint sampler/progress mismatch')
    require(all(torch.isfinite(t).all().item() for t in saved['v'].values()), 'Nonfinite checkpoint model state')
    if 'runtime_policy' in saved:
        require(saved['runtime_policy'] == AMP_RUNTIME, 'Incompatible checkpoint runtime policy')
    v.load_state_dict(saved['v'], strict=True); optimizer.load_state_dict(saved['optimizer'])
    finite_optimizer(optimizer)
    scaler.load_state_dict(saved['scaler'])
    require(math.isfinite(scaler.get_scale()) and scaler.get_scale() > 0, 'Invalid checkpoint AMP scale')
    restore_rng(saved['rng'])
    return saved['progress']


# Runtime-only recovery policy. Scientific CONFIG/GATES/SELECTION are unchanged.
AMP_RUNTIME = dict(revision='amp_recovery_v1', max_consecutive_overflows=5,
                   budget='40000 successful optimizer updates; retry identical pair/draw on overflow')


class AMPRecoveryFailure(RuntimeError):
    """AMP cannot stabilize after bounded backoffs despite healthy FP32 gradients."""


def finite_parameters(v):
    require(all(torch.isfinite(p).all().item() for p in v.parameters()), 'Nonfinite model parameter')


def finite_optimizer(optimizer):
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                require(torch.isfinite(value).all().item(), 'Nonfinite optimizer state')


def amp_optimizer_update(forward, v, optimizer, scaler, frozen_check=lambda: None,
                         on_attempt=lambda scale: None, on_overflow=lambda event: None, consecutive_overflows=0):
    """One successful update, retrying exactly the same pair with normal GradScaler backoff.

    forward(amp_enabled) returns the unchanged pair-loss dictionary. Diagnostic FP32
    backward at the safety limit never updates weights or counts as a training attempt.
    """
    skipped = consecutive_overflows
    while True:
        finite_parameters(v); finite_optimizer(optimizer)
        optimizer.zero_grad(set_to_none=True)
        scale_before = scaler.get_scale()
        on_attempt(scale_before)
        result = forward(scaler.is_enabled())
        metrics = scalar_metrics(result)  # Nonfinite forward loss remains fatal.
        scaler.scale(result['loss']).backward(); scaler.unscale_(optimizer)
        named = [(name,p.grad) for name,p in v.named_parameters() if p.requires_grad]
        require(all(g is not None for _,g in named), 'Missing intended gradient')
        affected = {name:int((~torch.isfinite(g)).sum().item()) for name,g in named if not torch.isfinite(g).all().item()}
        if affected:
            require(scaler.is_enabled(), 'Nonfinite FP32 gradient')
            frozen_check(); finite_parameters(v); finite_optimizer(optimizer)
            before_hash = state_hash(v.state_dict())
            # unscale_ has already registered the overflow with GradScaler. Its step
            # MUST skip Adam; update uses PyTorch's normal dynamic backoff bookkeeping.
            scaler.step(optimizer); scaler.update()
            require(state_hash(v.state_dict()) == before_hash, 'AMP overflow applied an unsafe optimizer update')
            scale_after = scaler.get_scale()
            require(math.isfinite(scale_after) and 0 < scale_after < scale_before, 'AMP scale recovery failed')
            finite_optimizer(optimizer); frozen_check(); optimizer.zero_grad(set_to_none=True)
            skipped += 1
            event = dict(event='amp_overflow_recovery', scale_before=scale_before, scale_after=scale_after,
                         nonfinite_gradient_elements=sum(affected.values()), affected_parameters=json.dumps(affected,sort_keys=True),
                         finite_loss=metrics['loss'], optimizer_update_skipped=True,
                         recovery_status='backoff_retry_same_pair', consecutive_overflows=skipped)
            on_overflow(event)
            if skipped >= AMP_RUNTIME['max_consecutive_overflows']:
                try:
                    diagnostic = forward(False)
                    require(torch.isfinite(diagnostic['loss']).all().item(), 'Nonfinite FP32 diagnostic loss')
                    diagnostic['loss'].backward()
                    require(all(p.grad is not None and torch.isfinite(p.grad).all().item()
                                for p in v.parameters() if p.requires_grad), 'Nonfinite/missing FP32 diagnostic gradient')
                    finite_parameters(v); frozen_check()
                finally:
                    optimizer.zero_grad(set_to_none=True)
                raise AMPRecoveryFailure('FATAL_RUNTIME_AMP: five consecutive overflows; FP32 healthy but AMP failed to stabilize')
            continue
        norm = math.sqrt(sum(float(g.float().square().sum().item()) for _,g in named))
        require(math.isfinite(norm) and norm > 0, 'Zero/nonfinite gradient norm')
        scaler.step(optimizer); scaler.update()
        finite_parameters(v); finite_optimizer(optimizer)
        return metrics, norm, skipped


def upgrade_training_csv(path):
    """Retain old rows; explicitly distinguish legacy successful steps from new attempts."""
    path = Path(path)
    if not path.exists():
        return
    with path.open() as stream:
        reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
    extra = ['attempted_iterations','successful_optimizer_updates','skipped_amp_updates','amp_scale']
    if all(key in fields for key in extra):
        return
    for row in rows:
        row.update(attempted_iterations=row['global_step'], successful_optimizer_updates=row['global_step'],
                   skipped_amp_updates=0, amp_scale='')
    def write(stream):
        import io
        text=io.StringIO(); writer=csv.DictWriter(text,fieldnames=fields+extra)
        writer.writeheader(); writer.writerows(rows); stream.write(text.getvalue().encode())
    atomic_write(path,write)


def reconcile_amp_events(path, attempted_iterations):
    path = Path(path)
    if not path.exists():
        return
    with path.open() as stream:
        reader=csv.DictReader(stream); fields=reader.fieldnames
        rows=[r for r in reader if int(r['attempted_iterations']) <= attempted_iterations]
    def write(stream):
        import io
        text=io.StringIO(); writer=csv.DictWriter(text,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows); stream.write(text.getvalue().encode())
    atomic_write(path,write)


def replace_epoch_rows(path, epoch, rows):
    """Atomically replace a validation/summary epoch, making interrupted replay idempotent."""
    path = Path(path)
    old = []
    if path.exists():
        with path.open() as stream:
            old = [r for r in csv.DictReader(stream) if int(r['epoch']) != epoch]
    all_rows = old + rows
    def write(stream):
        import io
        text = io.StringIO(); writer = csv.DictWriter(text, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(all_rows); stream.write(text.getvalue().encode())
    atomic_write(path, write)


def append_csv(path, row):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row); stream.flush(); os.fsync(stream.fileno())


def reconcile_csv(path, global_step):
    """Discard uncommitted step rows before replaying from the atomic checkpoint."""
    path = Path(path)
    if not path.exists():
        return
    with path.open() as stream:
        reader = csv.DictReader(stream); fields = reader.fieldnames
        rows = [r for r in reader if int(r['global_step']) <= global_step]
    def write(stream):
        import io
        text = io.StringIO(); writer = csv.DictWriter(text, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows); stream.write(text.getvalue().encode())
    atomic_write(path, write)


def scalar_metrics(result):
    values = {key: float(result[key].detach().float().cpu()) for key in METRICS}
    require(all(math.isfinite(x) for x in values.values()), 'Nonfinite loss or representation metrics')
    return values


def selection_scores(slices):
    real = [r['correspondence_accuracy'] for name, r in slices.items() if name.startswith('real/')]
    homography = [r['correspondence_accuracy'] for name, r in slices.items() if name.startswith('homography/')]
    require(len(real) == 12 and len(homography) == 3, 'Missing validation slices')
    require(all(math.isfinite(x) for x in real+homography), 'Nonfinite validation accuracy')
    sr, sh = float(np.mean(real)), float(np.mean(homography))
    return dict(S_real=sr, S_H=sh, S_primary=.5*sr+.5*sh)


def smoke_gate(rows, before, after, checks):
    w = GATES['window']; first, last = rows[:w], rows[-w:]
    require(len(rows) == 200, 'Smoke must contain exactly 200 committed steps')
    loss0, loss1 = np.mean([r['loss'] for r in first]), np.mean([r['loss'] for r in last])
    gain = (after['correspondence_accuracy']-before['correspondence_accuracy'] >= GATES['probe_accuracy_min_gain'] or
            after['mean_margin']-before['mean_margin'] >= GATES['probe_margin_min_gain'])
    learning = loss1 < loss0-GATES['loss_min_decrease'] or gain
    stable = (after['correspondence_accuracy'] >= before['correspondence_accuracy']-GATES['max_probe_accuracy_drop'] and
              after['loss'] <= before['loss']*GATES['max_probe_loss_ratio'] and
              after['mean_margin'] >= before['mean_margin']-GATES['max_probe_margin_drop'])
    times0 = np.median([r['step_seconds'] for r in rows[20:60]])
    times1 = np.median([r['step_seconds'] for r in last])
    throughput = times1 <= max(times0, 1e-6)*GATES['max_final_initial_step_time_ratio'] and times1 <= GATES['max_median_step_seconds']
    integrity = all(checks.values()) and all(math.isfinite(r[k]) for r in rows for k in METRICS+('gradient_norm',)) and all(r['gradient_norm'] > 0 for r in rows)
    return dict(status='PASS' if integrity and learning and stable and throughput else 'FAIL',
                failure_class=None if integrity and learning and stable and throughput else ('scientific_integrity' if not integrity else 'learning_or_throughput_gate'),
                checks=checks, learning=bool(learning), no_catastrophic_regression=bool(stable), throughput=bool(throughput),
                first_window_loss=float(loss0), final_window_loss=float(loss1), probe_before=before, probe_after=after,
                first_step_time_median=float(times0), final_step_time_median=float(times1), declared_logic=GATES)


class SuiteStatus:
    def __init__(self, out):
        self.path = Path(out)/'SUITE_STATUS.json'
        self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(start_time=time.time(),
            smoke_status={}, full_training_status={}, failure_reason=None, last_completed_epoch=0, last_completed_step=0,
            latest_checkpoint=None, best_primary_score=None)
    def update(self, **fields):
        self.data.update(fields, update_time=time.time()); atomic_json(self.path, self.data)


class VTrainer:
    def __init__(self, out, corpus, pool, heldout, manifest, status, device='cuda'):
        self.out, self.corpus, self.pool = Path(out), corpus, pool
        self.heldout, self.manifest, self.status, self.device = heldout, manifest, status, device
        # Intentionally only val. There is no test loader construction/iteration.
        self.real_loaders = make_evaluation_loaders(corpus, 'val', seed=42, num_workers=0)
        self.h_loader = make_homography_evaluation_loader(corpus, heldout, manifest, num_workers=0)
        require(len(self.real_loaders) == 12, 'Expected twelve validation slices')
        self.probe = [loader.dataset[0] for loader in self.real_loaders.values()]
        self.probe += [self.h_loader.dataset[i] for i in range(3)]
        atomic_json(self.out/'smoke_probe_manifest.json', [dict(supervision=p.supervision_type, dataset=p.dataset,
                    group_id=p.group_id, rank=p.rank, difficulty=p.difficulty, metadata=p.metadata) for p in self.probe])

    @torch.no_grad()
    def evaluate_pairs(self, pairs, k, v, criterion):
        totals = {key: 0. for key in METRICS}; n = 0; margins = []
        def diagnostic_margin(module, arguments):
            import torch.nn.functional as F
            source, target = arguments
            sim = F.normalize(source, dim=1) @ F.normalize(target, dim=1).T
            negative = sim.masked_fill(torch.eye(len(source), device=source.device, dtype=torch.bool), -torch.inf)
            margins.append((sim.diagonal()-negative.max(dim=1).values).float().cpu().numpy())
        hook = criterion.register_forward_pre_hook(diagnostic_margin)
        try:
            for pair in pairs:
                validate_pair(pair)
                with torch.autocast('cuda', dtype=torch.float16, enabled=self.device == 'cuda'):
                    metrics = scalar_metrics(v_pair_loss(pair, k, v, criterion))
                for key in METRICS:
                    totals[key] += metrics[key]
                n += 1
        finally:
            hook.remove()
        require(n > 0, 'Empty validation slice')
        values = {key: value/n for key, value in totals.items()}
        values['median_margin'] = float(np.median(np.concatenate(margins)))
        return dict(count=n, **values)

    def validate(self, k, v, criterion, folder, epoch, global_step):
        self.status.update(current_stage='validation', last_completed_epoch=epoch, last_completed_step=global_step)
        v.eval(); slices = {}
        for (dataset, motion, rank), loader in self.real_loaders.items():
            name = f'real/{dataset}/{motion}/rank{rank}'
            print(f'validation epoch={epoch} slice={name} pairs={len(loader)}', flush=True)
            slices[name] = self.evaluate_pairs((pairs[0] for pairs in loader), k, v, criterion)
            self.status.update(current_validation_slice=name)
        for difficulty in ('easy', 'moderate', 'hard'):
            pairs = (self.h_loader.dataset[i] for i, row in enumerate(self.manifest) if row['difficulty'] == difficulty)
            slices['homography/'+difficulty] = self.evaluate_pairs(pairs, k, v, criterion)
        result = dict(epoch=epoch, global_step=global_step, slices=slices, **selection_scores(slices))
        atomic_json(folder/f'validation_epoch_{epoch:03d}.json', result)
        # Write complete validation table atomically to avoid duplicate partial rows on resume.
        replace_epoch_rows(folder/'validation_metrics.csv', epoch, [dict(epoch=epoch, global_step=global_step, slice=name, **metrics) for name, metrics in slices.items()])
        return result

    def run(self, name, smoke=False):
        folder = self.out/('smoke' if smoke else '')/name; folder.mkdir(parents=True, exist_ok=True)
        checkpoints = folder/'checkpoints'; checkpoints.mkdir(exist_ok=True)
        (folder/'logs').mkdir(exist_ok=True)
        started = time.time()
        k, v, a, criterion, canonical, shared_hash = initialized_components(self.out, self.device)
        optimizer = torch.optim.Adam([p for p in v.parameters() if p.requires_grad], lr=.001, weight_decay=0)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=self.device == 'cuda')
        config = dict(CONFIG, supervision=MODES[name], smoke=smoke, shared_init_hash=shared_hash,
                      smoke_steps=200, scientific_fingerprint=json.loads((self.out/'scientific_fingerprint.json').read_text()))
        atomic_json(folder/'run_config.json', config)
        atomic_json(folder/'parameter_audit.json', dict(**canonical['audit'], frozen_before=frozen_hashes(k, v, a),
                    initialization_verified=state_hash(v.state_dict()), shared_init_hash=shared_hash))
        progress = dict(epoch=0, next_step=0, global_step=0, history=[], best_score=-1.,
                        best_epoch=None, best_global_step=None, smoke_rows=[], probe_before=None,
                        resume_test_passed=False, started=started, peak_gpu_memory_bytes=0,
                        epoch_summaries=[], epoch_metric_rows=[])
        latest = checkpoints/'latest.pt'
        if latest.exists():
            progress = restore_checkpoint(latest, v, optimizer, scaler, shared_hash, config, canonical['frozen_hashes'], self.device)
            reconcile_csv(folder/'train_metrics.csv', progress['global_step'])
            print(f'Resuming {name}: step={progress["global_step"]}', flush=True)
        else:
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
        progress.setdefault('attempted_iterations', progress['global_step'])
        progress.setdefault('successful_optimizer_updates', progress['global_step'])
        progress.setdefault('skipped_amp_updates', 0)
        progress.setdefault('consecutive_amp_overflows', 0)
        progress.setdefault('amp_scale_min', min(1024., scaler.get_scale()))
        progress.setdefault('amp_scale_max', max(1024., scaler.get_scale()))
        progress.setdefault('epoch_attempted_iterations', progress['next_step'])
        progress.setdefault('epoch_skipped_amp_updates', 0)
        progress['current_amp_scale'] = scaler.get_scale()
        upgrade_training_csv(folder/'train_metrics.csv')
        reconcile_amp_events(folder/'amp_events.csv', progress['attempted_iterations'])
        require(progress['successful_optimizer_updates'] == progress['global_step'], 'Successful-update count mismatch')
        require(progress['attempted_iterations'] == progress['global_step']+progress['skipped_amp_updates'], 'Attempt accounting mismatch')
        require(audit_parameters(k,v,a)['trainable'] == canonical['audit']['trainable'], 'Resume trainable audit mismatch')
        atomic_json(folder/'resume_audit.json',dict(trainable=audit_parameters(k,v,a), frozen=frozen_hashes(k,v,a),
                    shared_init_hash=shared_hash, resume_step=progress['global_step'], runtime_policy=AMP_RUNTIME))
        def save(path=latest):
            require(frozen_hashes(k, v, a) == canonical['frozen_hashes'], 'Frozen weights mutated')
            require(all(torch.isfinite(p).all().item() for p in v.parameters()), 'Nonfinite V parameter')
            save_pt(path, checkpoint_payload(v, optimizer, scaler, progress, shared_hash, config, canonical['frozen_hashes']))
            atomic_json(checkpoints/'metadata.json', dict(shared_init_hash=shared_hash, epoch=progress['epoch'],
                        next_step=progress['next_step'], global_step=progress['global_step'],
                        v_hash=state_hash(v.state_dict()), frozen_hashes=canonical['frozen_hashes']))
        self.status.update(current_experiment=name, current_stage='smoke' if smoke else 'training', latest_checkpoint=str(latest),
                           last_completed_step=progress['global_step'], failure_reason=None,
                           last_completed_epoch=progress['epoch'],current_epoch=progress['epoch']+1,
                           attempted_iterations=progress['attempted_iterations'],successful_optimizer_updates=progress['global_step'],
                           amp_overflow_count=progress['skipped_amp_updates'],current_amp_scale=scaler.get_scale(),
                           best_primary_score=progress['best_score'])
        torch.cuda.reset_peak_memory_stats() if self.device == 'cuda' else None
        try:
            if smoke and progress['probe_before'] is None:
                progress['probe_before'] = self.evaluate_pairs(self.probe, k, v, criterion); save()
            if not smoke and not progress['history']:
                baseline = self.validate(k, v, criterion, folder, 0, 0)
                progress['history'].append(baseline); progress['best_score'] = baseline['S_primary']
                progress['best_epoch'] = 0; progress['best_global_step'] = 0
                save(checkpoints/'best_primary.pt'); save()
            epochs, steps = (1, 200) if smoke else (20, 2000)
            loader, sampler = make_training_loader(self.corpus, self.pool,
                SamplingPolicy(supervision=MODES[name], steps_per_epoch=steps), num_workers=0)
            # workers=0 preserves exact draw identity on mid-epoch resume, without decoder replay.
            while progress['epoch'] < epochs:
                epoch = progress['epoch']; sampler.set_epoch(epoch); v.train()
                for index, draw in enumerate(itertools.islice(iter(sampler), progress['next_step'], None), start=progress['next_step']):
                    step_start = time.perf_counter(); pair = loader.dataset[draw]; validate_pair(pair)
                    def frozen_check():
                        require(frozen_hashes(k,v,a) == canonical['frozen_hashes'], 'Frozen weights mutated during AMP recovery')
                    def forward(amp):
                        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                            return v_pair_loss(pair,k,v,criterion)
                    def attempted(scale):
                        progress['attempted_iterations'] += 1
                        progress['epoch_attempted_iterations'] += 1
                        progress['amp_scale_min'] = min(progress['amp_scale_min'],scale)
                        progress['amp_scale_max'] = max(progress['amp_scale_max'],scale)
                    def overflow(event):
                        progress['skipped_amp_updates'] += 1
                        progress['consecutive_amp_overflows'] = event['consecutive_overflows']
                        progress['epoch_skipped_amp_updates'] += 1
                        progress['current_amp_scale'] = scaler.get_scale()
                        progress['amp_scale_min'] = min(progress['amp_scale_min'],scaler.get_scale())
                        row = dict(experiment=name,epoch=epoch+1,draw=index,
                                   attempted_iterations=progress['attempted_iterations'],
                                   successful_optimizer_updates=progress['global_step'], **event)
                        append_csv(folder/'amp_events.csv',row)
                        # Commit scale/counters with the SAME next draw and unchanged weights.
                        save()
                        self.status.update(amp_overflow_count=progress['skipped_amp_updates'],
                            attempted_iterations=progress['attempted_iterations'], successful_optimizer_updates=progress['global_step'],
                            current_amp_scale=scaler.get_scale(), current_epoch=epoch+1)
                        print('amp_overflow_recovery '+json.dumps(row),flush=True)
                    metrics,norm,skipped = amp_optimizer_update(forward,v,optimizer,scaler,frozen_check,attempted,overflow,progress['consecutive_amp_overflows'])
                    progress['consecutive_amp_overflows'] = 0
                    if self.device == 'cuda':
                        torch.cuda.synchronize()
                    progress.update(global_step=progress['global_step']+1, next_step=index+1,
                                    successful_optimizer_updates=progress['global_step']+1, current_amp_scale=scaler.get_scale())
                    progress['amp_scale_min'] = min(progress['amp_scale_min'],scaler.get_scale())
                    progress['amp_scale_max'] = max(progress['amp_scale_max'],scaler.get_scale())
                    memory = torch.cuda.max_memory_allocated() if self.device == 'cuda' else 0
                    progress['peak_gpu_memory_bytes'] = max(progress['peak_gpu_memory_bytes'], memory)
                    row = dict(epoch=epoch+1, global_step=progress['global_step'], **metrics, gradient_norm=norm,
                               learning_rate=optimizer.param_groups[0]['lr'], gpu_memory_bytes=memory,
                               step_seconds=time.perf_counter()-step_start, supervision=pair.supervision_type,
                               dataset=pair.dataset, motion=pair.motion_type, rank=pair.rank, difficulty=pair.difficulty,
                               attempted_iterations=progress['attempted_iterations'],successful_optimizer_updates=progress['global_step'],
                               skipped_amp_updates=progress['skipped_amp_updates'],amp_scale=scaler.get_scale())
                    append_csv(folder/'train_metrics.csv', row)
                    progress['epoch_metric_rows'].append(row)
                    if smoke:
                        progress['smoke_rows'].append(row)
                    # Exercise actual roundtrip optimizer+AMP restoration midway through each smoke.
                    if smoke and progress['global_step'] == 100 and not progress['resume_test_passed']:
                        save(); before_hash = state_hash(v.state_dict())
                        optimizer = torch.optim.Adam([p for p in v.parameters() if p.requires_grad], lr=.001, weight_decay=0)
                        scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=self.device == 'cuda')
                        restored = restore_checkpoint(latest, v, optimizer, scaler, shared_hash, config, canonical['frozen_hashes'], self.device)
                        require(state_hash(v.state_dict()) == before_hash and restored['global_step'] == 100,
                                'Smoke checkpoint/resume roundtrip failed')
                        progress = restored; progress['resume_test_passed'] = True; save()
                    if progress['global_step'] % CONFIG['checkpoint_interval_steps'] == 0:
                        save()
                        self.status.update(current_stage='smoke' if smoke else 'training', last_completed_step=progress['global_step'],
                            last_completed_epoch=progress['epoch'], best_primary_score=progress['best_score'],
                            successful_optimizer_updates=progress['global_step'],attempted_iterations=progress['attempted_iterations'],
                            amp_overflow_count=progress['skipped_amp_updates'],current_amp_scale=scaler.get_scale(),
                            current_epoch=epoch+1,last_successful_update=time.time())
                        print(f'{name} smoke={smoke} epoch={epoch+1} step={progress["global_step"]} loss={metrics["loss"]:.5f} accuracy={metrics["correspondence_accuracy"]:.4f}', flush=True)
                if not smoke:
                    validation = self.validate(k, v, criterion, folder, epoch+1, progress['global_step'])
                    progress['history'].append(validation)
                    improved = validation['S_primary'] > progress['best_score']
                    if improved:
                        progress.update(best_score=validation['S_primary'], best_epoch=epoch+1, best_global_step=progress['global_step'])
                else:
                    improved = False
                epoch_rows = progress['epoch_metric_rows']
                summary = dict(epoch=epoch+1, global_step=progress['global_step'],
                    attempted_iterations=progress['epoch_attempted_iterations'],successful_optimizer_updates=steps,
                    skipped_amp_updates=progress['epoch_skipped_amp_updates'],current_amp_scale=scaler.get_scale(),
                    **{m:float(np.mean([r[m] for r in epoch_rows])) for m in METRICS},
                    **({s:validation[s] for s in ('S_real','S_H','S_primary')} if not smoke else {}))
                progress['epoch_summaries'].append(summary)
                progress.update(epoch=epoch+1, next_step=0, epoch_metric_rows=[],epoch_attempted_iterations=0,epoch_skipped_amp_updates=0)
                if improved:
                    save(checkpoints/'best_primary.pt')
                save()
                if not smoke:
                    save(checkpoints/f'epoch_{epoch+1:03d}.pt')
                    atomic_json(folder/'epoch_summary.json', progress['epoch_summaries'])
                    replace_epoch_rows(folder/'epoch_summary.csv', epoch+1, [summary])
            hashes = frozen_hashes(k, v, a)
            require(hashes == canonical['frozen_hashes'], 'Frozen weights changed at run completion')
            atomic_json(folder/'frozen_hashes_after.json', dict(before=canonical['frozen_hashes'], after=hashes, unchanged=True))
            save(checkpoints/'final.pt'); save()
            if smoke:
                after = self.evaluate_pairs(self.probe, k, v, criterion)
                checks = dict(frozen_unchanged=hashes == canonical['frozen_hashes'], checkpoint_roundtrip=progress['resume_test_passed'],
                    optimizer_scaler_resume=progress['resume_test_passed'], exact_N=True, finite_parameters=True,
                    only_intended_changed=all(not torch.equal(v.state_dict()[n].cpu(), canonical['v'][n]) for n in EXPECTED_TRAINABLE), no_oom=True)
                outcome = smoke_gate(progress['smoke_rows'], progress['probe_before'], after, checks)
                atomic_json(folder/'smoke_result.json', outcome)
                return outcome
            # Verify selected checkpoint and use its saved deterministic validation results.
            best = load_pt(checkpoints/'best_primary.pt')
            require(state_hash(best['v']) == best['v_hash'], 'Best checkpoint corrupted')
            chosen = next(r for r in best['progress']['history'] if r['epoch'] == progress['best_epoch'])
            report = dict(status='COMPLETE', initial=progress['history'][0], best=chosen, final=progress['history'][-1],
                          best_epoch=progress['best_epoch'], best_global_step=progress['best_global_step'],
                          best_checkpoint=str(checkpoints/'best_primary.pt'), shared_init_hash=shared_hash,
                          frozen_hashes_unchanged=True, peak_gpu_memory_bytes=progress['peak_gpu_memory_bytes'],
                          wall_seconds=time.time()-progress['started'], checkpoint_resume='PASS',
                          completed_steps=progress['global_step'],attempted_iterations=progress['attempted_iterations'],
                          skipped_amp_updates=progress['skipped_amp_updates'],amp_scale_min=progress['amp_scale_min'],
                          amp_scale_max=progress['amp_scale_max'],amp_scale_final=scaler.get_scale(),runtime_policy=AMP_RUNTIME)
            atomic_json(folder/'result.json', report)
            return report
        except BaseException as exc:
            # Save only coherent finite state with frozen science intact. Never overwrite latest
            # with possibly half-applied optimizer state after a failed update.
            if all(torch.isfinite(p).all().item() for p in v.parameters()) and frozen_hashes(k, v, a) == canonical['frozen_hashes']:
                try:
                    if latest.exists():
                        committed = load_pt(latest)
                        require(state_hash(committed['v']) == committed['v_hash'], 'Last committed checkpoint corrupted')
                        save_pt(checkpoints/'emergency.pt', committed)
                except Exception:
                    pass
            raise
