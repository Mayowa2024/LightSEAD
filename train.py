"""First manifest-backed K-only experiment; default: 20 full train/val epochs.

python3 train.py                 # Full 5000/1500 experiment
python3 train.py --smoke-test    # Startup + two epoch-1 updates + two val samples;
                               # partial diagnostics never select best/final checkpoints.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.optim import AdamW

from skd.data.dataset import SKDKDataset
from skd.models.encoder import SKDEncoder
from skd.models.heads import KHead
from skd.losses.skd_loss import KLoss

TRAIN_MANIFEST = 'data/splits/k_train.csv'
VAL_MANIFEST = 'data/splits/k_val.csv'
OUTPUT_DIR = Path('outputs/k_training')
EPOCHS = 20
LEARNING_RATE = 1e-3
MAX_LONG_SIDE = 960
BATCH_SIZE = 1
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42
POSITIVE_THRESHOLD = 0.05
POSITIVE_WEIGHT = NEGATIVE_WEIGHT = 0.5
WEIGHT_DECAY = 0.0  # Retain the existing optimiser settings for K-v1.
VISUALISATION_EPOCHS = {1,5,10,15,20}
SOURCES = ['Mapillary','KITTI','4Seasons','RobotCar','Local ROS2']
ROOT = Path(__file__).resolve().parent
METRICS = ['k_loss','positive_loss','negative_loss','positive_fraction',
           'positive_region_mae','background_mean_probability']
HISTORY_FIELDS = ['epoch'] + [f'{split}_{metric}' for split in ['train','val']
                              for metric in METRICS] + ['learning_rate']


class SKDKModel(torch.nn.Module):
    """Existing shared SKD encoder and K head, with compatible state keys."""
    def __init__(self):
        super().__init__()
        self.encoder = SKDEncoder()
        self.k_head = KHead()

    def forward(self,image):
        return self.k_head(self.encoder(image))


def amp_context(device):
    return torch.amp.autocast('cuda',dtype=torch.float16) if torch.device(device).type=='cuda' else nullcontext()


def load_batch(dataset,index,device):
    sample = dataset[index]
    image = sample['image'].unsqueeze(0).to(device)
    target = sample['k_target'].unsqueeze(0).to(device)
    if image.shape[0]!=BATCH_SIZE or image.shape[-2:]!=target.shape[-2:]:
        raise ValueError('Variable-resolution batch/target shape mismatch')
    return image,target


def forward_loss(model,criterion,image,target,device):
    with amp_context(device):
        logits = model(image)
    if logits.shape != target.shape:
        raise ValueError(f'Logits {logits.shape} != target {target.shape}')
    # Keep BCE and its reductions in float32, including when the model uses AMP.
    logits = logits.float()
    result = criterion(logits,target)
    if not all(torch.isfinite(result[key]).all() for key in ['loss','positive_loss','negative_loss','positive_fraction']):
        raise FloatingPointError('Non-finite K loss')
    return logits,result


class MetricAccumulator:
    """Image-mean losses; diagnostics average only images with the region present.

    Undefined region diagnostics are NaN when an entire pass lacks that region.
    """
    def __init__(self):
        self.sums = {key:0.0 for key in METRICS}
        self.counts = {key:0 for key in METRICS}

    def update(self,logits,target,result,threshold):
        values = dict(k_loss=result['loss'],positive_loss=result['positive_loss'],
                      negative_loss=result['negative_loss'],positive_fraction=result['positive_fraction'])
        with torch.no_grad():
            probability = torch.sigmoid(logits.detach())
            positive = target>=threshold
            negative = ~positive
            if positive.any():
                values['positive_region_mae'] = (probability[positive]-target[positive]).abs().mean()
            if negative.any():
                values['background_mean_probability'] = probability[negative].mean()
        for key,value in values.items():
            self.sums[key]+=float(value.detach())
            self.counts[key]+=1

    def averages(self):
        return {key:self.sums[key]/self.counts[key] if self.counts[key] else float('nan')
                for key in METRICS}


def train_one_epoch(model,dataset,criterion,optimizer,device,scaler,*,max_samples=None):
    model.train()
    indices = torch.randperm(len(dataset)).tolist()
    if max_samples is not None:indices=indices[:max_samples]
    accumulator = MetricAccumulator()
    for step,index in enumerate(indices,1):
        image,target = load_batch(dataset,index,device)
        optimizer.zero_grad(set_to_none=True)
        logits,result = forward_loss(model,criterion,image,target,device)
        scaler.scale(result['loss']).backward()
        scaler.step(optimizer)
        scaler.update()
        accumulator.update(logits,target,result,criterion.positive_threshold)
        if step%500==0 or step==len(indices):
            print(f'Train {step}/{len(indices)}',flush=True)
    if not indices:raise ValueError('No training samples')
    return accumulator.averages()


@torch.no_grad()
def validate_one_epoch(model,dataset,criterion,device,*,max_samples=None):
    model.eval()
    count = len(dataset) if max_samples is None else min(max_samples,len(dataset))
    accumulator = MetricAccumulator()
    for index in range(count):
        image,target = load_batch(dataset,index,device)
        logits,result = forward_loss(model,criterion,image,target,device)
        accumulator.update(logits,target,result,criterion.positive_threshold)
        if (index+1)%500==0 or index+1==count:
            print(f'Val {index+1}/{count}',flush=True)
    if not count:raise ValueError('No validation samples')
    return accumulator.averages()


def tensor_to_grayscale_image(tensor):
    array = (tensor.detach().cpu().clamp(0,1).squeeze(0).numpy()*255).astype(np.uint8)
    return Image.fromarray(array)


@torch.no_grad()
def save_prediction(model,dataset,index,epoch,output_dir,device):
    previous_mode = model.training
    model.eval()
    try:
        sample = dataset[index]
        with amp_context(device):
            logits = model(sample['image'].unsqueeze(0).to(device))
        prediction = torch.sigmoid(logits.float())[0]
        epoch_dir = output_dir/'predictions'/f'epoch_{epoch:03d}'
        epoch_dir.mkdir(parents=True,exist_ok=True)
        sample_id = sample['sample_id']
        rgb = (sample['image'].permute(1,2,0).cpu().clamp(0,1).numpy()*255).astype(np.uint8)
        Image.fromarray(rgb).save(epoch_dir/f'{sample_id}_input.jpg')
        tensor_to_grayscale_image(sample['k_target']).save(epoch_dir/f'{sample_id}_target.png')
        tensor_to_grayscale_image(prediction).save(epoch_dir/f'{sample_id}_prediction.png')
    finally:
        model.train(previous_mode)


def write_csv(path,rows,fields):
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def select_visualisations(dataset,output_dir):
    indices=[];rows=[]
    for source in SOURCES:
        index = next(i for i,row in enumerate(dataset.rows) if row['dataset']==source)
        indices.append(index)
        rows.append({key:dataset.rows[index][key] for key in ['sample_id','dataset','path','k_target_path']})
    write_csv(output_dir/'visualisation_samples.csv',rows,list(rows[0]))
    return indices


def configuration(train_dataset,val_dataset,device):
    return dict(seed=SEED,epochs=EPOCHS,learning_rate=LEARNING_RATE,weight_decay=WEIGHT_DECAY,
                max_long_side=MAX_LONG_SIDE,batch_size=BATCH_SIZE,device=str(device),
                positive_threshold=POSITIVE_THRESHOLD,positive_weight=POSITIVE_WEIGHT,
                negative_weight=NEGATIVE_WEIGHT,train_manifest=str(train_dataset.manifest_path),
                val_manifest=str(val_dataset.manifest_path),
                train_manifest_sha256=hashlib.sha256(train_dataset.manifest_path.read_bytes()).hexdigest(),
                val_manifest_sha256=hashlib.sha256(val_dataset.manifest_path.read_bytes()).hexdigest(),
                model='SKDEncoder + KHead',optimiser='AdamW',torch_version=str(torch.__version__),
                cuda_amp=torch.device(device).type=='cuda',cpu_threads=torch.get_num_threads(),
                deterministic_algorithms=False,loss_averaging='per image',
                diagnostic_averaging='per image with nonempty corresponding region')


def save_checkpoint(path,epoch,model,optimizer,scaler,train_metrics,val_metrics,config):
    temporary = path.with_suffix('.pt.tmp')
    torch.save(dict(epoch=epoch,model_state_dict=model.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(),scaler_state_dict=scaler.state_dict(),
                    train_loss=train_metrics['k_loss'],val_loss=val_metrics['k_loss'],
                    train_metrics=train_metrics,val_metrics=val_metrics,configuration=config,
                    torch_rng_state=torch.get_rng_state(),
                    cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    python_rng_state=random.getstate()),temporary)
    temporary.replace(path)


def maybe_save_best(best_loss,path,epoch,model,optimizer,scaler,train_metrics,val_metrics,config):
    if val_metrics['k_loss']<best_loss:
        save_checkpoint(path,epoch,model,optimizer,scaler,train_metrics,val_metrics,config)
        return val_metrics['k_loss'],True
    return best_loss,False


@torch.no_grad()
def startup_sanity(model,criterion,train_dataset,val_dataset,device):
    previous_mode = model.training
    model.eval()
    try:
        for name,dataset in [('Train',train_dataset),('Val',val_dataset)]:
            image,target = load_batch(dataset,0,device)
            logits,result = forward_loss(model,criterion,image,target,device)
            print(f'{name} startup PASS | image={tuple(image.shape)} | '
                  f'target={tuple(target.shape)} | logits={tuple(logits.shape)} | '
                  f'K={result["loss"].item():.6f}',flush=True)
    finally:
        model.train(previous_mode)


def print_metrics(name,metrics):
    print(f'{name:<5} | K={metrics["k_loss"]:.6f} | K+={metrics["positive_loss"]:.6f} '
          f'| K-={metrics["negative_loss"]:.6f} | pos={metrics["positive_fraction"]:.6f} '
          f'| positive MAE={metrics["positive_region_mae"]:.6f} '
          f'| background probability={metrics["background_mean_probability"]:.6f}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--resume',type=Path,help='Resume a trusted local epoch checkpoint.')
    parser.add_argument('--resume-check-only',action='store_true',help='Validate and load resume state without training.')
    args=parser.parse_args()
    if args.resume_check_only and not args.resume:parser.error('--resume-check-only requires --resume')
    if args.resume and args.smoke_test:parser.error('--resume and --smoke-test are separate modes')
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    if DEVICE=='cpu':torch.set_num_threads(min(4,os.cpu_count() or 1))
    train_dataset = SKDKDataset(manifest_path=ROOT/TRAIN_MANIFEST,max_long_side=MAX_LONG_SIDE)
    val_dataset = SKDKDataset(manifest_path=ROOT/VAL_MANIFEST,max_long_side=MAX_LONG_SIDE)
    if len(train_dataset)!=5000 or len(val_dataset)!=1500:
        raise AssertionError('Proper K training requires exactly 5000 train and 1500 val samples')
    train_paths={r['path'] for r in train_dataset.rows};val_paths={r['path'] for r in val_dataset.rows}
    if train_paths & val_paths:raise AssertionError('Train/validation image overlap')
    for row in train_dataset.rows+val_dataset.rows:
        if 'real_20' in row['path']:raise AssertionError('Probe image in training/validation')
    model=SKDKModel().to(DEVICE)
    criterion=KLoss(positive_threshold=POSITIVE_THRESHOLD,positive_weight=POSITIVE_WEIGHT,
                    negative_weight=NEGATIVE_WEIGHT)
    optimizer=AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    scaler=torch.amp.GradScaler('cuda',enabled=DEVICE=='cuda')
    output_dir=ROOT/OUTPUT_DIR
    if not args.resume and any((output_dir/name).exists() for name in ['history.csv','best_k.pt','final_k.pt']):
        raise FileExistsError('Existing experiment history/checkpoints: use a fresh output directory to preserve them')
    output_dir.mkdir(parents=True,exist_ok=True)
    config=configuration(train_dataset,val_dataset,DEVICE)
    history=[];best_loss=float('inf');best_epoch=0;start_epoch=1
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=False)
        previous=checkpoint['configuration']
        for key in ['learning_rate','weight_decay','max_long_side','batch_size','positive_threshold',
                    'positive_weight','negative_weight','train_manifest_sha256','val_manifest_sha256','model']:
            if previous[key]!=config[key]:raise ValueError(f'Resume configuration differs: {key}')
        with (output_dir/'history.csv').open(newline='') as stream:
            history=list(csv.DictReader(stream))
        epochs=[int(row['epoch']) for row in history]
        if epochs!=list(range(1,int(checkpoint['epoch'])+1)):
            raise ValueError('Checkpoint must match the latest completed history epoch; no history is discarded')
        if not history:raise ValueError('Missing completed epoch history')
        if abs(float(history[-1]['val_k_loss'])-float(checkpoint['val_loss']))>1e-10:
            raise ValueError('Checkpoint/history validation loss mismatch')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        best_row=min(history,key=lambda row:float(row['val_k_loss']))
        best_loss=float(best_row['val_k_loss']);best_epoch=int(best_row['epoch'])
        best_checkpoint=torch.load(output_dir/'best_k.pt',map_location='cpu',weights_only=False)
        if abs(float(best_checkpoint['val_loss'])-best_loss)>1e-10:
            raise ValueError('Saved best checkpoint disagrees with validation history')
        torch.set_rng_state(checkpoint['torch_rng_state'])
        random.setstate(checkpoint['python_rng_state'])
        if DEVICE=='cuda':torch.cuda.set_rng_state_all(checkpoint['cuda_rng_states'])
        start_epoch=int(checkpoint['epoch'])+1
        print(f'Resumed epoch {checkpoint["epoch"]}; next epoch {start_epoch}/{EPOCHS}; '
              f'best validation loss {best_loss:.6f}',flush=True)
        if args.resume_check_only:
            print('Resume state validation PASS; no training performed and outputs unchanged.',flush=True)
            return
    else:
        (output_dir/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    print(f'Train samples: {len(train_dataset)}\nValidation samples: {len(val_dataset)}\n'
          f'Device: {DEVICE}\nTrainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n'
          f'Max long side: {MAX_LONG_SIDE}\nBatch size: {BATCH_SIZE}\nLearning rate: {LEARNING_RATE}\n'
          f'Epochs: {EPOCHS}\nSeed: {SEED}\nCUDA AMP: {scaler.is_enabled()}',flush=True)
    startup_sanity(model,criterion,train_dataset,val_dataset,DEVICE)
    if args.resume:
        with (output_dir/'visualisation_samples.csv').open(newline='') as stream:
            visual_rows=list(csv.DictReader(stream))
        index_by_id={row['sample_id']:i for i,row in enumerate(val_dataset.rows)}
        visual_indices=[index_by_id[row['sample_id']] for row in visual_rows]
        if len(visual_indices)!=5:raise ValueError('Expected five fixed validation visualisation samples')
    else:
        visual_indices=select_visualisations(val_dataset,output_dir)
        print('Saving fixed validation predictions at epoch 0...',flush=True)
        for index in visual_indices:save_prediction(model,val_dataset,index,0,output_dir,DEVICE)
    if args.smoke_test:
        # This begins epoch 1 on the actual train manifest, with explicit bounded
        # work. The partial validation cannot select a checkpoint or log an epoch.
        print('Beginning epoch 1: bounded smoke test, 2 train updates and 2 validation samples.',flush=True)
        start=time.perf_counter()
        before={key:value.detach().clone() for key,value in model.state_dict().items()}
        train_metrics=train_one_epoch(model,train_dataset,criterion,optimizer,DEVICE,scaler,max_samples=2)
        trained={key:value.detach().clone() for key,value in model.state_dict().items()}
        if not any(not torch.equal(before[key],trained[key]) for key in before):
            raise AssertionError('Training did not update model parameters')
        val_metrics=validate_one_epoch(model,val_dataset,criterion,DEVICE,max_samples=2)
        if any(not torch.equal(value,model.state_dict()[key]) for key,value in trained.items()):
            raise AssertionError('Validation changed model state')
        print_metrics('Train',train_metrics);print_metrics('Val',val_metrics)
        report=dict(mode='bounded startup/epoch-1 smoke test',completed_epochs=0,train_updates=2,
                    validation_samples=2,train_metrics=train_metrics,val_metrics=val_metrics,
                    training_parameters_changed=True,validation_parameters_unchanged=True,
                    seconds=time.perf_counter()-start,configuration=config)
        (output_dir/'smoke_test_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Smoke test complete. Full 20-epoch training remains pending; partial losses are not epoch results.',flush=True)
        return
    if start_epoch>EPOCHS:
        print('All requested epochs are already complete.',flush=True);return
    for epoch in range(start_epoch,EPOCHS+1):
        start=time.perf_counter();print(f'\nEpoch {epoch:02d}/{EPOCHS}',flush=True)
        train_metrics=train_one_epoch(model,train_dataset,criterion,optimizer,DEVICE,scaler)
        val_metrics=validate_one_epoch(model,val_dataset,criterion,DEVICE)
        print_metrics('Train',train_metrics);print_metrics('Val',val_metrics)
        row=dict(epoch=epoch,learning_rate=optimizer.param_groups[0]['lr'])
        row.update({f'train_{key}':value for key,value in train_metrics.items()})
        row.update({f'val_{key}':value for key,value in val_metrics.items()})
        history.append(row);write_csv(output_dir/'history.csv',history,HISTORY_FIELDS)
        best_loss,improved=maybe_save_best(best_loss,output_dir/'best_k.pt',epoch,model,optimizer,
                                          scaler,train_metrics,val_metrics,config)
        save_checkpoint(output_dir/'latest_k.pt',epoch,model,optimizer,scaler,train_metrics,val_metrics,config)
        if improved:best_epoch=epoch;print(f'New best validation K loss: {best_loss:.6f}',flush=True)
        if epoch in VISUALISATION_EPOCHS:
            for index in visual_indices:save_prediction(model,val_dataset,index,epoch,output_dir,DEVICE)
        print(f'Elapsed epoch time: {time.perf_counter()-start:.1f}s',flush=True)
    save_checkpoint(output_dir/'final_k.pt',EPOCHS,model,optimizer,scaler,train_metrics,val_metrics,config)
    print(f'\nBest validation loss: {best_loss:.6f}\nBest epoch: {best_epoch}\n'
          f'Final training loss: {train_metrics["k_loss"]:.6f}\n'
          f'Final validation loss: {val_metrics["k_loss"]:.6f}\nOutputs: {output_dir}',flush=True)


if __name__=='__main__':main()
