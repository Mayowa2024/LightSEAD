"""Internal-only native / count-matched K* detection coverage and retention."""
from collections import defaultdict
from pathlib import Path
import json
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from skd.utils.nms import extract_keypoints
from skd.training.kstar_data import CLASSES,loader
from skd.training.kstar_loss import CorrectiveKLoss,centre_losses


def nearest(gt,points):
    return cKDTree(points).query(gt)[0] if len(points) and len(gt) else np.full(len(gt),np.inf)


def new_cell():
    return dict(samples=0,points=0,native_detections=0,matched_detections=0,baseline_detections=0,
        **{f'{kind}_{r}':0 for kind in ('native','matched','baseline','retained') for r in (2,5,10)},
        **{f'{kind}_{p}_{r}':0 for kind in ('native','matched','baseline','denominator') for p in CLASSES for r in (2,5,10)},
        teacher_K_covered_5=0,teacher_KVA_covered_5=0,
        teacher_reference_compatible_samples=0,teacher_reference_compatible_points=0,
        compatible_K_correct_5=0,compatible_KVA_correct_5=0,
        compatible_student_native_correct_5=0,compatible_student_matched_correct_5=0)


def finish(c):
    result=dict(c)
    for k in ('native','matched','baseline'):
        for r in (2,5,10):result[f'{k}_recall_{r}']=100*c[f'{k}_{r}']/c['points'] if c['points'] else None
    for k in ('native','matched','baseline'):
        result[f'{k}_mean_detections']=c[k+'_detections']/c['samples'] if c['samples'] else None
    for r in (2,5):result[f'retention_{r}']=100*c[f'retained_{r}']/c['baseline_detections'] if c['baseline_detections'] else None
    for k in ('native','matched','baseline'):
        for p in CLASSES:
            for r in (2,5):
                den=c[f'denominator_{p}_{r}'];result[f'{k}_{p}_recall_{r}']=100*c[f'{k}_{p}_{r}']/den if den else None
    gain=c['compatible_KVA_correct_5']-c['compatible_K_correct_5']
    for kind in ('native','matched'):
        result[f'teacher_gain_retention_{kind}_5']=100*(c[f'compatible_student_{kind}_correct_5']-c['compatible_K_correct_5'])/gain if gain>0 else None
    return result


@torch.no_grad()
def evaluate(student,teacher,dataset,indices,device,batch_size=1,workers=2,on_progress=lambda n,total:None):
    assert dataset.split=='calibration'
    student.eval();teacher.eval()
    cells=defaultdict(new_cell);criterion=CorrectiveKLoss();losses=[];class_losses=defaultdict(list)
    started=time.monotonic();done=0
    for samples in loader(dataset,indices=indices,batch_size=batch_size,workers=workers):
        # Evaluation stays FP32 to match the original frozen K detector.
        for s in samples:
            im=s['image'][None].to(device)
            z=student(im).float();tz=teacher(im).float()
            if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite calibration logits')
            detected=extract_keypoints(z,threshold=.65,nms_radius=1,max_keypoints=None)[0].cpu().numpy()
            baseline=extract_keypoints(tz,threshold=.65,nms_radius=1,max_keypoints=None)[0].cpu().numpy()
            matched=detected[:len(baseline)]
            scale=s['scale'];native=detected[:,:2]/scale;baseline_xy=baseline[:,:2]/scale;matched_xy=matched[:,:2]/scale
            gt=s['centres_native'];errors={k:nearest(gt,xy) for k,xy in [('native',native),('matched',matched_xy),('baseline',baseline_xy)]}
            retained=nearest(baseline_xy,native)
            r=criterion(z,tz.sigmoid(),s['target'][None].to(device),s['mask'][None].to(device))
            losses.append({k:float(v) for k,v in r.items()})
            for k,v in centre_losses(z,[s]).items():
                if v is not None:class_losses[k].append(v)
            for key in ('all',s['meta']['supervision_family']):
                c=cells[key];c['samples']+=1;c['points']+=len(gt)
                c['native_detections']+=len(detected);c['matched_detections']+=len(matched);c['baseline_detections']+=len(baseline)
                c['teacher_K_covered_5']+=int(s['teacher_k_hit_5'].sum());c['teacher_KVA_covered_5']+=int(s['teacher_kva_hit_5'].sum())
                if np.array_equal(errors['baseline']<=5,s['teacher_k_hit_5']):
                    c['teacher_reference_compatible_samples']+=1;c['teacher_reference_compatible_points']+=len(gt)
                    c['compatible_K_correct_5']+=int(s['teacher_k_hit_5'].sum())
                    c['compatible_KVA_correct_5']+=int(s['teacher_kva_hit_5'].sum())
                    for kind in ('native','matched'):c[f'compatible_student_{kind}_correct_5']+=int((errors[kind]<=5).sum())
                for t in (2,5,10):
                    c[f'retained_{t}']+=int((retained<=t).sum())
                    for kind,e in errors.items():c[f'{kind}_{t}']+=int((e<=t).sum())
                    for p in CLASSES:
                        mask=s['classes']==p;c[f'denominator_{p}_{t}']+=int(mask.sum())
                        for kind,e in errors.items():c[f'{kind}_{p}_{t}']+=int((e[mask]<=t).sum())
            done+=1
            if done%100==0 or done==len(indices):on_progress(done,len(indices))
    metrics={k:finish(c) for k,c in cells.items()}
    paired=[v for k,v in metrics.items() if k not in ('all','K_REPLAY') and v['points']>0]
    score=tuple(float(np.mean([v[f'matched_recall_{t}'] for v in paired])) for t in (5,2))+(metrics['all']['retention_5'],)
    return dict(metrics=metrics,selection_score=score,
        losses={k:float(np.mean([r[k] for r in losses])) for k in losses[0]},
        provenance_centre_BCE={k:float(np.mean(v)) for k,v in class_losses.items()},
        samples=done,elapsed_seconds=time.monotonic()-started,
        selection_definition='macro count-matched recall@5 across populated non-replay families; then @2; then original-K retention@5',
        baseline_inference='Original frozen K, FP32, same regenerated target input; native .65/NMS1/no Top-K',
        teacher_gain_retention='Descriptive (student_correct5 - stored_K_correct5)/(stored_KVA_correct5 - stored_K_correct5), only over samples whose recomputed baseline per-point @5 hits exactly reproduce stored K hits. Native and count-matched variants recorded; support explicit; undefined when teacher gain is zero; can exceed100%. Historical KVA has native output budget, so this is not an equal-count teacher comparison.')


@torch.no_grad()
def visual_audit(student,teacher,dataset,indices,device,out):
    from PIL import Image,ImageDraw,ImageFont
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for i in indices:
        s=dataset[i];im=s['image'][None].to(device)
        z=student(im);tz=teacher(im)
        points=extract_keypoints(z,.65,1,None)[0].cpu().numpy()
        original=extract_keypoints(tz,.65,1,None)[0].cpu().numpy()
        rgb=np.rint(s['image'].permute(1,2,0).numpy()*255).clip(0,255).astype(np.uint8)
        image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
        for x,y in s['centres']:draw.ellipse((x-3,y-3,x+3,y+3),outline='#ffe16b',width=1)
        for x,y,_ in original:draw.line((x-2,y,x+2,y),fill='#36d9ff',width=1);draw.line((x,y-2,x,y+2),fill='#36d9ff',width=1)
        for x,y,_ in points:draw.rectangle((x-2,y-2,x+2,y+2),outline='#43ff8c',width=1)
        name=s['meta']['sample_id']+'.png';image.save(out/name)
        records.append(dict(sample_id=s['meta']['sample_id'],family=s['meta']['supervision_family'],
            classes={k:int((s['classes']==k).sum()) for k in CLASSES},file=name,
            original_K_count=len(original),student_count=len(points)))
    (out/'examples.json').write_text(json.dumps(dict(examples=records,
        legend='Yellow rings: trusted persistent centres. Cyan +: original K. Green squares: K*. Internal calibration only.'),indent=2)+'\n')
