"""One fixed pretrained SuperPoint benchmark against the original clean Harris pilot."""

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import SuperPointForKeypointDetection, SuperPointImageProcessor

from skd.supervision.k_targets import (
    REPOSITORY_ROOT, find_clean_pilot, read_csv, save_csv, file_inventory, markdown_table,
)
from skd.tools.calibrate_k_detectors import match_points, compute_metrics

MODEL_ID = 'magic-leap-community/superpoint'
MODEL_REVISION = '734450e9ffe229074f5998494ddc615475cdb20a'
MODEL_CACHE = '/tmp/skd_superpoint_cache'
OUTPUT_DIRECTORY = REPOSITORY_ROOT / 'SKD_RESULTS/k_head-selection/superpoint_benchmark'
FAMILIES = dict(triangle=3, square=4, rectangle=4, pentagon=5, hexagon=6, circle=0)


class PretrainedSuperPointDetector:
    """Use library encoder and keypoint decoder unchanged; skip descriptor branch."""
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SuperPointForKeypointDetection.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE).eval().to(self.device)
        # Native size is mandatory; stock model detection defaults remain untouched.
        self.processor = SuperPointImageProcessor(do_resize=False, do_grayscale=True)
        config = self.model.config
        self.metadata = dict(implementation='Hugging Face Transformers SuperPointForKeypointDetection',
                             repository='https://github.com/huggingface/transformers',
                             package_version=importlib.metadata.version('transformers'),
                             torch_version=torch.__version__, model_id=MODEL_ID,
                             model_revision=MODEL_REVISION, detection_threshold=config.keypoint_threshold,
                             nms_radius=config.nms_radius, max_keypoints=config.max_keypoints,
                             border_removal_distance=config.border_removal_distance,
                             device=str(self.device), resize=False, batch_size=1,
                             grayscale='SuperPointImageProcessor NTSC RGB conversion (0.2989,0.5870,0.1140); identical grayscale RGB channels preserved',
                             rescale_factor=1/255, descriptors_computed=False,
                             score_map_geometry='Three stride-2 pooling stages: native integer pixel grid, score-map dimensions floor(H/8)*8 x floor(W/8)*8; no padding or coordinate rescaling',
                             packages_installed=[])
        snapshot = Path(MODEL_CACHE) / ('models--' + MODEL_ID.replace('/','--')) / 'snapshots' / MODEL_REVISION
        self.metadata['weight_checksums'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in snapshot.glob('*.safetensors')}
        if not self.metadata['weight_checksums']:
            raise ValueError('Pretrained weight checksum unavailable')

    @torch.inference_mode()
    def detect(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        values = self.processor(images=rgb, return_tensors='pt')['pixel_values'].to(self.device)
        if tuple(values.shape[-2:]) != bgr.shape[:2]:
            raise RuntimeError('Processor unexpectedly resized the native image')
        gray = self.model.extract_one_channel_pixel_values(values)
        encoded = self.model.encoder(gray, return_dict=True).last_hidden_state
        points, _scores = self.model.keypoint_decoder(encoded)
        coordinates = points.cpu().numpy().astype(np.float64).reshape(-1,2)
        if not np.isfinite(coordinates).all(): raise ValueError('Non-finite SuperPoint coordinates')
        height,width=bgr.shape[:2]
        if ((coordinates<0).any() or (coordinates[:,0]>=width).any() or (coordinates[:,1]>=height).any()):
            raise ValueError('SuperPoint coordinates outside native image')
        return coordinates


def original_clean_samples(archive_path):
    root=REPOSITORY_ROOT/'data/k_probe/synthetic_shapes'
    split=read_csv(archive_path.parent/'synthetic_split.csv')
    if len(split)!=120 or len({r['filename'] for r in split})!=120:
        raise ValueError('Original clean dataset provenance is ambiguous')
    if sum(r['split']=='validation' for r in split)!=40 or sum(r['split']=='calibration' for r in split)!=80:
        raise ValueError('Original held-out split must be 80/40')
    manifest={r['filename']:r for r in read_csv(root/'manifest.csv')}
    samples=[]
    for row in sorted(split,key=lambda r:r['filename']):
        filename=row['filename'];shape=row['shape']
        if shape not in FAMILIES or not re.fullmatch(shape+r'_\d{3}\.jpg',filename):
            raise ValueError(f'Not original clean sample: {filename}')
        if manifest[filename].get('variation_category','clean')!='clean':
            raise ValueError(f'Expanded sample rejected: {filename}')
        annotation=json.loads((root/'annotations'/Path(filename).with_suffix('.json')).read_text())
        gt=np.asarray(annotation['corners'],np.float64).reshape(-1,2)
        if annotation['shape']!=shape or len(gt)!=FAMILIES[shape]:raise ValueError(filename)
        samples.append(dict(filename=filename,shape=shape,split=row['split'],gt=gt,path=root/'images'/filename))
    if any(sum(r['shape']==s for r in samples)!=20 for s in FAMILIES):raise ValueError('Incorrect clean family balance')
    return samples


def read_image(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:raise ValueError(f'Cannot read {path}')
    return image


def save_preview(image, points, gt, label, path):
    canvas=image.copy()
    for point in points:
        cv2.circle(canvas,tuple(np.rint(point).astype(int)),3,(0,255,0),1)
    if gt is not None:
        for point in gt:
            cv2.drawMarker(canvas,tuple(np.rint(point).astype(int)),(255,0,255),cv2.MARKER_CROSS,11,1)
        label+=f' | GT corners: {len(gt)}'
    label+=f' | SuperPoint: {len(points)}'
    canvas=cv2.copyMakeBorder(canvas,35,0,0,max(0,440-canvas.shape[1]),cv2.BORDER_CONSTANT)
    cv2.putText(canvas,label,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),canvas):raise OSError(path)


def interpret_results(primary, shape_rows, real_summary):
    harris, superpoint = primary
    lines = []
    for key,label,higher in [('f1','held-out F1',True),('precision','held-out precision',True),
                             ('recall','held-out recall',True),('mean_localisation_error','matched-point localisation error',False)]:
        h,s=harris[key],superpoint[key]
        if h==s: lines.append(f"{label}: tied ({h:.3f}).")
        else:
            preferred='SuperPoint' if (s>h if higher else s<h) else 'Harris'
            lines.append(f"{label}: {preferred} has the {'higher' if higher else 'lower'} value "
                         f"(Harris {h:.3f}, SuperPoint {s:.3f}).")
    counts={r['detector']:r['mean'] for r in real_summary}
    if 'Harris' in counts:
        lines.append(f"Real mean density: Harris {counts['Harris']:.3f}, SuperPoint {counts['SuperPoint']:.3f}; counts are not accuracy.")
    circle=next(r for r in shape_rows if r['shape']=='circle')
    lines.append(f"Circle negative control across all 20 clean circles: {circle['fp']} false positives, "
                 f"{circle['mean_detections_per_image']:.3f} per image; primary held-out circle FP/image is "
                 f"{superpoint['circle_false_positives_per_image']:.3f} for SuperPoint versus "
                 f"{harris['circle_false_positives_per_image']:.3f} for Harris.")
    lines.append("This clean synthetic benchmark and unlabelled real probe do not alone justify replacing Harris. "
                 "SuperPoint's homographic-adaptation training can encode viewpoint-repeatability, "
                 "which matters for SKD's intended K local-geometry / V viewpoint-robustness separation.")
    return '\n\n'.join(lines)


def main():
    cv2.setNumThreads(2);torch.set_num_threads(2)
    archive_path,archived=find_clean_pilot()
    samples=original_clean_samples(archive_path)
    real_root=REPOSITORY_ROOT/'data/k_probe/real_20';real_images=sorted(real_root.glob('*.jpg'))
    if len(real_images)!=20:raise ValueError('Expected 20 real probes')
    if OUTPUT_DIRECTORY.exists():raise FileExistsError(f'Refusing to overwrite {OUTPUT_DIRECTORY}')
    protected_roots=[REPOSITORY_ROOT/'data/k_probe/synthetic_shapes',real_root,
                     archive_path.parent.parent,REPOSITORY_ROOT/'outputs/k_probe/baseline']
    protected=file_inventory(protected_roots)
    detector=PretrainedSuperPointDetector()  # Defaults frozen before examining any results.
    OUTPUT_DIRECTORY.mkdir(parents=True)
    (OUTPUT_DIRECTORY/'model_configuration.json').write_text(json.dumps(detector.metadata,indent=2)+'\n')
    records=[];image_rows=[];saved_shapes=set()
    for index,item in enumerate(samples,1):
        image=read_image(item['path']);points=detector.detect(image)
        matches=match_points(points,item['gt'],radius=3.)
        record=dict(shape=item['shape'],tp=len(matches),fp=len(points)-len(matches),
                    fn=len(item['gt'])-len(matches),error_sum=sum(m[2] for m in matches))
        metrics=compute_metrics([record],radius=3.)
        records.append(dict(record,split=item['split'],detected_count=len(points)))
        image_rows.append(dict(filename=item['filename'],shape=item['shape'],split=item['split'],
                               gt_count=len(item['gt']),detected_count=len(points),
                               **{k:metrics[k] for k in ['tp','fp','fn','precision','recall','f1','mean_localisation_error']}))
        if item['shape'] not in saved_shapes:
            save_preview(image,points,item['gt'],item['shape'],
                         OUTPUT_DIRECTORY/'visualisations/synthetic'/Path(item['filename']).with_suffix('.png'))
            saved_shapes.add(item['shape'])
        if index%20==0:print(f'Synthetic {index}/120',flush=True)
    summaries=[]
    for split in ['all','calibration','validation']:
        subset=[r for r in records if split=='all' or r['split']==split]
        summaries.append(dict(split=split,num_images=len(subset),**compute_metrics(subset)))
    shape_rows=[]
    for shape in FAMILIES:
        subset=[r for r in records if r['shape']==shape]
        metrics=compute_metrics(subset)
        shape_rows.append(dict(shape=shape,num_images=len(subset),**metrics,
                               mean_detections_per_image=float(np.mean([r['detected_count'] for r in subset]))))
    selected_fields=['precision','recall','f1','mean_localisation_error','false_positives_per_image','circle_false_positives_per_image']
    heldout=next(r for r in summaries if r['split']=='validation')
    primary=[dict(detector='Harris',**{k:archived['validation_metrics']['harris'][k] for k in selected_fields}),
             dict(detector='SuperPoint',**{k:heldout[k] for k in selected_fields})]
    previous_path=archive_path.parent.parent/'calibrated_real/calibrated_counts.csv'
    previous={r['image']:int(r['num_keypoints']) for r in read_csv(previous_path) if r['detector']=='harris'} if previous_path.exists() else {}
    if previous and set(previous)!={p.name for p in real_images}:raise ValueError('Archived real Harris counts incomplete')
    real_rows=[];real_comparison=[]
    for index,path in enumerate(real_images,1):
        image=read_image(path);points=detector.detect(image)
        real_rows.append(dict(filename=path.name,native_height=image.shape[0],native_width=image.shape[1],superpoint_keypoints=len(points)))
        if previous:
            harris=previous[path.name]
            real_comparison.append(dict(filename=path.name,harris_keypoints=harris,superpoint_keypoints=len(points),
                                        absolute_difference=abs(len(points)-harris),
                                        superpoint_to_harris_ratio=len(points)/harris if harris else None))
        save_preview(image,points,None,path.stem,OUTPUT_DIRECTORY/'visualisations/real'/path.name)
        print(f'Real {index}/20: {path.name}: {len(points)} keypoints',flush=True)
    real_summary=[]
    for name,counts in [('Harris',list(previous.values())),('SuperPoint',[r['superpoint_keypoints'] for r in real_rows])]:
        if counts:real_summary.append(dict(detector=name,mean=float(np.mean(counts)),median=float(np.median(counts)),min=min(counts),max=max(counts)))
    for name,rows in [('synthetic_superpoint_results.csv',image_rows),('synthetic_superpoint_summary.csv',summaries),
                      ('synthetic_superpoint_by_shape.csv',shape_rows),('harris_vs_superpoint_synthetic.csv',primary),
                      ('real_superpoint_counts.csv',real_rows),('real_summary.csv',real_summary)]:
        save_csv(OUTPUT_DIRECTORY/name,rows)
    if real_comparison:save_csv(OUTPUT_DIRECTORY/'real_harris_vs_superpoint_counts.csv',real_comparison)
    report=markdown_table(['Detector','Precision','Recall','F1','Loc Error px','FP/Image','Circle FP/Image'],[
        [r['detector']]+[f'{r[k]:.3f}' for k in selected_fields] for r in primary])
    report+='\n\nSuperPoint by shape — all 120 clean images (secondary descriptive result):\n\n'
    report+=markdown_table(['Shape','Images','Precision','Recall','F1','Loc Error px','Mean Detections'],[
        [r['shape'].title(),r['num_images']]+(['N/A']*4 if r['shape']=='circle' else [f'{r[k]:.3f}' for k in selected_fields[:4]])
        +[f"{r['mean_detections_per_image']:.3f}"] for r in shape_rows])
    circle=next(r for r in shape_rows if r['shape']=='circle')
    report+=f"\n\nCircle total false positives over 20 clean images: {circle['fp']}.\n\n"
    if real_comparison:
        report+=markdown_table(['Image','Harris Count','SuperPoint Count','SP/Harris Ratio'],[
            [r['filename'],r['harris_keypoints'],r['superpoint_keypoints'],f"{r['superpoint_to_harris_ratio']:.3f}" if r['superpoint_to_harris_ratio'] is not None else 'N/A'] for r in real_comparison])
    else:report+=markdown_table(['Image','SuperPoint Count'],[[r['filename'],r['superpoint_keypoints']] for r in real_rows])
    report+='\n\n'+markdown_table(['Detector','Mean Keypoints/Image','Median Keypoints/Image','Min','Max'],[
        [r['detector'],f"{r['mean']:.3f}",f"{r['median']:.3f}",r['min'],r['max']] for r in real_summary])
    report+='\n\n'+interpret_results(primary,shape_rows,real_summary)
    (OUTPUT_DIRECTORY/'results_tables.md').write_text(report+'\n')
    (OUTPUT_DIRECTORY/'README.md').write_text('# Fixed pretrained SuperPoint vs clean-pilot Harris\n\n'
        'One off-the-shelf benchmark, no training, fine-tuning, threshold sweep or parameter selection. '
        'All 120 original clean samples are identified by the archived pilot split plus original naming and manifest metadata. '
        f'Pilot archive: `{archive_path.parent.relative_to(REPOSITORY_ROOT)}`. '
        'Primary comparison uses the exact original 40 held-out validation images; per-shape table uses all 120 as secondary description. '
        'The installed Transformers encoder and keypoint decoder run unchanged. Descriptor branch is skipped. '
        'All native images are processed at batch size 1, without resampling or padding. Pooling can omit up to 7 '
        'bottom/right pixels from the native score map on non-multiple-of-8 sizes; output coordinates remain in the native pixel frame. '
        'No package was installed. Pretrained weights were downloaded from Hugging Face; exact revision and checksums are recorded.\n\n'
        'Model card: https://huggingface.co/magic-leap-community/superpoint\n\n'
        'Configuration:\n```json\n'+json.dumps(detector.metadata,indent=2)+'\n```\n\n'
        'Matching reuses the calibration greedy nearest-distance one-to-one helper, radius 3 px. '
        'Counts are micro-aggregated before precision/recall/F1. Localisation is mean matched distance, '
        'normalised by 3; no matches receive a conservative 3-pixel sentinel. CSV zero-denominator metrics '
        'are 0 by original calibration convention. Circle table entries use N/A because geometry has zero GT; '
        'its predictions are all false positives. Green rings mark SuperPoint predictions; magenta crosses mark GT.\n\n'
        'Archived real Harris counts are pilot-calibrated transfer counts. Real images have no GT, '
        'so counts and visual appearance do not establish detection quality. '
        'SuperPoint was trained with synthetic geometry and homographic adaptation and can encode viewpoint-repeatability '
        '(https://arxiv.org/abs/1712.07629). It may therefore mix K local geometric quality and V viewpoint robustness. '
        'This experiment does not automatically replace Harris as the teacher.\n\n'+report+'\n')
    if protected!=file_inventory(protected_roots):raise RuntimeError('Protected dataset/archive/baseline changed')
    print('\n'+report)
    print(f'\nOutputs: {OUTPUT_DIRECTORY}')


if __name__=='__main__':
    main()
