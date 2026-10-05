"""Deterministic K-v1 selection and native-coordinate frozen Harris caches.

Sources are read-only. Re-running an identical selection verifies/reuses labels;
existing, different manifests or caches fail loudly rather than being overwritten.
Local ROS2 images are confirmed right-camera frames: an explicit CLI exception
or replacement allocation is required until the camera constraint is resolved.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skd.supervision.k_targets import KTargetGenerator, REPOSITORY_ROOT, FROZEN_HARRIS, find_clean_pilot

SEED = 42
ROOT = REPOSITORY_ROOT
INVENTORY = ROOT / 'SKD_RESULTS/data_inventory'
SPLITS = ROOT / 'data/splits'
CACHE = ROOT / 'data/processed/k_targets'
REPORTS = ROOT / 'SKD_RESULTS/k_training_data'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
ORDER = ['Mapillary', 'KITTI', '4Seasons', 'RobotCar', 'Local ROS2']
QUOTAS = {'Mapillary': (2000,600), 'KITTI': (1200,400), '4Seasons': (1500,400), 'RobotCar': (150,50), 'Local ROS2': (150,50)}
KITTI_TRAIN = ['00','01','02','03','04','05','07','09','10']
KITTI_VAL = ['08']
FOUR_VAL = ['recording_2021-01-07_13-12-23', 'recording_2021-05-10_19-15-19']
FIELDS = ['sample_id','path','k_target_path','dataset','subset','sequence','camera','native_width','native_height','num_harris_keypoints','condition','frame_id','source_split','source_frame_index','source_sha256','pixel_sha256']
TEACHER_JSON = json.dumps(FROZEN_HARRIS,sort_keys=True)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def markdown(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rows])


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            result.update(chunk)
    return result.hexdigest()


def timestamp(path):
    return int(__import__('re').search(r'(\d+)(?:RGB)?$',path.stem).group(1))


def uniform(files, count):
    require(len(files)>=count>0,f'Insufficient pool: {len(files)} for {count}')
    indices = [round(j*(len(files)-1)/(count-1)) for j in range(count)] if count>1 else [len(files)//2]
    require(len(set(indices))==count,'Uniform sample repeats indices')
    return [(index,files[index]) for index in indices]


def distribute(total, names):
    return {name:total//len(names)+(i<total%len(names)) for i,name in enumerate(sorted(names))}


def ros2_provenance(path):
    bag = Path('/home/teleopbike/Documents/rosbags/campus-driving/imagery-08-25/rosbag2_2025_08_20-12_28_19/rosbag2_2025_08_20-12_28_19_0.db3')
    require(bag.exists(),'ROS2 provenance bag is missing')
    with sqlite3.connect(bag.as_uri()+'?mode=ro',uri=True) as database:
        records = database.execute('SELECT t.name,m.timestamp FROM messages m JOIN topics t ON m.topic_id=t.id').fetchall()
    topics = defaultdict(set)
    for topic,stamp in records: topics[topic].add(int(stamp))
    stamps = {timestamp(p) for p in Path(path).iterdir() if p.suffix.lower() in EXTENSIONS}
    require(stamps <= topics['/right/image_raw'],'ROS2 pool no longer matches confirmed source topic')
    require(not stamps & topics['/left/image_raw'],'ROS2 pool also matches left-topic timestamps')
    return {'bag':str(bag),'confirmed_topic':'/right/image_raw','matching_images':len(stamps),'camera':'right',
            'note':'Camera model/extrinsics not inferred; topic and source recording verified by all filename timestamps.'}


def discover():
    for name in ['dataset_inventory.csv','resolution_inventory.csv','dataset_inventory.md','frame_density_inventory.csv']:
        require((INVENTORY/name).exists(),f'Missing prior inventory: {name}')
    rows = read_csv(INVENTORY/'dataset_inventory.csv')
    # Read all prerequisite reports, retaining their fingerprints for provenance.
    metadata = {name:sha256(INVENTORY/name) for name in ['dataset_inventory.csv','resolution_inventory.csv','dataset_inventory.md','frame_density_inventory.csv']}
    sources = {}
    aliases = {'4seasons':'4Seasons','OxfordRobotCar':'RobotCar','Local extracted ROS2':'Local ROS2'}
    for row in rows:
        dataset = aliases.get(row['dataset'],row['dataset'])
        if dataset not in ORDER or row['relationship']!='independent':continue
        if dataset in {'KITTI','4Seasons'} and row['camera']!='left':continue
        if dataset=='Mapillary' and row['subset'] not in {'training','validation'}:continue
        path = Path(row['path']).resolve()
        require(path.is_dir(),f'Source missing: {path}')
        files = sorted(p.resolve() for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        require(len(files)==int(row['num_images']),f'Inventory count changed: {path}')
        if dataset!='Mapillary':files.sort(key=timestamp)
        require((dataset,row['subset']) not in sources,f'Ambiguous source: {dataset} {row["subset"]}')
        sources[dataset,row['subset']] = dict(row,files=files)
    require(all(any(key[0]==name for key in sources) for name in ORDER),'Required dataset absent')
    return sources,metadata


def exclusion_set():
    probe = ROOT/'data/k_probe/real_20'
    manifest = read_csv(probe/'manifest.csv')
    require(len(manifest)==20,'Expected 20 documented real_20 probes')
    paths = {Path(r['original_path']).resolve() for r in manifest}
    paths |= {p.resolve() for p in probe.iterdir() if p.suffix.lower() in EXTENSIONS}
    hashes = {sha256(p) for p in paths if p.exists()}
    return paths,hashes


def select(sources, exclusions, replacement=False):
    selected = {'train':[], 'val':[]}; allocations=[]; buffers=[]
    quotas = dict(QUOTAS)
    if replacement:
        quotas['Mapillary']=(2150,650);quotas['Local ROS2']=(0,0)
    def add(dataset, subset, split, count, candidates=None, offset=0, source_split=None):
        source = sources[dataset,subset]
        all_files = source['files']
        frame_indices = {str(p):i for i,p in enumerate(all_files)}
        files = [p for p in (all_files if candidates is None else candidates) if p not in exclusions]
        if dataset=='Mapillary':
            sampled = [(frame_indices[str(p)],p) for p in random.Random(SEED).sample(files,count)]
        else:sampled = [(frame_indices[str(p)],p) for _,p in uniform(files,count)]
        camera = 'right' if dataset=='Local ROS2' else source['camera']
        for frame_index,p in sampled:
            sample_id = dataset.lower().replace(' ','_')+'_'+hashlib.sha256(str(p).encode()).hexdigest()[:24]
            selected[split].append(dict(sample_id=sample_id,path=str(p),k_target_path=str((CACHE/split/(sample_id+'.npz')).resolve()),dataset=dataset,subset=subset,sequence=subset,camera=camera,native_width='',native_height='',num_harris_keypoints='',condition=source['condition'],frame_id=p.stem,source_split=source_split or split,source_frame_index=frame_index,source_sha256='',pixel_sha256=''))
        allocations.append(dict(dataset=dataset,split=split,subset=subset,count=count,candidate_pool=len(files),first_source_index=min(x[0] for x in sampled),last_source_index=max(x[0] for x in sampled),minimum_selected_index_gap=min((b-a for a,b in zip(sorted(x[0] for x in sampled),sorted(x[0] for x in sampled)[1:])),default=0)))
    for split,index,subset in [('train',0,'training'),('val',1,'validation')]:
        add('Mapillary',subset,split,quotas['Mapillary'][index],source_split=subset)
    for split,names,total in [('train',KITTI_TRAIN,1200),('val',KITTI_VAL,400)]:
        for name,n in distribute(total,names).items():add('KITTI',name,split,n)
    four_train = sorted(key[1] for key in sources if key[0]=='4Seasons' and key[1] not in FOUR_VAL)
    require(len(four_train)==6,'Expected six training 4Seasons traversals')
    for split,names,total in [('train',four_train,1500),('val',FOUR_VAL,400)]:
        for name,n in distribute(total,names).items():add('4Seasons',name,split,n)
    for dataset in ['RobotCar','Local ROS2']:
        if replacement and dataset=='Local ROS2':continue
        names = [key[1] for key in sources if key[0]==dataset]
        require(len(names)==1,f'Expected one timestamp pool for {dataset}')
        subset=names[0];files=sources[dataset,subset]['files'];n=len(files)
        # First 60% train; final 20% validation; middle 20% deliberately unused.
        train_stop=math.floor(.6*n);val_start=math.ceil(.8*n)
        add(dataset,subset,'train',quotas[dataset][0],files[:train_stop],source_split='temporal_train_block')
        add(dataset,subset,'val',quotas[dataset][1],files[val_start:],source_split='temporal_val_block')
        unit=1e6 if dataset=='RobotCar' else 1e9
        buffers.append(dict(dataset=dataset,subset=subset,total_source_images=n,train_block_first=0,train_block_last=train_stop-1,buffer_first=train_stop,buffer_last=val_start-1,unused_buffer_images=val_start-train_stop,val_block_first=val_start,val_block_last=n-1,buffer_boundary_time_seconds=(timestamp(files[val_start])-timestamp(files[train_stop-1]))/unit))
    for split in selected:selected[split].sort(key=lambda r:(ORDER.index(r['dataset']),r['subset'],r['path']))
    return selected,allocations,buffers,quotas


def validate_selection(selected, exclusions, quotas, allow_right):
    both=selected['train']+selected['val']
    require(len(selected['train'])==5000 and len(selected['val'])==1500,'Wrong total allocation')
    require(len({r['sample_id'] for r in both})==6500,'Duplicate sample IDs')
    require(len({r['path'] for r in both})==6500,'Repeated source paths / split overlap')
    require(len({r['k_target_path'] for r in both})==6500,'Repeated cache paths')
    for split,index in [('train',0),('val',1)]:
        counts=Counter(r['dataset'] for r in selected[split])
        require(all(counts[d]==quotas[d][index] for d in ORDER),f'Wrong dataset quotas: {split}')
    for r in both:
        p=Path(r['path'])
        require(p.is_file() and p.is_absolute(),f'Invalid source: {p}')
        require(p.resolve() not in exclusions,'Probe original selected')
        require(not any(x in str(p) for x in ['KITTI_modified','KITTI_variants','real_20','synthetic_shapes','carla_slam_data']),f'Forbidden source: {p}')
        require(r['dataset']!='CARLA','CARLA selected')
        if r['dataset'] in {'KITTI','4Seasons'}:require(r['camera']=='left','Stereo right frame selected')
        require(r['camera']!='right' or (allow_right and r['dataset']=='Local ROS2'),'Right frame selected without explicitly authorised ROS2 exception')
        if r['dataset']=='KITTI':require(r['sequence']!='06','KITTI 06 selected')
    for dataset in ['KITTI','4Seasons']:
        a={r['sequence'] for r in selected['train'] if r['dataset']==dataset}
        b={r['sequence'] for r in selected['val'] if r['dataset']==dataset}
        require(not a&b,f'Sequence leak: {dataset}')
    for dataset in ['RobotCar','Local ROS2']:
        a=[int(r['source_frame_index']) for r in selected['train'] if r['dataset']==dataset]
        b=[int(r['source_frame_index']) for r in selected['val'] if r['dataset']==dataset]
        if a:require(max(a)<min(b),f'Temporal interleaving: {dataset}')
    require({r['source_split'] for r in selected['train'] if r['dataset']=='Mapillary'}=={'training'},'Mapillary train source wrong')
    require({r['source_split'] for r in selected['val'] if r['dataset']=='Mapillary'}=={'validation'},'Mapillary val source wrong')


def validate_images(selected, excluded_hashes):
    seen_files=set();seen_pixels=set();stats={}
    for i,r in enumerate(selected['train']+selected['val'],1):
        p=Path(r['path']);stat=p.stat();file_hash=sha256(p)
        require(file_hash not in excluded_hashes,f'Exact probe byte match: {p}')
        require(file_hash not in seen_files,f'Duplicate source image bytes: {p}')
        with Image.open(p) as im:
            im.load();rgb=im.convert('RGB');width,height=rgb.size
            pixel_hash=hashlib.sha256(f'{width}x{height}:RGB:'.encode()+rgb.tobytes()).hexdigest()
        require(pixel_hash not in seen_pixels,f'Duplicate decoded RGB image: {p}')
        seen_files.add(file_hash);seen_pixels.add(pixel_hash)
        r.update(native_width=width,native_height=height,source_sha256=file_hash,pixel_sha256=pixel_hash)
        stats[str(p)]=(stat.st_size,stat.st_mtime_ns)
        if i%250==0:print(f'Validated native source images: {i}/6500',flush=True)
    return stats


def validate_cache(path,row):
    with np.load(path,allow_pickle=False) as data:
        points=data['keypoints'];h=int(data['native_height']);w=int(data['native_width'])
        require(points.ndim==2 and points.shape[1]==2,f'Wrong keypoint shape: {path}')
        require(points.dtype in [np.dtype('int32'),np.dtype('float32')],f'Wrong point dtype: {path}')
        require(np.isfinite(points).all(),f'Non-finite keypoints: {path}')
        require((h,w)==(int(row['native_height']),int(row['native_width'])),f'Native dimensions mismatch: {path}')
        require(((points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)).all(),f'Out of bounds points: {path}')
        require(str(data['sample_id'].item())==row['sample_id'] and str(data['image_path'].item())==row['path'],f'Cache source mismatch: {path}')
        require(str(data['source_sha256'].item())==row['source_sha256'],f'Cache stale source: {path}')
        require(str(data['teacher_parameters'].item())==TEACHER_JSON,f'Cache stale teacher: {path}')
        return len(points)


def cache_labels(selected):
    teacher=KTargetGenerator(block_size=5,ksize=5,harris_k=.04,threshold_fraction=.05)
    require(dict(blockSize=teacher.block_size,ksize=teacher.ksize,k=teacher.harris_k,response_threshold_fraction=teacher.threshold_fraction)==FROZEN_HARRIS,'Teacher parameter mismatch')
    generated=0;reused=0
    for i,r in enumerate(selected['train']+selected['val'],1):
        path=Path(r['k_target_path'])
        if path.exists():
            count=validate_cache(path,r);reused+=1
        else:
            with Image.open(r['path']) as image:
                image.load();rgb=np.asarray(image.convert('RGB'))
            require(rgb.shape[:2]==(r['native_height'],r['native_width']),'Image dimension changed after validation')
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            # Reuse the actual teacher detector. This is exactly the grayscale
            # supplied by its RGB-tensor wrapper, without a large float tensor.
            points=teacher._detect_harris(gray)
            temporary=path.with_suffix('.npz.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,keypoints=points.astype(np.int32,copy=False),native_height=np.int32(r['native_height']),native_width=np.int32(r['native_width']),image_path=r['path'],sample_id=r['sample_id'],source_sha256=r['source_sha256'],teacher_parameters=TEACHER_JSON)
            temporary.replace(path)
            count=validate_cache(path,r);generated+=1
        r['num_harris_keypoints']=count
        if i%50==0 or i==6500:print(f'Native Harris labels: {i}/6500; generated={generated}, reused={reused}; {r["dataset"]}',flush=True)
    return generated,reused


def check_existing_manifest(path, rows):
    if not path.exists():return
    previous=read_csv(path)
    require(len(previous)==len(rows),f'Existing manifest has different selection: {path}')
    expected={r['sample_id']:r for r in rows}
    require({r['sample_id'] for r in previous}==set(expected),f'Existing sample IDs differ: {path}')
    for r in previous:
        for key in FIELDS:
            # A previous interrupted run can have counts blank. Everything else must match.
            if key=='num_harris_keypoints':continue
            require(str(r[key])==str(expected[r['sample_id']][key]),f'Existing manifest field differs: {key} {path}')


def make_reports(selected, allocations, buffers, metadata, provenance, allow_right, replacement, generated, reused):
    summaries=[]
    for split in ['train','val']:
        rows_out=[]
        for dataset in ORDER:
            rows=[r for r in selected[split] if r['dataset']==dataset]
            if not rows:continue
            values=[int(r['num_harris_keypoints']) for r in rows]
            sizes=Counter((int(r['native_width']),int(r['native_height'])) for r in rows);main=sizes.most_common(1)[0][0]
            summary=dict(dataset=dataset,split=split,num_images=len(rows),mean_harris_keypoints=statistics.mean(values),median_harris_keypoints=statistics.median(values),min_harris_keypoints=min(values),max_harris_keypoints=max(values),zero_keypoint_images=values.count(0),mean_native_width=statistics.mean(int(r['native_width']) for r in rows),mean_native_height=statistics.mean(int(r['native_height']) for r in rows),main_resolution=f'{main[0]}x{main[1]}',unique_resolution_count=len(sizes))
            summaries.append(summary);rows_out.append(summary)
        write_csv(REPORTS/f'k_{split}_summary.csv',rows_out)
    write_csv(REPORTS/'k_harris_count_by_dataset.csv',summaries)
    write_csv(REPORTS/'sequence_allocation.csv',allocations)
    write_csv(REPORTS/'temporal_buffers.csv',buffers)
    zeros=[dict(split=split,sample_id=r['sample_id'],dataset=r['dataset'],path=r['path']) for split in selected for r in selected[split] if r['num_harris_keypoints']==0]
    write_csv(REPORTS/'zero_keypoint_images.csv',zeros,fields=['split','sample_id','dataset','path'])
    first=markdown(['Dataset','Train','Validation'],[[d,sum(r['dataset']==d for r in selected['train']),sum(r['dataset']==d for r in selected['val'])] for d in ORDER]+[['TOTAL',5000,1500]])
    second=markdown(['Dataset','Train sequences/traversals','Validation sequences/traversals'],[[d,', '.join(sorted({r['sequence'] for r in selected['train'] if r['dataset']==d}))+(' (first 60%)' if d in {'RobotCar','Local ROS2'} and any(r['dataset']==d for r in selected['train']) else ''),', '.join(sorted({r['sequence'] for r in selected['val'] if r['dataset']==d}))+(' (last 20%)' if d in {'RobotCar','Local ROS2'} and any(r['dataset']==d for r in selected['val']) else '')] for d in ORDER])
    third=markdown(['Dataset','Split','Images','Mean K','Median K','Min K','Max K'],[[r['dataset'],r['split'],r['num_images'],f'{r["mean_harris_keypoints"]:.3f}',f'{r["median_harris_keypoints"]:.3f}',r['min_harris_keypoints'],r['max_harris_keypoints']] for r in summaries])
    fourth=markdown(['Dataset','Split','Main Resolution','Unique Resolutions'],[[r['dataset'],r['split'],r['main_resolution'],r['unique_resolution_count']] for r in summaries])
    validation = dict(train_rows=5000,val_rows=1500,path_overlap=0,duplicate_sample_ids=0,duplicate_source_bytes=0,duplicate_decoded_pixels=0,real_20_overlap=0,CARLA_rows=0,KITTI_modified_rows=0,KITTI_variants_rows=0,KITTI_06_rows=0,stereo_right_duplicate_rows=0,right_camera_rows=sum(r['camera']=='right' for rows in selected.values() for r in rows),authorised_standalone_ROS2_right_exception=allow_right,cached_train_labels=5000,cached_val_labels=1500,zero_keypoint_images=len(zeros))
    (REPORTS/'preparation_metadata.json').write_text(json.dumps(dict(seed=SEED,teacher=FROZEN_HARRIS,inventory_sha256=metadata,ROS2_provenance=provenance,ROS2_replaced_with_Mapillary=replacement,validation=validation,labels_generated_this_run=generated,labels_reused_this_run=reused),indent=2)+'\n')
    notes='''Seed 42; Mapillary uses its official training/validation pools. Every sequential source is uniformly sampled across its assigned recording/block. KITTI 06 is excluded entirely; nine train sequences receive 133 or 134 images each. Six 4Seasons train recordings receive 250 images each; winter business-campus and May-evening traversals receive 200 validation images each. Holding out a recording prevents adjacent-frame leakage but does not guarantee geographically distinct scenes (e.g. fall/winter campus revisits).

RobotCar and local ROS2 use first-60% training and last-20% validation blocks with the intervening 20% unused. These remain within-recording splits, so scene revisits are still possible. Exact source-index boundaries and measured timestamp gaps are in temporal_buffers.csv.

The 20 probe images and every documented original source path are excluded. Source-byte SHA256 and decoded RGB hashes are unique across all 6500 selected images. All 6500 source images were fully decoded before running Harris. File statistics and source hashes are checked around label generation. Image orientation is the stored raster, with no EXIF rotation, resize or copy.

Native RGB is converted using OpenCV COLOR_RGB2GRAY and passed directly to the existing KTargetGenerator._detect_harris; this is the same uint8 grayscale input produced by its RGB-tensor wrapper. No additional detector implementation or heatmap is created. Caches contain int32 native [x,y] points, dimensions, source identity/hash and frozen parameters. Identical reruns validate/reuse existing caches without calling Harris again.

Zero-detection images remain included. These manifests and native caches are ready for a future loader that transforms image and points together before drawing dynamic heatmaps; the existing online-detection dataset class is deliberately unchanged in this task.
'''
    if allow_right:notes+='\nUser-authorised exception: all 200 standalone local ROS2 samples are right-camera frames, confirmed by exact source-bag timestamp membership. They are not stereo duplicates paired with a selected left view. The original absolute no-right-frame assertion is replaced by zero KITTI/4Seasons right-camera frames plus exactly 200 explicitly documented ROS2 right-camera samples.\n'
    if replacement:notes+='\nUser-authorised replacement: local ROS2 is excluded because its images are right-camera frames; its 150 train/50 validation quota is moved to Mapillary. Overall totals remain 5000/1500; Mapillary becomes 2150/650.\n'
    body='\n\n'.join([first,second,third,fourth,notes,markdown(['Dataset','Unused buffer images','Train/val boundary gap (s)'],[[r['dataset'],r['unused_buffer_images'],f'{r["buffer_boundary_time_seconds"]:.3f}'] for r in buffers]),'Final assertions:\n```json\n'+json.dumps(validation,indent=2)+'\n```'])
    (REPORTS/'k_dataset_split_report.md').write_text('# K-v1 dataset preparation\n\n'+body+'\n')
    print('\n'+body,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--allow-standalone-ros2-right',action='store_true',help='Use only after explicit user approval of the standalone right-camera exception.')
    group.add_argument('--replace-ros2-with-mapillary',action='store_true',help='Use only after user authorises replacing ROS2 allocation.')
    parser.add_argument('--plan-only',action='store_true',help='Inspect proposed source allocation without writing manifests or labels.')
    args=parser.parse_args()
    sources,metadata=discover();exclusions,excluded_hashes=exclusion_set()
    local=next(r for (d,_),r in sources.items() if d=='Local ROS2')
    provenance=ros2_provenance(local['path'])
    selected,allocations,buffers,quotas=select(sources,exclusions,args.replace_ros2_with_mapillary)
    if args.plan_only:
        print(markdown(['Dataset','Split','Subset','Samples','Min frame gap'],[[r['dataset'],r['split'],r['subset'],r['count'],r['minimum_selected_index_gap']] for r in allocations]))
        print(json.dumps(dict(ROS2_provenance=provenance,temporal_buffers=buffers),indent=2));return
    require(args.allow_standalone_ros2_right or args.replace_ros2_with_mapillary,'Confirmed ROS2 right-camera source conflicts with original request. Resolve inclusion exception or source-quota replacement before generating manifests/labels.')
    cv2.setNumThreads(2)
    find_clean_pilot()  # Verify frozen-teacher calibration provenance without rerunning calibration.
    validate_selection(selected,exclusions,quotas,args.allow_standalone_ros2_right)
    source_stats=validate_images(selected,excluded_hashes)
    for split in selected:
        check_existing_manifest(SPLITS/f'k_{split}.csv',selected[split])
        expected={Path(r['k_target_path']).name for r in selected[split]}
        existing={p.name for p in (CACHE/split).glob('*.npz')}
        require(existing<=expected,f'Unexpected old labels in {CACHE/split}')
    for path in [SPLITS,REPORTS,CACHE/'train',CACHE/'val']:path.mkdir(parents=True,exist_ok=True)
    for split,rows in selected.items():write_csv(SPLITS/f'k_{split}.csv',rows,FIELDS)
    print('All source and sequence assertions passed; starting native frozen Harris caching.',flush=True)
    generated,reused=cache_labels(selected)
    for split,rows in selected.items():
        require(len(list((CACHE/split).glob('*.npz')))==len(rows),f'Wrong cache total: {split}')
        for r in rows:require(validate_cache(r['k_target_path'],r)==r['num_harris_keypoints'],'Cache count changed')
        write_csv(SPLITS/f'k_{split}.csv',rows,FIELDS)
    validate_selection(selected,exclusions,quotas,args.allow_standalone_ros2_right)
    for path,expected in source_stats.items():
        s=Path(path).stat();require((s.st_size,s.st_mtime_ns)==expected,f'Source metadata changed: {path}')
    for r in selected['train']+selected['val']:require(sha256(r['path'])==r['source_sha256'],f'Source bytes changed: {r["path"]}')
    for split in selected:require(len(read_csv(SPLITS/f'k_{split}.csv'))==len(selected[split]),'Manifest write count mismatch')
    make_reports(selected,allocations,buffers,metadata,provenance,args.allow_standalone_ros2_right,args.replace_ros2_with_mapillary,generated,reused)
    print('\nK training data preparation complete.',flush=True)

if __name__=='__main__':main()
