"""Inventory local datasets without changing or decoding entire datasets."""
import csv
import hashlib
import os
import re
import statistics
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

DOC=Path('/home/teleopbike/Documents')
BASE=DOC/'slam_experiments/datasets'
DOWNLOADS=Path('/home/teleopbike/Downloads')
CARLA=Path("/media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry")
OUTPUT=Path(__file__).resolve().parents[2]/'SKD_RESULTS/data_inventory'
EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}


def inspect(path):
    try:
        with Image.open(path) as im:
            return path,im.size,''
    except Exception as e:
        return path,None,f'{type(e).__name__}: {e}'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rows])


def save(name,rows):
    if not rows:
        return
    with (OUTPUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def compare(files,reference):
    ref={p.name:p for p in reference}
    names={p.name for p in files}==set(ref)
    sizes=names and all(p.stat().st_size==ref[p.name].stat().st_size for p in files)
    samples=[files[i] for i in sorted({round(j*(len(files)-1)/4) for j in range(5)})]
    hashes=names and all(hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(ref[p.name].read_bytes()).digest() for p in samples)
    return sizes and hashes,f'All filename sets match={names}; all sizes match={sizes}; {len(samples)} sampled SHA256 matches={hashes}; not exhaustive content deduplication.'


def pose_inventory():
    """Compare recorded vehicle poses at matching indices, without image analysis."""
    result=[];reference={}
    for directory in sorted(CARLA.glob('pair*')):
        with (directory/'pose_gt.csv').open() as stream:
            rows={int(r['image_index']):r for r in csv.DictReader(stream)}
        if not reference:reference=rows
        distances=[];angles=[]
        for index in sorted(rows.keys() & reference.keys()):
            a,b=rows[index],reference[index]
            distances.append(math.sqrt(sum((float(a[k])-float(b[k]))**2 for k in ['x','y','z'])))
            angles.append(abs((float(a['yaw'])-float(b['yaw'])+180)%360-180))
        result.append(dict(subset=directory.name,reference='pair_01_extreme_rain_fog',shared_indices=len(distances),median_position_difference_m=statistics.median(distances),max_position_difference_m=max(distances),max_yaw_difference_deg=max(angles),notes='Vehicle poses at equal image indices; identical configured camera geometry.'))
    return result


def main():
    groups=[];excluded=[];scope=[];evidence=[]
    roots=[BASE,DOC/'mapillary vistas dataset',DOWNLOADS,DOC/'extracted_images_ros2',DOC/'ZED',DOC/'rosbags',CARLA]
    for root in roots:
        scope.append(f'{root}: exists={root.exists()}')
        for d,children,files in os.walk(root):
            children.sort();p=Path(d);rel=p.relative_to(root)
            images=sorted(p/f for f in files if Path(f).suffix.lower() in EXT)
            if not images:continue
            dataset='Other local vision';subset=str(rel);camera='unknown';condition='unknown';relationship='independent';notes=''
            if root==BASE:
                dataset=rel.parts[0];subset=p.parent.name
                if dataset.startswith('KITTI'):
                    camera={'image_0':'left','image_1':'right'}.get(p.name,'unknown')
                    condition='original' if dataset=='KITTI' else subset
                    relationship='derived' if dataset=='KITTI_modified' else 'variant' if dataset=='KITTI_variants' else 'independent'
                    notes='Monochrome stereo.'
                elif dataset=='4seasons':
                    subset=next(s for s in rel.parts if s.startswith('recording_'))
                    camera={'cam0':'left','cam1':'right'}.get(p.name,'unknown');condition=rel.parts[1]
            elif root==DOC/'mapillary vistas dataset':
                dataset='Mapillary';subset=rel.parts[0];camera='single';condition='mixed street scenes'
                if p.name!='images':
                    excluded.append(dict(path=str(p),count=len(images),type='segmentation/instance/panoptic annotations'));continue
            elif root==CARLA:
                dataset='CARLA';subset=rel.parts[0];camera={'image_0':'left','image_1':'right'}.get(p.name,'unknown')
                with (CARLA/subset/'pose_gt.csv').open() as f:poses={int(r['image_index']):r for r in csv.DictReader(f)}
                conditions=defaultdict(list)
                for image in images:
                    r=poses.get(int(image.stem),{});conditions[(r.get('weather','unknown'),r.get('lap_id','unknown'))].append(image)
                for (weather,lap),ims in sorted(conditions.items()):
                    groups.append(dict(dataset=dataset,subset=subset,path=str(p),camera=camera,condition=f'{weather}; lap={lap}',relationship=relationship,notes='Same planned Town10HD route; approximate pose correspondence requires pose matching. Camera metadata: 10 Hz.',images=ims))
                continue
            elif 'undistorted_images' in rel.parts:
                dataset='4seasons';subset=next(s for s in rel.parts if s.startswith('recording_') and '_stereo_images' not in s)
                camera={'cam0':'left','cam1':'right'}.get(p.name,'unknown')
                condition='business fall' if '2020-10-08' in subset else 'business winter' if '2021-01-07' in subset else 'garage December' if '2020-12-22' in subset else 'garage February' if '2021-02-25' in subset else 'May evening'
            elif 'radar-oxford' in str(p):
                dataset='OxfordRobotCar';subset='2019-01-10 partial centre RGB';camera='centre'
            elif root.name=='extracted_images_ros2':dataset='Local extracted ROS2';subset=root.name
            groups.append(dict(dataset=dataset,subset=subset,path=str(p),camera=camera,condition=condition,relationship=relationship,notes=notes,images=images))
    for g in groups:
        reference=None
        if g['dataset']=='KITTI_modified':
            source=BASE/'KITTI'/Path(g['path']).relative_to(BASE/'KITTI_modified')
            if source.exists():reference=sorted(p for p in source.iterdir() if p.suffix.lower() in EXT)
        elif g['dataset']=='CARLA' and g['condition']=='ClearNoon; lap=0' and not g['subset'].startswith('pair_01'):
            reference=next(x['images'] for x in groups if x['dataset']=='CARLA' and x['subset'].startswith('pair_01') and x['camera']==g['camera'] and x['condition']==g['condition'])
        if reference:
            match,note=compare(g['images'],reference)
            if match:g['relationship']='duplicate'
            g['notes']+=' '+note;evidence.append(g['path']+': '+note)
    inventory=[];resolutions=[];corrupt=[];density=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,g in enumerate(groups,1):
            print(f'[{i}/{len(groups)}] {g["dataset"]} {g["subset"]} {g["camera"]} {g["condition"]}',flush=True)
            files=g.pop('images');counts=Counter();bad={}
            for p,size,error in pool.map(inspect,files):
                if error:bad[p]=error
                else:counts[size]+=1
            decoded=0
            for index in sorted({0,len(files)//2,len(files)-1}):
                p=files[index]
                if p in bad:continue
                try:
                    with Image.open(p) as im:im.load()
                    decoded+=1
                except Exception as e:
                    _,size,_=inspect(p)
                    if size:counts[size]-=1
                    bad[p]=f'Decode sample: {type(e).__name__}: {e}'
            counts=+counts
            for p,error in bad.items():corrupt.append(dict(dataset=g['dataset'],subset=g['subset'],path=str(p),error=error))
            common=counts.most_common(1)[0][0] if counts else ('','')
            row=dict(g,num_images=len(files),readable_images=sum(counts.values()),corrupt_images=len(bad),image_format=','.join(sorted({p.suffix.lower() for p in files})),most_common_width=common[0],most_common_height=common[1],min_width=min((s[0] for s in counts),default=''),max_width=max((s[0] for s in counts),default=''),min_height=min((s[1] for s in counts),default=''),max_height=max((s[1] for s in counts),default=''),unique_resolution_count=len(counts),full_decode_samples=decoded)
            if len(counts)==1:row['notes']+=' All readable images share one resolution.'
            inventory.append(row)
            for (w,h),n in sorted(counts.items()):resolutions.append(dict(dataset=g['dataset'],subset=g['subset'],camera=g['camera'],condition=g['condition'],width=w,height=h,count=n))
            frame=dict(dataset=g['dataset'],subset=g['subset'],camera=g['camera'],condition=g['condition'],num_frames=len(files),first_frame_index='',last_frame_index='',missing_frame_rate='',estimated_fps='',notes='Non-sequential identifiers; density unknown.')
            matches=[re.search(r'(\d+)(?:RGB)?$',p.stem) for p in files]
            if all(matches) and g['dataset']!='Mapillary':
                nums=sorted(int(m.group(1)) for m in matches);frame.update(first_frame_index=nums[0],last_frame_index=nums[-1])
                if nums[-1]<10**10:
                    frame['missing_frame_rate']=1-len(set(nums))/(nums[-1]-nums[0]+1);frame['notes']='Integer frame indices; missing rate within observed endpoints; time density not inferred from numbering alone.'
                    if g['dataset']=='CARLA':frame['estimated_fps']=10
                elif len(nums)>1:
                    unit=1e9 if nums[0]>=10**17 else 1e6
                    gap=statistics.median(b-a for a,b in zip(nums,nums[1:]));frame['estimated_fps']=unit/gap if gap else '';frame['notes']='Timestamp filename; missing rate unknown without schedule.'
            density.append(frame)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    save('carla_pose_correspondence.csv',pose_inventory());save('dataset_inventory.csv',inventory);save('resolution_inventory.csv',resolutions);save('frame_density_inventory.csv',density);save('excluded_annotation_inventory.csv',excluded)
    if corrupt:save('corrupt_images.csv',corrupt)
    summary=[];sizes=[]
    for dataset in sorted({r['dataset'] for r in inventory}):
        rows=[r for r in inventory if r['dataset']==dataset];rc=Counter();cameras=Counter()
        for r in resolutions:
            if r['dataset']==dataset:rc[r['width'],r['height']]+=r['count']
        for r in rows:cameras[r['camera']]+=r['readable_images']
        common=rc.most_common(1)[0][0];ordered=sorted(rc,key=lambda s:(s[0]*s[1],s))
        summary.append([dataset,len({r['subset'] for r in rows}),f'{sum(r["readable_images"] for r in rows):,}',f'{common[0]}×{common[1]}','; '.join(f'{c}: {n:,}' for c,n in cameras.items())+'; '+','.join(sorted({r['relationship'] for r in rows}))])
        sizes.append([dataset,f'{ordered[0][0]}×{ordered[0][1]}',f'{ordered[-1][0]}×{ordered[-1][1]}',len(rc)])
    total=sum(r['readable_images'] for r in inventory if r['relationship']=='independent')
    left=sum(r['readable_images'] for r in inventory if r['relationship']=='independent' and r['camera'] in {'left','single','centre','unknown'})
    notes='''- KITTI, 4Seasons and CARLA contain dense sequential frames. Frame indices and timestamp-derived rates are saved separately; adjacent frames should not be treated as independent scenes.
- Mapillary provides broad street-image diversity and variable resolutions. 4Seasons adds seasonal/traversal variation. CARLA provides controlled appearance changes on a repeated route.
- CARLA pose logs confirm a shared route: matching indices differ by at most 0.511 m and 4.068 degrees yaw across recordings; pair_04 matches pair_01 exactly. These are approximate paired views for future A supervision, not independent geometry.
- Complete KITTI sequences and 4Seasons recordings are potential validation units; Mapillary already has named subsets. Hold out geography/route, not just weather, to avoid CARLA geometry overlap.
- Keep KITTI_modified and KITTI_variants grouped with their original sequences and exclude them from independent totals. CARLA repeated clear laps are checked against pair_01: only filename/size/sample-hash matches are excluded; other clear laps remain correlated route repetitions.
- More than enough images are available for a 3k–5k K-training set, including left-camera-only choices. No sampling quantities or splits were created.
- Independent totals count files after identified copy/variant exclusions, not statistically independent scenes or a global content-deduplicated total. Stereo views and route repetitions remain correlated.
- Every image was opened for header readability and resolution; three evenly distributed images per group were fully decoded. Unsampled pixel corruption can remain undetected.
- Videos, archives and ROS bags were not extracted. OxfordRobotCar's 2014 folder has no supported extracted images; its partial 2019 RGB download is counted.
'''
    first=table(['Dataset','Subset/Sequences','Usable Images','Main Resolution','Notes'],summary)
    second=table(['Dataset','Smallest Resolution','Largest Resolution','Unique Resolutions'],sizes)
    text=first+f'\n\nTOTAL unique/independent usable images: {total:,}\n\nLeft/single/centre/unknown independent pool: {left:,}\n\n'+second+f'\n\nReadable images: {sum(r["readable_images"] for r in inventory):,}; unreadable/problematic: {len(corrupt)}. Resolution extremes ordered by pixel area.\n\n'+notes
    detail=table(['Dataset','Subset','Camera','Condition','Relationship','Readable','Main resolution'],[[r['dataset'],r['subset'],r['camera'],r['condition'],r['relationship'],r['readable_images'],f'{r["most_common_width"]}×{r["most_common_height"]}'] for r in inventory])
    (OUTPUT/'dataset_inventory.md').write_text('# Local vision dataset inventory\n\n'+text+'\n## Sequence/camera/condition detail\n\n'+detail+'\n\n## CARLA pose correspondence\n\n'+table(['Recording','Shared indices','Median distance (m)','Max distance (m)','Max yaw (degrees)'],[[r['subset'],r['shared_indices'],r['median_position_difference_m'],r['max_position_difference_m'],r['max_yaw_difference_deg']] for r in pose_inventory()])+'\n\n## Search scope\n\n'+'\n'.join('- '+x for x in scope)+'\n\n## Duplicate evidence\n\n'+'\n'.join('- '+x for x in evidence)+'\n')
    print('\n'+text,flush=True)

if __name__=='__main__':main()
