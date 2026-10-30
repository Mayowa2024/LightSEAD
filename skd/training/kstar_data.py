"""Read-only, sample-uniform Phase-2B access to the audited mixed corpus."""
from collections import OrderedDict, defaultdict
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from skd.data.se3_cache import hash_file, digest
from skd.data.v_training_dataset import load_network_image
from skd.kstar_corpus.inventory import guard_source
from skd.kstar_corpus.io import validate
from skd.kstar_corpus.targets import render_centres
from skd.kstar_corpus.transforms import apply_recipe, apply_appearance
from skd.supervision.ego_mask import hood_mask, resize_exclusion

CLASSES = ('K_REPEAT', 'KVA_RESCUE', 'KVA_GT_MISS')
COMPACT = ('sample_id', 'dataset', 'supervision_family', 'split', 'lineage_group',
           'target_network_size', 'geometry_difficulty', 'appearance_difficulty',
           'valid_correspondences', 'shard')


def correction_target(points, size, exclusion=None):
    """The exact corpus renderer defines both Gaussian/MAX values and support.

    Fractional centres use floor(x)-4 through ceil(x)+4 inclusive, as in the
    existing renderer. The correction mask includes its entire finite patch,
    including Gaussian tails below the historical 0.05 foreground threshold.
    """
    heatmap = render_centres(points, size, exclusion)
    mask = heatmap > 0
    return torch.from_numpy(heatmap), torch.from_numpy(mask)


def uniform_indices(length, start_step, end_step, batch_size, seed=42):
    """Permutations with no correspondence weighting and reproducible resume.

    Draw position follows successful update count, never DataLoader prefetch.
    No shape bucketing changes sample inclusion or sample probabilities.
    """
    epoch = None; order = None
    for step in range(start_step, end_step):
        batch = []
        for draw in range(step*batch_size, (step+1)*batch_size):
            e, offset = divmod(draw, length)
            if e != epoch:
                epoch = e
                order = np.random.default_rng(np.random.SeedSequence([seed,e])).permutation(length)
            batch.append(int(order[offset]))
        yield batch


def calibration_subset(rows, count=2048, seed=42):
    """Proportional domain/family strata, at least one from each nonempty cell."""
    cells=defaultdict(list)
    for i,r in enumerate(rows):cells[r['dataset'],r['supervision_family']].append(i)
    count=min(count,len(rows)); allocations={k:1 for k in cells}
    if count < len(cells):raise ValueError('Subset too small for populated strata')
    while sum(allocations.values()) < count:
        available=[k for k,ids in cells.items() if allocations[k]<len(ids)]
        k=max(available,key=lambda k:(count*len(cells[k])/len(rows)-allocations[k],k))
        allocations[k]+=1
    chosen=[]
    for k,ids in sorted(cells.items()):
        ranked=sorted(ids,key=lambda i:digest([seed,'frequent_calibration',rows[i]['sample_id']]))
        chosen.extend(ranked[:allocations[k]])
    return sorted(chosen,key=lambda i:rows[i]['sample_id'])


class CorpusDataset(Dataset):
    """No new images, dense labels, encoder features or descriptors on disk."""
    def __init__(self, root, split, strict_counts=True):
        self.root=Path(root).resolve()
        if split not in ('train','calibration'):raise ValueError('Internal split required')
        self.split=split
        self.manifest=self.root/'manifests'/(split+'_samples.csv.gz')
        self.manifest_hash=hash_file(self.manifest)
        forbidden=json.loads((self.root/'source_map/forbidden.json').read_text())
        self.forbidden=set(forbidden['paths']);self.forbidden_hashes=set(forbidden['hashes'])
        self.sources={}
        with gzip.open(self.root/'source_map/sources.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line);self.sources[r['path']]=r
        self.rows=[]
        with gzip.open(self.manifest,'rt') as f:
            for row in csv.DictReader(f):
                if row['split']!=split:raise ValueError('Split leakage')
                for field in ('harris_positives','teacher_prediction_labels','wrong_association_negatives'):
                    if int(row[field])!=0:raise ValueError('Forbidden supervision')
                for side in ('source','target'):
                    src=self.sources[row[side+'_image']]
                    guard_source(src,self.forbidden)
                    if src['split']!=split or src['lineage_group']!=row['lineage_group']:
                        raise ValueError('Acquisition ancestry leakage')
                    if row[side+'_sha256'] in self.forbidden_hashes:raise ValueError('Protected content')
                self.rows.append({k:row[k] for k in COMPACT})
        if len({r['sample_id'] for r in self.rows})!=len(self.rows):raise ValueError('Duplicate samples')
        if strict_counts and len(self.rows)!=dict(train=112647,calibration=17797)[split]:
            raise ValueError('Unexpected corpus manifest count')
        self.archives=OrderedDict();self.images=OrderedDict();self.verified_images=set()
        self.owner_pid=os.getpid()

    def __len__(self):return len(self.rows)

    def __getstate__(self):
        # Reuse the existing V loader's spawn policy. Open TAR streams and image
        # tensors are process-local and must never enter a worker pickle.
        state=self.__dict__.copy()
        state.update(archives=OrderedDict(),images=OrderedDict(),verified_images=set())
        return state

    def entry(self,index):
        # Forked DataLoader workers must reopen TAR descriptors: inherited seek
        # offsets belong to one shared kernel file description across processes.
        if self.owner_pid!=os.getpid():
            for archive,_ in self.archives.values():archive.close()
            self.archives=OrderedDict();self.images=OrderedDict();self.verified_images=set()
            self.owner_pid=os.getpid()
        row=self.rows[index];path=Path(row['shard']).resolve()
        if path.parent!=self.root/'shards':raise ValueError('Shard outside approved corpus')
        key=str(path)
        if key not in self.archives:
            archive=tarfile.open(path,'r')
            manifest=json.load(archive.extractfile('manifest.json'))
            self.archives[key]=(archive,{r['sample_id']:r for r in manifest})
            while len(self.archives)>8:
                _,(old,_) = self.archives.popitem(last=False);old.close()
        self.archives.move_to_end(key)
        archive,manifest=self.archives[key];entry=manifest[row['sample_id']]
        data=archive.extractfile(row['sample_id']+'.npz').read()
        if hashlib.sha256(data).hexdigest()!=entry['data_sha256']:raise ValueError('Corpus NPZ hash mismatch')
        with np.load(io.BytesIO(data),allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        meta=entry['metadata']
        if meta['sample_id']!=row['sample_id'] or meta['split']!=self.split:raise ValueError('Shard/manifest mismatch')
        validate(meta,arrays)
        return meta,arrays

    def __getitem__(self,index):
        meta,arrays=self.entry(index)
        path=meta['target_image'];src=self.sources[path]
        guard_source(src,self.forbidden)
        if src['split']!=self.split:raise ValueError('Protected split loaded')
        if path not in self.verified_images:
            sha=hash_file(path)
            if sha!=meta['target_sha256'] or sha in self.forbidden_hashes:raise ValueError('Changed/protected image')
            self.verified_images.add(path)
        if path not in self.images:
            self.images[path]=load_network_image(path)
            while len(self.images)>4:self.images.popitem(last=False)
        image,native,scale=self.images[path];self.images.move_to_end(path)
        if tuple(native)!=tuple(meta['target_native_size']):raise ValueError('Native shape mismatch')
        np.testing.assert_array_equal(scale,meta['target_scale_xy'])
        recipe=meta['target_recipe']
        image=apply_recipe(image,recipe)
        if list(image.shape[-2:])!=meta['target_network_size']:raise ValueError('Regenerated size mismatch')
        centres=arrays['target_true_xy_network'].copy()
        np.testing.assert_allclose(centres,arrays['target_true_xy_native']*scale,rtol=0,atol=1e-10)
        exclusion=None
        if meta['mask_policy']!='none':
            exclusion=resize_exclusion(hood_mask(meta['pair_metadata']['sequence'],native),image.shape[-2:])
        target,mask=correction_target(centres,tuple(image.shape[-2:]),exclusion)
        return dict(image=image, target=target, mask=mask, centres=centres,
            centres_native=arrays['target_true_xy_native'].copy(),classes=arrays['primary_class'].copy(),
            scale=np.asarray(scale),meta=meta,row=self.rows[index],index=index,
            teacher_k_hit_5=arrays['k_hit_5'].copy(),teacher_kva_hit_5=arrays['kva_spatial_hit_5'].copy())


def collate(samples):return samples


def worker_init(worker):
    import cv2
    torch.set_num_threads(1);cv2.setNumThreads(1)


def loader(dataset,indices=None,batch_size=1,workers=2,batches=None):
    kwargs=dict(dataset=dataset,num_workers=workers,collate_fn=collate,worker_init_fn=worker_init,
                generator=torch.Generator().manual_seed(42))
    if workers:kwargs.update(prefetch_factor=2,multiprocessing_context='spawn',timeout=120)
    if batches is not None:kwargs['batch_sampler']=batches
    else:kwargs.update(batch_size=batch_size,sampler=indices if indices is not None else range(len(dataset)))
    return DataLoader(**kwargs)
