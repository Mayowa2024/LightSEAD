"""Clean V initialization and the existing pair loss; no training loop or optimizer."""
from pathlib import Path
import torch
import torch.nn.functional as F
from skd.models.heads import VHead
from skd.losses.skd_loss import VEquivarianceLoss
from skd.tools.test_v_real_image import load_frozen_k
from skd.tools.overfit_v_20_images import configure_v
from skd.data.v_training_dataset import sample_v_features


def build_v_components(checkpoint='outputs/k_training/best_k.pt',seed=42,device='cpu'):
    torch.manual_seed(seed)
    k,_=load_frozen_k(Path(checkpoint),torch.device(device))
    v=VHead().to(device);configure_v(v)
    return k,v,VEquivarianceLoss(temperature=.1).to(device)


def v_pair_loss(pair,k,v,criterion):
    device=next(v.parameters()).device
    with torch.no_grad():
        source=k.encoder(pair.source_image.unsqueeze(0).to(device))
        target=k.encoder(pair.target_image.unsqueeze(0).to(device))
    _,sf=v(source,return_features=True);_,tf=v(target,return_features=True)
    a=sample_v_features(sf,pair.source_xy.to(device),pair.source_image.shape[-2:])
    b=sample_v_features(tf,pair.target_xy.to(device),pair.target_image.shape[-2:])
    result=criterion(a,b)
    with torch.no_grad():
        sim=F.normalize(a,dim=1)@F.normalize(b,dim=1).T
        negatives=sim.masked_fill(torch.eye(len(a),device=device,dtype=torch.bool),-torch.inf)
        margin=sim.diagonal()-negatives.max(dim=1).values
        result.update(mean_margin=margin.mean(),median_margin=margin.median(),margin_positive_fraction=(margin>0).float().mean())
    return result


def v_batch_loss(pairs,k,v,criterion):
    """Pair-level batches support variable spatial sizes; equal per-pair loss."""
    return torch.stack([v_pair_loss(p,k,v,criterion)['loss'] for p in pairs]).mean()
