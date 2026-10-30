"""Corrective local GT overrides dense frozen-K soft preservation."""
import torch
import torch.nn.functional as F
from skd.losses.skd_loss import KLoss


class CorrectiveKLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bce=KLoss(positive_threshold=.05,positive_weight=.5,negative_weight=.5)

    def masked(self,logits,target,mask):
        if not mask.any():return logits.sum()*0
        return self.bce(logits,target,valid_mask=mask)['loss']

    def forward(self,logits,teacher_probability,target,mask):
        logits=logits.float();teacher_probability=teacher_probability.detach().float()
        target=target.float();mask=mask.bool()
        if logits.shape!=target.shape or mask.shape!=target.shape or teacher_probability.shape!=target.shape:raise ValueError('Loss shape mismatch')
        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite student logits')
        if not torch.isfinite(teacher_probability).all():raise FloatingPointError('Nonfinite teacher')
        # Average per sample, so resolution/pixel count cannot change SGD units.
        preserve=[];corrective=[]
        for z,t,g,m in zip(logits,teacher_probability,target,mask):
            preserve.append(self.masked(z,t,~m))
            corrective.append(self.masked(z,g,m))
        lp=torch.stack(preserve).mean();lc=torch.stack(corrective).mean()
        total=lp+lc
        if not torch.isfinite(total):raise FloatingPointError('Nonfinite K* objective')
        return dict(loss=total,preserve_loss=lp,corrective_loss=lc)


def centre_losses(logits,samples):
    """Positive-centre BCE diagnostics only; these do not weight the objective."""
    result={k:[] for k in ('K_REPEAT','KVA_RESCUE','KVA_GT_MISS')}
    for z,s in zip(logits.detach().float(),samples):
        h,w=z.shape[-2:]
        xy=torch.as_tensor(s['centres'],device=z.device,dtype=torch.float32)
        if not len(xy):continue
        grid=xy.clone();grid[:,0]=2*grid[:,0]/max(w-1,1)-1;grid[:,1]=2*grid[:,1]/max(h-1,1)-1
        sampled=F.grid_sample(z[None],grid[None,None],align_corners=True).reshape(-1)
        target=s['target'].to(z.device)
        truth=F.grid_sample(target[None],grid[None,None],align_corners=True).reshape(-1)
        losses=F.binary_cross_entropy_with_logits(sampled,truth,reduction='none').cpu().numpy()
        for k in result:result[k].extend(losses[s['classes']==k].tolist())
    return {k:(sum(v)/len(v) if v else None) for k,v in result.items()}
