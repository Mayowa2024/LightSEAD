import torch
import torch.nn.functional as F

@torch.no_grad()
def extract_keypoints(
    logits,
    threshold=0.65,
    nms_radius=1,
    max_keypoints=None,
):
    """
    converts logits into discrete keypoints
    """

    probs=torch.sigmoid(logits)

    kernel_size=2*nms_radius +1

    local_max=F.max_pool2d(
        probs,
        kernel_size=kernel_size,
        stride=1,
        padding=nms_radius
    )

    peak_mask=(probs==local_max) & (probs >= threshold)

    results=[]

    for b in range(probs.shape[0]):
        ys,xs=torch.where(peak_mask[b,0])
        scores=probs[b,0,ys,xs]


        if scores.numel() == 0:
            results.append(
                torch.empty(
                    (0,3),
                    device=logits.device,
                    dtype=logits.dtype
                )
            )

            continue

        order = torch.argsort(scores, descending=True)

        if max_keypoints is not None:
            order=order[:max_keypoints]

        xs=xs[order].float()
        ys=ys[order].float()
        scores=scores[order]

        keypoints=torch.stack(
            [xs,ys,scores],
            dim=1)

        results.append(keypoints)


    return results