from turtle import forward

import torch
import torch.nn as nn

class SKDFusion(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, k_logits, v_logits, a_logits):

        k=torch.sigmoid(k_logits)
        v=torch.sigmoid(v_logits)
        a=torch.sigmoid(a_logits)


        skd_score= k*v*a

        return {
            "k":k,
            "v":v,
            "a":a,
            "skd_score":skd_score
        }

if __name__=="__main__":
    k_logits = torch.randn(2, 1, 240, 320)
    v_logits = torch.randn(2, 1, 240, 320)
    a_logits = torch.randn(2, 1, 240, 320)

    fusion = SKDFusion()

    outputs = fusion(
        k_logits,
        v_logits,
        a_logits
    )

    print("K:", outputs["k"].shape)
    print("V:", outputs["v"].shape)
    print("A:", outputs["a"].shape)
    print("SKD:", outputs["skd_score"].shape)

    print("SKD min:", outputs["skd_score"].min().item())
    print("SKD max:", outputs["skd_score"].max().item())


