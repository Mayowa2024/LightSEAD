import torch
import torch.nn as nn

from skd.models.encoder import SKDEncoder
from skd.models.heads import KHead,VHead,AHead
from skd.models.fusion import SKDFusion
class SKD(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder=SKDEncoder()
        self.fusion=SKDFusion()

        self.k_head=KHead()
        self.v_head=VHead()
        self.a_head=AHead()

    def forward(self,x):

        #shared representations from encoder
        features =self.encoder(x)

        #Task specific predictions

        k_logits=self.k_head(features)
        v_logits=self.v_head(features)
        a_logits=self.a_head(features)

        #Fuse logits and transform to probability
        fused=self.fusion(
            k_logits,
            v_logits,
            a_logits
        )

        return {
        "k_logits": k_logits,
        "v_logits": v_logits,
        "a_logits": a_logits,

        "k": fused["k"],
        "v": fused["v"],
        "a": fused["a"],

        "skd_score": fused["skd_score"]
        }

if __name__ == "__main__":

    model = SKD()

    image = torch.randn(
        2,      # batch
        3,      # RGB
        240,    # height
        320     # width
    )

    outputs = model(image)

    print("Input:", image.shape)

    print("K:", outputs["k_logits"].shape)
    print("V:", outputs["v_logits"].shape)
    print("A:", outputs["a_logits"].shape)