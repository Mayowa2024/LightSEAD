import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    def __init__(self, in_channels=64, hidden_channels=32):
        super().__init__()
        
        self.head=nn.Sequential(

            nn.Conv2d(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            padding=1,
            bias=False),

            nn.GroupNorm(
                num_groups=8,
                num_channels=hidden_channels
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=hidden_channels,
                out_channels=1,
                kernel_size=1
            )
        )

    def forward(self,x):
        return self.head(x)

class KHead(PredictionHead):
    pass

class VHead(PredictionHead):
    def forward(self,x,return_features=False):

        x=self.head[0](x)
        x=self.head[1](x)
        v_features=self.head[2](x)

        v_logits=self.head[3](v_features)

        if return_features:
            return v_logits, v_features

        return v_logits


class AHead(VHead):
    """Independent appearance branch; exposes 32-D features like V.

    Default scalar-output behavior and state-dict keys remain compatible.
    """
    pass

if __name__=="__main__":
    features = torch.randn(
        2,
        64,
        240,
        320
    )

    k_head = KHead()
    v_head = VHead()
    a_head = AHead()

    k = k_head(features)
    v = v_head(features)
    a = a_head(features)

    print("Feature shape:", features.shape)
    print("K shape:", k.shape)
    print("V shape:", v.shape)
    print("A shape:", a.shape)

    print(
        "K and V share weights:",
        k_head.head[0].weight.data_ptr()
        ==
        v_head.head[0].weight.data_ptr()
    )

