from turtle import forward

from huggingface_hub import Padding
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
    pass

class AHead(PredictionHead):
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

