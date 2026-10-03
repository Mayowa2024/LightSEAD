from networkx import incidence_matrix
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self,in_channels,out_channels,dilation=1):
        super().__init__()

        self.block=nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False
            ),
            nn.GroupNorm(
                    num_groups=8,
                    num_channels=out_channels),

            nn.ReLU(inplace=True))


    def forward(self,x):
        return self.block(x)

class SDKEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1=ConvBlock(
            in_channels=3,
            out_channels=32,
            dilation=1
        )

        self.layer2=ConvBlock(
            in_channels=32,
            out_channels=32,
            dilation=1
        )

        self.layer3=ConvBlock(
            in_channels=32,
            out_channels=64,
            dilation=2
        )

        self.layer4=ConvBlock(
            in_channels=64,
            out_channels=64,
            dilation=4
        )

    def forward(self,x):
        x=self.layer1(x)
        x=self.layer2(x)
        x=self.layer3(x)
        x=self.layer4(x)

        return x


if __name__=="__main__":
    model=SDKEncoder()
    image = torch.randn(
        2,      # batch
        3,      # RGB
        240,    # height
        320     # width
    )

    features = model(image)

    print("Input shape: ", image.shape)
    print("Feature shape:", features.shape)


       
       



