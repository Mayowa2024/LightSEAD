import torch 
import torch.nn as nn
import torch.nn.functional as F


class KLoss(nn.Module):
    """
    Balanced dense loss for Khead: This was adopted to prevent the background
    loss dominating the keypoint loss hence creating an illusion of low total loss function.
    """

    def __init__(self, positive_threshold=0.05, positive_weight=0.5, negative_weight=0.5):
        super().__init__()
        self.positive_threshold=positive_threshold
        self.positive_weight=positive_weight
        self.negative_weight=negative_weight

    def forward(self, logits, target, valid_mask=None):
        if logits.shape != target.shape:
            raise ValueError(
            "K logits and target must have identical shapes. "
            f"Got logits={logits.shape}, "
            f"target={target.shape}"
            )

        if target.min() < 0 or target.max() > 1:
            raise ValueError(
            "K target must lie in [0, 1]."
        )


        pixel_loss=F.binary_cross_entropy_with_logits(logits,target, reduction="none")

        positive_mask=(
            target >= self.positive_threshold
        )

        negative_mask= ~positive_mask

        if valid_mask is not None:
            if valid_mask.shape != target.shape:
                    raise ValueError(
                "valid_mask must have the same shape "
                "as target."
            )

            valid_mask = valid_mask.bool()

            positive_mask = (
                positive_mask
            & valid_mask
            )

            negative_mask = (
                negative_mask
            & valid_mask
            )

        #Loss for the keypoint pixels detected

        has_positive=positive_mask.any()
        if has_positive:
            positive_loss=pixel_loss[
                positive_mask
            ].mean()

        else:
            positive_loss=logits.new_tensor(0.0)

        #Loss for the background pixels detected

        has_negative=negative_mask.any()
        if has_negative:
            negative_loss=pixel_loss[negative_mask].mean()

        else:
            negative_loss=logits.new_tensor(0.0)

        #Balanced KLoss

        if has_positive and has_negative:
            loss=(
                self.positive_weight*positive_loss
                +
                self.negative_weight*negative_loss
            )

        elif has_positive:

        # Rare case:
        # image contains no usable background.
            loss = positive_loss

        elif has_negative:

        # Possible case:
        # Harris finds zero K points in an image.
            loss = negative_loss

        else:

            raise RuntimeError(
            "No valid pixels available for K loss."
        )


        if valid_mask is None:
            num_valid = target.numel()
        else:
            num_valid = valid_mask.sum().item()

        positive_fraction = (
            positive_mask.sum().float()
            / max(num_valid, 1)
        )

        return {
            "loss": loss,
            "positive_loss": positive_loss.detach(),
            "negative_loss": negative_loss.detach(),
            "positive_fraction":
                positive_fraction.detach()
        }


def main():

    # --------------------------------------------------
    # Simulate one of our variable-resolution images.
    # --------------------------------------------------

        height = 291
        width = 960

        # Raw neural-network outputs.
        logits = torch.randn(
            1,
            1,
            height,
            width,
            requires_grad=True
        )

        # Empty K target.
        target = torch.zeros(
            1,
            1,
            height,
            width
        )

        # --------------------------------------------------
        # Create a small Gaussian target manually
        # just to test the loss.
        # --------------------------------------------------

        centre_x = 400
        centre_y = 150

        radius = 4
        sigma = 1.5

        for y in range(
            centre_y - radius,
            centre_y + radius + 1
        ):
            for x in range(
                centre_x - radius,
                centre_x + radius + 1
            ):

                distance_squared = (
                    (x - centre_x) ** 2
                    +
                    (y - centre_y) ** 2
                )

                value = torch.exp(
                    torch.tensor(
                        -distance_squared
                        /
                        (2 * sigma ** 2),
                        dtype=torch.float32
                    )
                )

                target[
                    0,
                    0,
                    y,
                    x
                ] = value

        # --------------------------------------------------
        # Loss
        # --------------------------------------------------

        criterion = KLoss(
            positive_threshold=0.05
        )

        result = criterion(
            logits,
            target
        )

        print(
            "Logits shape:",
            logits.shape
        )

        print(
            "Target shape:",
            target.shape
        )

        print(
            "Total K loss:",
            result["loss"].item()
        )

        print(
            "Positive-region loss:",
            result["positive_loss"].item()
        )

        print(
            "Background loss:",
            result["negative_loss"].item()
        )

        print(
            "Positive pixel fraction:",
            result["positive_fraction"].item()
        )

        # --------------------------------------------------
        # Backpropagation sanity check
        # --------------------------------------------------

        result["loss"].backward()

        print(
            "Gradient exists:",
            logits.grad is not None
        )

        print(
            "Mean |gradient|:",
            logits.grad.abs().mean().item()
        )


if __name__ == "__main__":
    main()




