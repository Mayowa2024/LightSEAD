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


class VEquivarianceLoss(nn.Module):
    """
    Contrastive equivariance loss for the V head.

    The V head learns that a feature observed at point p
    in the source image should correspond to the feature
    observed at H(p) in the transformed image.

    Correct pairs lie on the diagonal of the similarity matrix.
    All other pairs act as negatives.
    """

    def __init__(self, temperature=0.1):
        super().__init__()

        if temperature <= 0:
            raise ValueError(
                "temperature must be greater than zero."
            )

        self.temperature = temperature


    def forward(
        self,
        source_features,
        transformed_features
    ):

        # --------------------------------------------------
        # Shape checks
        # --------------------------------------------------

        if source_features.ndim != 2:
            raise ValueError(
                "source_features must have shape [N, C]. "
                f"Got {source_features.shape}"
            )

        if transformed_features.ndim != 2:
            raise ValueError(
                "transformed_features must have shape [N, C]. "
                f"Got {transformed_features.shape}"
            )

        if source_features.shape != transformed_features.shape:
            raise ValueError(
                "source_features and transformed_features "
                "must have identical shapes. "
                f"Got source={source_features.shape}, "
                f"transformed={transformed_features.shape}"
            )

        num_points = source_features.shape[0]

        if num_points < 2:
            raise ValueError(
                "VEquivarianceLoss requires at least "
                "two valid corresponding keypoints."
            )


        # --------------------------------------------------
        # Normalize feature vectors
        #
        # After normalization, dot product becomes
        # cosine similarity.
        # --------------------------------------------------

        source_features = F.normalize(
            source_features,
            p=2,
            dim=1
        )

        transformed_features = F.normalize(
            transformed_features,
            p=2,
            dim=1
        )


        # --------------------------------------------------
        # Similarity matrix
        #
        # Shape:
        # [N, C] @ [C, N] -> [N, N]
        #
        # similarity[i, j] measures how similar
        # source point i is to transformed point j.
        # --------------------------------------------------

        similarity = (
            source_features
            @
            transformed_features.T
        )

        similarity = (
            similarity
            /
            self.temperature
        )


        # --------------------------------------------------
        # Correct correspondences are on the diagonal:
        #
        # source p0 -> transformed H(p0)
        # source p1 -> transformed H(p1)
        # source p2 -> transformed H(p2)
        # ...
        # --------------------------------------------------

        labels = torch.arange(
            num_points,
            device=similarity.device
        )


        # --------------------------------------------------
        # Forward correspondence:
        #
        # source -> transformed
        # --------------------------------------------------

        forward_loss = F.cross_entropy(
            similarity,
            labels
        )


        # --------------------------------------------------
        # Backward correspondence:
        #
        # transformed -> source
        #
        # Makes the objective symmetric.
        # --------------------------------------------------

        backward_loss = F.cross_entropy(
            similarity.T,
            labels
        )


        # --------------------------------------------------
        # Final V loss
        # --------------------------------------------------

        loss = 0.5 * (
            forward_loss
            +
            backward_loss
        )


        # --------------------------------------------------
        # Diagnostic metrics
        # --------------------------------------------------

        with torch.no_grad():

            forward_predictions = (
                similarity.argmax(dim=1)
            )

            backward_predictions = (
                similarity.argmax(dim=0)
            )

            forward_accuracy = (
                forward_predictions == labels
            ).float().mean()

            backward_accuracy = (
                backward_predictions == labels
            ).float().mean()

            correspondence_accuracy = (
                0.5
                *
                (
                    forward_accuracy
                    +
                    backward_accuracy
                )
            )

            positive_similarity = (
                source_features
                *
                transformed_features
            ).sum(dim=1).mean()


        return {
            "loss": loss,

            "forward_loss":
                forward_loss.detach(),

            "backward_loss":
                backward_loss.detach(),

            "correspondence_accuracy":
                correspondence_accuracy.detach(),

            "positive_similarity":
                positive_similarity.detach()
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


def test_v_loss():

    torch.manual_seed(42)

    num_points = 64
    channels = 32

    # --------------------------------------------------
    # GOOD CASE
    #
    # Each transformed feature is almost the same
    # as its corresponding source feature.
    # --------------------------------------------------

    source_features = torch.randn(
        num_points,
        channels,
        requires_grad=True
    )

    transformed_features = (
        source_features.detach()
        +
        0.05 * torch.randn(
            num_points,
            channels
        )
    )

    transformed_features.requires_grad_(True)

    criterion = VEquivarianceLoss(
        temperature=0.1
    )

    result = criterion(
        source_features,
        transformed_features
    )

    print("\n--- GOOD CORRESPONDENCE TEST ---")

    print(
        "V loss:",
        result["loss"].item()
    )

    print(
        "Correspondence accuracy:",
        result["correspondence_accuracy"].item()
    )

    print(
        "Positive similarity:",
        result["positive_similarity"].item()
    )

    # Backpropagation
    result["loss"].backward()

    print(
        "Source gradient exists:",
        source_features.grad is not None
    )

    print(
        "Transformed gradient exists:",
        transformed_features.grad is not None
    )


    # --------------------------------------------------
    # BAD CASE
    #
    # Completely unrelated features.
    # --------------------------------------------------

    random_source = torch.randn(
        num_points,
        channels
    )

    random_transformed = torch.randn(
        num_points,
        channels
    )

    bad_result = criterion(
        random_source,
        random_transformed
    )

    print("\n--- RANDOM CORRESPONDENCE TEST ---")

    print(
        "V loss:",
        bad_result["loss"].item()
    )

    print(
        "Correspondence accuracy:",
        bad_result["correspondence_accuracy"].item()
    )

    print(
        "Positive similarity:",
        bad_result["positive_similarity"].item()
    )


if __name__ == "__main__":
    test_v_loss()




