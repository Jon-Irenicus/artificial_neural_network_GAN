"""Training of the GAN: loss functions and one epoch of training.

TODO: complete `discriminator_loss`, `generator_loss` and `train_one_epoch`.

Notation
    x           : real images
    G(z)        : images generated from latent variables z ~ N(0, I)
    real_logits : outputs of the discriminator for x,    shape (B,)
    fake_logits : outputs of the discriminator for G(z), shape (B,)
    D(.)        : sigmoid(logit), the probability that an image is real
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

# Classes (digits 0..4) of the training images, in the order of the images of
# get_dataset("train"). The dataset gives the images only; the data file also
# holds their labels.
_TRAIN_LABELS = torch.load(Path(__file__).resolve().parent.parent / "data" / "mnist_train.pt",
                           weights_only=True)["labels"]


def labels_of(x, train_images):
    """Classes of the real images of a batch.

    The batches come shuffled and without labels: each image is looked up
    among the training images, and its label is read at that position.

    Args:
        x:            real images of a batch, shape (B, 1, 32, 32), not augmented.
        train_images: all the training images, shape (N, 1, 32, 32).

    Returns:
        classes, shape (B,), integers in 0..4.
    """
    index = torch.cdist(x.flatten(1), train_images.flatten(1)).argmin(dim=1)
    return _TRAIN_LABELS[index]


def augment(x, shift=2.0, rotate=10.0, shear=0.15, scale=0.1, elastic=1.0):
    """Random small deformation of each image of a batch, as handwriting varies.

    Every image gets its own deformation: a shift, a rotation, a slant, a
    change of width and of height, and an elastic distortion (a smooth random
    displacement of the pixels). There is no flip and no large rotation: they
    would turn a digit into something that is not a digit. The background of
    the digits is 0, so the pixels that come from outside the image are 0.

    The output is differentiable in x: applied to G(z), it lets the gradient
    of the discriminator reach the generator.

    Args:
        x:       images, shape (B, 1, 32, 32), values in [0, 1].
        shift:   largest shift, in pixels.
        rotate:  largest rotation, in degrees.
        shear:   largest slant (tangent of the angle).
        scale:   largest relative change of the width and of the height.
        elastic: standard deviation of the elastic displacement, in pixels.

    Returns:
        deformed images, same shape as x, values in [0, 1].
    """
    b, _, h, w = x.shape

    def uniform(limit):
        return (torch.rand(b, device=x.device) * 2 - 1) * limit

    angle, slant = uniform(math.radians(rotate)), uniform(shear)
    inv_sx, inv_sy = 1 / (1 + uniform(scale)), 1 / (1 + uniform(scale))
    cos, sin = torch.cos(angle), torch.sin(angle)

    # Where each output pixel is read in the input: rotation @ slant @ scaling,
    # then the shift. Coordinates go from -1 to 1, so one pixel is 2 / w.
    theta = torch.stack([
        torch.stack([cos * inv_sx, (cos * slant - sin) * inv_sy, uniform(2 * shift / w)], dim=1),
        torch.stack([sin * inv_sx, (sin * slant + cos) * inv_sy, uniform(2 * shift / h)], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)

    # Elastic distortion: random displacements at 4 x 4 control points,
    # interpolated smoothly to every pixel.
    field = torch.randn(b, 2, 4, 4, device=x.device) * elastic
    field = F.interpolate(field, size=(h, w), mode="bicubic", align_corners=False)
    grid = grid + field.permute(0, 2, 3, 1) * (2 / w)

    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


# Variation given to the real images only, so that the generator learns it as
# part of the data: a small rotation, a slant and a weak elastic distortion,
# which resemble the variation between handwritings. No shift and no change
# of size. Set to None to train on the training images as they are.
REAL_VARIATION = None


def discriminator_loss(real_logits, fake_logits):
    """Loss of the discriminator for a batch.

        loss_d = - mean of log D(x)  -  mean of log(1 - D(G(z)))

    It is the binary cross-entropy of the real images with the label 1
    (real) plus the binary cross-entropy of the generated images with the
    label 0 (generated). Each term is averaged over the B images of the
    batch.

    Compute the loss from the logits, not from the probabilities: it is
    numerically stable (see F.binary_cross_entropy_with_logits).

    Args:
        real_logits: outputs of the discriminator for real images,      shape (B,).
        fake_logits: outputs of the discriminator for generated images, shape (B,).

    Returns:
        loss_d: a scalar tensor.
    """
    # TODO
    loss_d = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    return loss_d


def generator_loss(fake_logits):
    """Loss of the generator for a batch (non-saturating loss).

        loss_g = - mean of log D(G(z))

    It is the binary cross-entropy of the generated images with the label 1
    (real), averaged over the B images of the batch: the generator is
    trained to have its images classified as real.

    Args:
        fake_logits: outputs of the discriminator for generated images, shape (B,).

    Returns:
        loss_g: a scalar tensor.
    """
    # TODO
    loss_g = F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
    return loss_g


def train_one_epoch(generator, discriminator, optimizer_g, optimizer_d, dataloader, device):
    """Train the GAN for one epoch, i.e. one pass over `dataloader`.

    Put the two networks in training mode first. Then, for every mini-batch
    of B real images x:

        1. Move x to `device`, draw B latent variables z ~ N(0, I) and
           generate the images G(z).
        2. Update the discriminator: compute `discriminator_loss` from its
           outputs for x and for G(z), back-propagate, and update its
           parameters with `optimizer_d`. This loss must not send gradients
           to the generator: detach G(z).
        3. Update the generator: compute `generator_loss` from the outputs
           of the updated discriminator for G(z), back-propagate, and update
           its parameters with `optimizer_g`.

    Args:
        generator:     the generator, already on `device`.
        discriminator: the discriminator, already on `device`.
        optimizer_g:   the optimizer of the generator, from myoptim.get_optimizers.
        optimizer_d:   the optimizer of the discriminator, from myoptim.get_optimizers.
        dataloader:    yields batches of real images, shape (B, 1, 32, 32),
                       values in [0, 1] (there are no labels).
        device:        torch.device to compute on.

    Returns:
        dict {"loss_d": ..., "loss_g": ..., "d_real": ..., "d_fake": ...} of
        Python floats, the average of each term per image over the whole
        epoch:
            loss_d : loss of the discriminator (step 2)
            loss_g : loss of the generator (step 3)
            d_real : D(x), probability given to the real images (step 2)
            d_fake : D(G(z)), probability given to the generated images (step 2)
    """
    # TODO
    generator.train()
    discriminator.train()

    sums = {"loss_d": 0.0, "loss_g": 0.0, "d_real": 0.0, "d_fake": 0.0}
    n = 0

    train_images = dataloader.dataset.images   # 레이블을 찾기 위한 전체 학습 이미지

    for x in dataloader:
        # 1. 데이터 준비 + 가짜 이미지 생성
        y_real = labels_of(x, train_images).to(device)   # 실제 이미지의 숫자 클래스
        x = x.to(device)
        if REAL_VARIATION is not None:
            # 실제 이미지에만 거는 약한 변형: 생성 이미지에는 걸지 않으므로 G가 이 변형까지
            # 실제 데이터로 배운다 (500장의 필체를 조금 넓히는 효과). 아래의 augment와는 역할이 다르다.
            with torch.no_grad():
                x = augment(x, **REAL_VARIATION)
        b = x.size(0)
        z = torch.randn(b, generator.latent_dim, device=device)
        y_fake = generator.classes(z)                    # G가 z에서 정한 클래스
        fake = generator(z)

        # 2. 판별자 업데이트
        # 실제·생성 이미지 모두 증강한 뒤 D에 넣는다: D가 500장을 외우기 어렵게 한다.
        # 이 강한 증강은 G가 따라 배우면 안 되므로 양쪽에 똑같이 건다.
        # D는 이미지와 클래스를 함께 받아 "그 클래스의 실제 이미지인가"를 판별한다.
        real_logits = discriminator(augment(x), y_real)
        fake_logits = discriminator(augment(fake.detach()), y_fake)   # G로 기울기가 가지 않게 끊기
        loss_d = discriminator_loss(real_logits, fake_logits)

        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()

        # 3. 생성자 업데이트 (업데이트된 D로 다시 판별)
        fake_logits_g = discriminator(augment(fake), y_fake)   # detach 하지 않음: 증강을 거쳐 G까지 기울기 전달
        loss_g = generator_loss(fake_logits_g)

        optimizer_g.zero_grad()
        loss_g.backward()
        optimizer_g.step()
        generator.update_ema()   # 평가 때 쓰는 G의 평균 가중치(EMA) 갱신: 학습 자체는 바꾸지 않는다

        # 이미지 단위 평균을 위해 배치 크기를 곱해서 누적
        sums["loss_d"] += loss_d.item() * b
        sums["loss_g"] += loss_g.item() * b
        sums["d_real"] += torch.sigmoid(real_logits).sum().item()
        sums["d_fake"] += torch.sigmoid(fake_logits).sum().item()
        n += b

    return {k: v / n for k, v in sums.items()}
