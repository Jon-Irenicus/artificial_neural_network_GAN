"""Generative adversarial network (GAN): generator and discriminator.

TODO: complete the classes `Generator` and `Discriminator`.

You are free to design the architectures (type and number of layers, their
sizes, the latent dimension), but keep the interface described in the
docstrings: the notebook and the other files rely on it.

Notation
    B      : number of images in a batch
    z      : latent variables,             shape (B, latent_dim), z ~ N(0, I)
    x      : real images,                  shape (B, 1, 32, 32), values in [0, 1]
    G(z)   : generated images,             shape (B, 1, 32, 32), values in [0, 1]
    logits : outputs of the discriminator, shape (B,), one real number per image
    D(x)   : sigmoid(logit), the probability that the image x is real
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim=64, num_classes=5, ema_decay=0.999):
        """Define the layers of the generator.

        The notebook creates the generator with `Generator()`, so every
        argument you add needs a default value.

        Must set `self.latent_dim` (int, at least 2): the dimension of z.
        """
        super().__init__()
        # TODO: set self.latent_dim and define the layers
        self.latent_dim = latent_dim
        self.num_classes = num_classes   # the digits 0, 1, 2, 3, 4
        self.layers = nn.Sequential(
            nn.Linear(in_features=latent_dim + num_classes, out_features=256*4*4),
            nn.Unflatten(1, (256, 4, 4)), nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(in_channels=64, out_channels=1, kernel_size=4, stride=2, padding=1, bias=True),
            nn.Sigmoid()
        )

        # Exponential moving average (EMA) of the weights and of the BatchNorm
        # statistics of `layers` over the training steps. The weights of a GAN
        # keep moving around during the training; their average generates
        # better images. In evaluation mode the generator uses the average.
        # The averages are buffers: they are saved with the model, but they
        # are not parameters, so the optimizer does not update them.
        self.ema_decay = ema_decay
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))
        for name, tensor in self.layers.state_dict().items():
            self.register_buffer(self._ema_name(name), tensor.clone())

    @staticmethod
    def _ema_name(name):
        return "ema_" + name.replace(".", "_")   # the name of a buffer cannot contain "."

    @torch.no_grad()
    def update_ema(self):
        """Move the averages towards the current values of `layers`.

        To call after every update of the generator (see mytrain.py).
        During the first steps the averages follow the weights closely, so
        that they do not keep the random initial weights.
        """
        updates = self.ema_updates.item()
        decay = min(self.ema_decay, (1 + updates) / (10 + updates))
        self.ema_updates += 1
        for name, tensor in self.layers.state_dict().items():
            average = getattr(self, self._ema_name(name))
            if tensor.is_floating_point():
                average.lerp_(tensor, 1 - decay)
            else:
                average.copy_(tensor)            # counter of BatchNorm

    def classes(self, z):
        """Class (digit) of the image generated from each z.

        The notebook calls the generator with z only, so the class is read
        from z: it is the position of the largest of the first `num_classes`
        values of z. For z ~ N(0, I) every class has the same probability,
        and the same z always gives the same class.

        Args:
            z: latent variables, shape (B, latent_dim).

        Returns:
            classes, shape (B,), integers in 0 .. num_classes - 1.
        """
        return z[:, :self.num_classes].argmax(dim=1)

    def forward(self, z):
        """Generator: images G(z) generated from the latent variables z.

        Args:
            z: latent variables, shape (B, latent_dim).

        Returns:
            generated images, shape (B, 1, 32, 32), values in [0, 1].
        """
        # TODO
        # the class of z is given to the layers as a one-hot vector, next to z
        onehot = F.one_hot(self.classes(z), self.num_classes).to(z.dtype)
        inputs = torch.cat([z, onehot], dim=1)
        if self.training:
            return self.layers(inputs)
        # evaluation mode: the same layers, computed with the averaged weights
        average = {name: getattr(self, self._ema_name(name)) for name in self.layers.state_dict()}
        return torch.func.functional_call(self.layers, average, (inputs,))


class Discriminator(nn.Module):
    def __init__(self, num_classes=5):
        """Define the layers of the discriminator.

        The notebook creates the discriminator with `Discriminator()`, so
        every argument you add needs a default value.
        """
        super().__init__()
        # TODO: define the layers
        # No normalization layer: the discriminator is kept from memorizing the
        # 500 training images by the augmentation in mytrain.py instead.
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.2),
        )
        # logit of "real or generated", and one more term per class that is
        # added when the class of the image is given (projection discriminator)
        self.logit = nn.Conv2d(in_channels=256, out_channels=1, kernel_size=4, stride=1)
        self.class_logit = nn.Conv2d(in_channels=256, out_channels=num_classes, kernel_size=4, stride=1)

    def forward(self, x, y=None):
        """Discriminator: one logit per image.

        The logit is a real number: do not apply a sigmoid at the end. The
        probability that the image x is real is D(x) = sigmoid(logit).

        Args:
            x: real or generated images, shape (B, 1, 32, 32), values in [0, 1].
            y: optional classes of the images, shape (B,), integers. With y,
               the logit says whether x is a real image of the class y.
               The notebook calls the discriminator without y.

        Returns:
            logits, shape (B,).
        """
        # TODO
        h = self.features(x)
        logits = self.logit(h).view(-1)
        if y is not None:
            logits = logits + self.class_logit(h).flatten(1).gather(1, y.view(-1, 1)).view(-1)
        return logits
