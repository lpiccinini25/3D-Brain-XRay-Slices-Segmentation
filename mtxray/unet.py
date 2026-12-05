"""A plain 2D U-Net (Ronneberger et al. 2015) with BatchNorm."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=4, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.downs = nn.ModuleList([DoubleConv(in_ch, chs[0])] +
                                   [DoubleConv(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                  for i in reversed(range(depth))])
        self.up_convs = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i])
                                       for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.downs):
            x = down(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, conv in zip(self.ups, self.up_convs):
            x = up(x)
            x = conv(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


class SimpleCNN(nn.Module):
    """No downsampling, small receptive field: the 'CNN' rung of the ladder
    between pixel classifiers and the U-Net."""

    def __init__(self, in_ch=1, n_classes=4, width=32, layers=6):
        super().__init__()
        mods, c = [], in_ch
        for i in range(layers):
            mods += [nn.Conv2d(c, width, 3, padding=2 ** (i % 3), dilation=2 ** (i % 3),
                               bias=False),
                     nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        mods.append(nn.Conv2d(width, n_classes, 1))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def dice_loss(logits, target, eps=1.0):
    probs = logits.softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


def focal_loss(logits, target, gamma=2.0, weight=None):
    ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
    return ((1 - pt) ** gamma * ce).mean()
