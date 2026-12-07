import random

import torch
import torch.nn as nn
from torchvision.models import AlexNet
from torchvision.models import resnet18, resnet50, alexnet
import torch.nn.functional as F

__all__ = ['AlexNet', 'Resnet']

from torchvision.models.resnet import BasicBlock

from torchvision.transforms import transforms

from framework.registry import Backbones
from utils.visualize import show_graphs


def init_classifier(fc):
    nn.init.xavier_uniform_(fc.weight, .1)
    nn.init.constant_(fc.bias, 0.)
    return fc


import numpy as np

import torchvision.transforms.functional as TF


class MixStyle(nn.Module):
    """MixStyle.
    Reference:
      Zhou et al. Domain Generalization with MixStyle. ICLR 2021.
    """

    def __init__(self, p=0.5, alpha=0.3, eps=1e-6):
        """
        Args:
          p (float): probability of using MixStyle.
          alpha (float): parameter of the Beta distribution.
          eps (float): scaling parameter to avoid numerical issues.
        """
        super().__init__()
        self.p = p
        self.beta = torch.distributions.Beta(alpha, alpha)
        self.eps = eps
        self.alpha = alpha

        print("* MixStyle params")
        print(f"- p: {p}")
        print(f"- alpha: {alpha}")

    def __repr__(self):
        return f"MixStyle(p={self.p}, alpha={self.alpha}, eps={self.eps})"

    def forward(self, x, noise=0):
        if not self.training:
            return x

        if random.random() > self.p:
            return x

        B = x.size(0)

        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True)
        sig = (var + self.eps).sqrt()
        # mu, sig = mu.detach(), sig.detach()
        x_normed = (x - mu) / sig

        # lmda = self.beta.sample((B, 1, 1, 1))
        # lmda = lmda.to(x.device)

        lmda = 0

        perm = torch.randperm(B)
        mu2, sig2 = mu[perm], sig[perm]
        mu_mix = mu * lmda + mu2 * (1 - lmda)
        sig_mix = sig * lmda + sig2 * (1 - lmda)

        if noise > 0:
            mu_noise = torch.rand_like(mu_mix) * 2 - 1
            mu_noise = mu_noise / mu_noise.norm(p=2) * noise
            mu_mix += mu_noise

            sig_noise = torch.rand_like(sig_mix) * 2 - 1
            sig_noise = sig_noise / sig_noise.norm(p=2) * noise
            sig_mix += sig_noise

        return x_normed * sig_mix + mu_mix


def forward(self, x):
    identity = x

    scale = 0.15
    if self.training:
        mu, sigma = x.mean((2,3), keepdim=True), x.std((2,3), keepdim=True)
        noise1 = torch.randn((x.shape[0], x.shape[1], 1, 1)).to(x.device) * scale + 1
        # noise2 = torch.randn((x.shape[0], x.shape[1], 1, 1)).to(x.device) * scale
        x = x * noise1 #+ noise2

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)

    if self.downsample is not None:
        identity = self.downsample(x)

    out += identity
    out = self.relu(out)

    return out

# BasicBlock.forward = forward

@Backbones.register('resnet50')
@Backbones.register('resnet18')
class Resnet(nn.Module):
    def __init__(self, num_classes, pretrained=False, args=None):
        super(Resnet, self).__init__()
        if '50' in args.backbone:
            print('Using resnet-50')
            resnet = resnet50(pretrained=pretrained)
            self.in_ch = 2048
        else:
            resnet = resnet18(pretrained=pretrained)
            self.in_ch = 512
        self.conv1 = resnet.conv1
        self.relu = resnet.relu
        self.bn1 = resnet.bn1
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        self.fc = nn.Linear(self.in_ch, num_classes, bias=False)
        if args.in_ch != 3:
            self.init_conv1(args.in_ch, pretrained)
        self.dropout = nn.Dropout(p=0.5)
        self.mixstyle = MixStyle()
        self.args = args
        self.store_start = False
        print('StyleNoise : ', self.args.style_noise)

    def init_conv1(self, in_ch, pretrained):
        model_inplanes = 64
        conv1 = nn.Conv2d(in_ch, model_inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        old_weights = self.conv1.weight.data
        if pretrained:
            for i in range(in_ch):
                self.conv1.weight.data[:, i, :, :] = old_weights[:, i % 3, :, :]
        self.conv1 = conv1

    def aug(self, feat_raw, aug_N):
        scale = [0.8, 1]
        N, C, H, W = feat_raw.shape
        feats = [feat_raw]
        for i in range(aug_N):
            feat = feat_raw
            feat = transforms.RandomResizedCrop((H, W), scale=scale)(feat_raw)
            feat = transforms.RandomHorizontalFlip()(feat)
            feats.append(feat)
        return torch.stack(feats, dim=0).reshape(-1, C, H, W)

    def merge_aug(self, feats, aug_N):
        N, C, H, W = feats.shape
        return feats.reshape(aug_N + 1, -1, C, H, W).mean(0)

    def forward(self, x, layer_idx=-4, N=8):
        net = self

        if layer_idx == -1:
            x = self.aug(x, N)

        x = net.conv1(x)

        x = net.bn1(x)
        x = net.relu(x)
        x = net.maxpool(x)

        l1 = net.layer1(x)

        l2 = net.layer2(l1)

        if layer_idx == 2:
            l2 = self.aug(l2, N)

        l3 = net.layer3(l2)

        if layer_idx == 3:
            l3 = self.aug(l3, N)

        if self.args.mixstyle and self.training:
            l3 = self.mixstyle(l3, noise=self.args.style_noise)

        if self.training:
            if self.args.store_style and self.store_start:
                l3 = self.mixstyle(l3)

        l4 = net.layer4(l3)

        if layer_idx > -2:
            l4 = self.merge_aug(l4, N)

        logits = self.fc(l4.mean((2, 3)))
        return x, l1, l2, l3, l4, logits

    def forward_(self, x):
        net = self
        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)
        x = net.maxpool(x)

        l1 = net.layer1(x)
        l2 = net.layer2(l1)
        l3 = net.layer3(l2)
        l4 = net.layer4(l3)
        # l4 = self.dropout(l4)
        logits = self.fc(l4.mean((2, 3)))
        return x, l1, l2, l3, l4, logits

    def get_lr(self, fc_weight):
        lrs = [
            ([self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4], 1.0),
            (self.fc, fc_weight)
        ]
        return lrs
