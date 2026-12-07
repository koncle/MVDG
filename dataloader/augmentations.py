import math

import torch
from PIL import Image
from torchvision import transforms
import numpy as np

import torch.nn.functional as F

from dataloader.randaug import RandAugment


class FeatureAug():
    def resized_crop(self, image, size, scale=(0.8, 1.0)):
        return transforms.RandomResizedCrop(size, scale=scale)(image)

    def rand_flip(self, image):
        return transforms.RandomHorizontalFlip()(image)


class Aug(object):
    def __init__(self, args):
        self.args = args
        self.crop = getattr(args, 'aug_crop', True)
        self.flip = getattr(args, 'aug_flip', True)
        self.jitter = getattr(args, 'aug_jitter', False)
        self.randaug = getattr(args, 'aug_randaug', False)
        self.do_patchify = False
        self.aug_num = args.MVP_bs
        self.resized_crop = transforms.RandomResizedCrop(args.img_size, scale=(args.min_scale, 1))
        self.rand_flip = transforms.RandomHorizontalFlip()
        p = .4
        self.randaug_op = RandAugment(4, getattr(args, 'randaug_magnitude', 3))
        self.jitter_op = transforms.ColorJitter(p, p, p, p)
        self.post_t = transforms.Compose([
            transforms.Resize(args.img_size),
            transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def patchify(self, image, patch_size=16):
        x = image.unsqueeze(0)
        size = patch_size
        stride = patch_size
        patches = x.unfold(2, size, stride).unfold(3, size, stride) # 1 x 3 x n x n x size x size
        n = patches.shape[2]
        patches = patches.contiguous().view(1, 3, -1, size, size) # 1 x 3 x n^2 x size x size
        return patches[0]

    def mask_patches(self, patches, mask_prob=0.5):
        mean_patch = patches.mean((1,2,3), keepdims=True)
        n = patches.shape[1]
        mask = (torch.rand((1, n, 1, 1)) < mask_prob).float()
        patches = patches * (1-mask) + mean_patch * mask
        return patches

    def assemble_patches(self, new_patches):
        n, size = int(math.sqrt(new_patches.shape[1])), new_patches.shape[3]
        new_image = new_patches.view(1, 3, n, n, size, size)
        new_image = new_image.permute(0, 1, 2, 4, 3, 5)
        new_image = new_image.contiguous().view(1, 3, n * size, n * size)
        return new_image

    def mix_patches(self, patch_list):
        patch_list = torch.cat(patch_list, 0)
        # N x 3 x n^2 x size x size
        n = patch_list.shape[2]
        N = len(patch_list)
        mask = F.one_hot(torch.randint(0, N, (n,)), N).permute(1, 0).float()  # n*n x N => N x n*n
        mask = mask.view(N, 1, -1, 1, 1)
        new_patches = (patch_list * mask).sum(0)
        return new_patches

    def channel_aug(self, image):
        inputs = self.test_aug(image, bs=3)
        inputs = torch.stack([inputs[0, 0], inputs[1, 1], inputs[2, 2]], 0)
        return inputs

    def test_aug(self, image, bs=16):
        inputs = []

        post_img = self.post_t(image)
        for i in range(bs):
            img = image
            if self.flip:
                img = self.rand_flip(img)

            if self.jitter:
                img2 = self.jitter_op(img)
                img = Image.blend(img, img2, alpha=0.5)

            if self.randaug:
                img = self.randaug_op.aug_batch([img])[0]

            if self.crop:
                img = self.resized_crop(img)

            img = self.post_t(img)

            if self.do_patchify:
                img = self.patchify(img, patch_size=16)
                img = self.mask_patches(img, mask_prob=0.05)
                img = self.assemble_patches(img)[0]
            lam = 0.5
            # img = lam * img + (1 - lam) * post_img
            inputs.append(img)

        inputs = torch.stack(inputs, 0)
        return inputs
