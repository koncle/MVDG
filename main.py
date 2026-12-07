import ast
import sys
import argparse

import torch

from framework.exp import Experiments
import torch.multiprocessing as mp


def get_default_parser():
    dataset = 'PACS'
    parser = argparse.ArgumentParser()
    parser.add_argument('--show-entry', action='store_true')

    parser.add_argument('--data-root', default='/data/DataSets/')
    parser.add_argument('--dataset', default='{}'.format(dataset))
    parser.add_argument('--save-path', default='test'.format(dataset))
    parser.add_argument('--backbone', type=str, default='resnet18')
    parser.add_argument('--model', default='ERM')
    parser.add_argument('--train', default='deepall')
    parser.add_argument('--eval', default='deepall')

    parser.add_argument('--exp-num', nargs='+', type=int, default=[1],
                        help='num >= 0 select which domain to train, num == -1 to train all domains,  num == -2 to trian all domains multi times. ')
    parser.add_argument('--start-time', type=int, default=0)
    parser.add_argument('--times', type=int, default=3)

    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--num-epoch', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)

    # almost no need to change
    parser.add_argument('--eval-step', type=int, default=1)
    parser.add_argument('--save-step', type=int, default=1000)  # Save steps
    parser.add_argument('--start-save-epoch', type=int, default=1000)  # Save steps
    parser.add_argument('--save-last', action='store_true')

    # scheduler
    parser.add_argument('--scheduler', default='step')
    parser.add_argument('--lr-decay-gamma', type=float, default=0.1)

    # optimizer
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--fc-weight', type=float, default=10.0)
    parser.add_argument('--optimizer', type=str, default='sgd')
    parser.add_argument('--opt-split', action='store_true')
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--nesterov', type=ast.literal_eval, default=True)
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--in-ch', default=3, type=int)

    # dataset
    parser.add_argument('--loader', default='standard', choices=['standard', 'meta', 'original'])
    parser.add_argument('--img-size', default=224, type=int)
    parser.add_argument('--color-jitter', type=ast.literal_eval, default=True)  # important
    parser.add_argument('--min-scale', type=float, default=0.8)
    parser.add_argument('--domain-label', action='store_true')
    parser.add_argument('--data-path', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--src', nargs='+', type=int, default=[-1])
    parser.add_argument('--tgt', nargs='+', type=int, default=[-1])
    parser.add_argument('--do-train', type=ast.literal_eval, default=True)
    parser.add_argument('--do-not-transform', action='store_true')
    parser.add_argument('--load-path', type=str, default='')
    parser.add_argument('--test-with-eval', action='store_true')
    parser.add_argument('--replace', action='store_true')

    # ------ customized parameters ------
    parser.add_argument('--meta-lr', default=0.1, type=float)
    parser.add_argument('--trajectory', default=3, type=int)
    parser.add_argument('--length', default=3, type=int)
    parser.add_argument('--cuda-loader', type=ast.literal_eval, default=False)  # important

    parser.add_argument('--MVP', action='store_true')
    parser.add_argument('--MVP-bs', default=32, type=int)
    parser.add_argument('--MVP-model-path', default='', help='The models path for the models')

    parser.add_argument('--distributed', action='store_true')

    parser.add_argument('--noise',  default=-1, type=float)
    parser.add_argument('--ascend', action='store_true')
    parser.add_argument('--kl', action='store_true')
    parser.add_argument('--local_rank', default=0, type=int)
    parser.add_argument('--channel_aug', type=ast.literal_eval, default=False)  # important
    parser.add_argument('--adam', action='store_true')
    parser.add_argument('--random-sample', action='store_true')
    parser.add_argument('--affine', action='store_true')
    parser.add_argument('--mixstyle', action='store_true')
    parser.add_argument('--large-batch', action='store_true')
    parser.add_argument('--store-style', action='store_true')
    parser.add_argument('--repeats', default=1, type=int)
    parser.add_argument('--style-noise',  default=-1, type=float)
    parser.add_argument('--rho',  default=-1, type=float)
    parser.add_argument('--unlearn_alpha', default=0, type=float)
    parser.add_argument('--ema-momentum', type=float, default=0.9,
                        help='EMA momentum for ACaMVP adaptive tau1 (default: 0.9)')
    parser.add_argument('--ema-quantile', type=float, default=0.5,
                        help='Quantile for ACaMVP adaptive tau1, e.g. 0.5 = median (default: 0.5)')
    parser.add_argument('--tau1', type=float, default=0.7,
                        help='Sample-selection threshold for weighted CaMVP variants; set 1.0 to augment all samples (full MVP).')
    parser.add_argument('--tau2', type=float, default=0.7)
    parser.add_argument('--aug-crop', type=ast.literal_eval, default=True)
    parser.add_argument('--aug-flip', type=ast.literal_eval, default=True)
    parser.add_argument('--aug-jitter', type=ast.literal_eval, default=False)
    parser.add_argument('--aug-randaug', type=ast.literal_eval, default=False)
    parser.add_argument('--randaug-magnitude', type=int, default=3)
    parser.add_argument('--mvp-chunk-size', type=int, default=0)

    return parser


def run_distributed(local_rank, world_size, args):
    args.local_rank = local_rank
    exp = Experiments(args, local_rank, world_size)
    exp.run()


if __name__ == '__main__':
    parser = get_default_parser()
    args = parser.parse_args()

    if args.distributed:
        world_size = torch.cuda.device_count()
        mp.spawn(run_distributed, nprocs=world_size,
                 args=(world_size, args,))
    else:
        run_distributed(0, 1, args)


# ERM (96.17+ 77.00+ 77.77+ 69.81) = 80.18
# ERM+channel ( 96.89, 76.81, 76.58, 65.36)
# Conv (87.43, 60.50, 70.61, 73.86)
# Conv+channel (87.43, 60.50, 70.61, 73.86)
#   (94.13, 79.30, 76.75, 74.04) = 81