import shutil
import inspect
import time

import numpy as np
from copy import deepcopy
from pathlib import Path

import torch
from torch.distributed import destroy_process_group

from framework.registry import Models, Datasets, EvalFuncs, show_entries_and_files, TrainFuncs
from framework.engine import GenericEngine
from framework.log import generate_exp
from utils.tensor_utils import mkdir, Timer
import torch.multiprocessing as mp
import torch.distributed as dist


class Experiments(object):
    def __init__(self, args, local_rank=0, world_size=1):
        self.args = args
        self.exp_num = self.args.exp_num
        self.start_time = self.args.start_time
        self.times = self.args.times
        self.dataset = self.args.dataset
        self.domains = Datasets[self.dataset].Domains
        self.save_path = Path(self.args.save_path)
        self.local_rank = local_rank

        self.print(args)

        mkdir(self.save_path, level=3)
        with open(self.save_path / 'args.txt', 'a') as f:
            f.write(str(args) + '\n\n')
        if args.show_entry:
            show_entries_and_files()
        if args.distributed:
            self.init_dist(local_rank, world_size)

    def backup(self, args):
        print('Backing up..............')
        dir = self.save_path / 'backup'
        dir.mkdir(exist_ok=True)
        file = Models.get_src_file(args.model)
        print(file)
        shutil.copy(file, dir)

        file = TrainFuncs.get_src_file(args.train)
        print(file)
        shutil.copy(file, dir)

        file = EvalFuncs.get_src_file(args.eval)
        print(file)
        shutil.copy(file, dir)
        shutil.copy(Datasets.get_src_file(args.dataset), dir)

    def run(self):
        print()
        try:
            if self.args.do_train and self.local_rank == 0:
                self.backup(self.args)
            if self.exp_num[0] == -2:
                self.print('Run All Exp Many Times !!!')
                self.run_all_exp_many_times(self.times)
            elif self.exp_num[0] == -1:
                self.print('Run All Exp !!!')
                self.run_all_exp(self.start_time)
            else:
                for num in self.exp_num:
                    self.print('Run One Exp !!!')
                    assert num >= 0
                    self.run_one_exp(exp_idx=num, time=self.args.start_time)
        except Exception as e:
            import traceback
            traceback.print_exc()
            if self.local_rank == 0:
                with open(self.save_path / 'error.txt', 'w') as f:
                    traceback.print_exc(None, f)

    def run_all_exp_many_times(self, times=3):
        acc_array = []
        if self.local_rank == 0:
            f = open(self.save_path / 'many_exp.txt', 'a')
        else:
            f = None
        if True:
            for t in range(times):
                self.print('============= Run {} ============='.format(self.start_time + t))
                acc_array.append(self.run_all_exp(self.start_time + t))

            acc_array = np.array(acc_array)  # times x (domains+1)  # +1 is the mean acc
            assert acc_array.shape[1] == len(self.domains) + 1
            std = acc_array.std(axis=0)
            mean = acc_array.mean(axis=0)

            names = self.domains + ['Mean']
            for i, (d, m, s) in enumerate(zip(names, mean, std)):
                self.print('{} : {:.2f}+-{:.2f} \n'.format(d, m, s))
                self.write(f, '{} : {:.2f}+-{:.2f} \n'.format(d, m, s))
            if self.args.do_train:
                # generate_last_exp(self.save_path, domains=self.domains, times=times)
                generate_exp(self.save_path, domains=self.domains, times=times, type='last')
        if f:
            f.close()

    def run_all_exp(self, time):
        test_acc = []
        if self.local_rank == 0:
            f = open(str(self.save_path / 'all_exp.txt'), 'a')
        else:
            f = None
        if True:
            self.print('------------- New Exp -------------')
            self.write(f, '------------- New Exp -------------\n')
            for i, d in enumerate(self.domains):
                acc = self.run_one_exp(exp_idx=i, time=time) * 100
                self.print('{} : {:.2f} \n'.format(d, acc))
                self.write(f, '{} : {:.2f} \n'.format(d, acc))
                test_acc.append(acc)
            mean_acc = np.mean(test_acc)
            self.print('Mean acc : {} \n\n'.format(mean_acc))
            self.write(f, 'Mean acc : {} \n\n'.format(mean_acc))
        test_acc.append(mean_acc)
        if f:
            f.close()
        return test_acc

    def init_dist(self, local_rank, world_size):
        torch.cuda.set_device(local_rank)
        dist_url = 'tcp://127.0.0.1:' + str(9000 + (int(time.time() % 1000)))
        # if local_rank == 0:
        self.print("{}, {}, {}".format(dist_url, local_rank, world_size))
        torch.distributed.init_process_group(backend='nccl',
                                             init_method=dist_url,
                                             world_size=world_size,
                                             rank=local_rank)

    def init_distributed(self, local_rank, world_size, args, child_conn, exp_time):
        self.init_dist(local_rank, world_size)
        self.print('?')
        engine = GenericEngine(args, exp_time)
        test_acc = engine.train()

        if child_conn:
            if local_rank == 0:
                child_conn.send(test_acc)
                child_conn.close()
            else:
                child_conn.close()

        if local_rank == 0:
            with Timer('Quit dataloader time'):
                engine.close()
        else:
            engine.close()

    def run_dist(self, ):
        pass

    def run_one_exp(self, exp_idx=0, time=0):
        args = deepcopy(self.args)
        args.exp_num = [exp_idx]
        args.save_path = str(Path(args.save_path) / '{}{}'.format(self.domains[exp_idx], time))
        engine = GenericEngine(args, time)
        test_acc = engine.train()
        return test_acc

    def print(self, s):
        if self.local_rank == 0:
            print(s)

    def write(self, f, s):
        if f and self.local_rank == 0:
            f.write(s)
