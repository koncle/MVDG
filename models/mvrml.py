from collections import defaultdict

import torch

from framework.registry import TrainFuncs, EvalFuncs
from models.meta_util import *
from utils.param_utils import ParamOperator, meta_learning_MAML, ascend_step, descend_step
from utils.tensor_utils import AverageMeterDict, zero_and_update


@TrainFuncs.register('mvrml')
def MVRML(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = meta_optimizers.param_groups[0]['lr'] / 50

    trajectory, length = args.trajectory, args.length
    print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))

    iters = train_data

    fast_opts = None
    for it in range(len(train_data)):
        fast_models = []
        for i in range(trajectory):
            fast_model, fast_opts = init_network(meta_model, meta_lr, fast_opts, Adam=True, beta1=0.9, beta2=0.999)
            for j in range(length):
                data = iters.next()
                data = to(data, device)
                meta_train_data, meta_test_data = split_image_and_label(data, size=args.batch_size, loo=True)

                zero_and_update(fast_opts, get_loss_and_acc(fast_model.step(**meta_train_data), running_loss, running_corrects))
                zero_and_update(fast_opts, get_loss_and_acc(fast_model.step(**meta_test_data), running_loss, running_corrects))
            fast_models.append(get_parameters(fast_model))
        # print(it)
        update_meta_model(meta_model, fast_models, meta_optimizers, meta_lr=1)
    # meta_model.fast_opts = fast_opts
    # re-estimate BN
    # iters.stop()
    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data) // 2, model=meta_model)
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


@TrainFuncs.register('mvrml_content')
def MVRML_content(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = meta_optimizers.param_groups[0]['lr'] / 50

    trajectory, length = args.trajectory, args.length
    print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))

    iters = train_data

    if not hasattr(engine, 'ensemble_model'):
        ensemble_model = EnsembleModel()
        engine.ensemble_model = ensemble_model
        print('Init models')

    ensemble_model = engine.ensemble_model

    fast_opts = None if not hasattr(meta_model, 'fast_opts') else meta_model.fast_opts
    for it in range(len(train_data)):
        fast_models = []
        for i in range(trajectory):
            fast_model, fast_opts = init_network(meta_model, meta_lr, fast_opts, Adam=True, beta1=0.9, beta2=0.999)

            for j in range(length):
                data = iters.next()
                data = to(data, device)
                meta_train_data, meta_test_data = split_image_and_label(data, size=args.batch_size, loo=True)

                meta_train_out = fast_model.step(**meta_train_data)
                meta_train_loss = get_loss_and_acc(meta_train_out, running_loss, running_corrects)
                zero_and_update(fast_opts, meta_train_loss)

                meta_test_out = fast_model.step(**meta_test_data)
                meta_test_loss = get_loss_and_acc(meta_test_out, running_loss, running_corrects)

                meta_test_loss = meta_test_loss

                zero_and_update(fast_opts, meta_test_loss)

            fast_models.append(get_parameters(fast_model))

        update_meta_model(meta_model, fast_models, meta_optimizers, meta_lr=1)
        ensemble_model.update_model(meta_model)

    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data) // 2, model=meta_model)
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


class MVRMLWrapper():
    def __init__(self, params, baseopt=None, outer_lr=0.1, length=3, trajectories=3, use_sgd=True):
        super(MVRMLWrapper, self).__init__()
        self.base_optimizer = baseopt
        self.cur_step = 0
        self.update_step = length * trajectories
        self.outer_lr = outer_lr
        self.trajectories = trajectories
        self.length = length
        self.state = defaultdict()
        self.use_sgd = use_sgd
        if use_sgd:
            self.opt = torch.optim.SGD(params, lr=self.outer_lr, weight_decay=5e-4)

    def clear_state(self):
        # https://github.com/pytorch/pytorch/issues/32021#issuecomment-573920701
        for group in self.base_optimizer.param_groups:
            group.update(self.base_optimizer.defaults)

    def clear(self):
        self.state = {}

    def recover_weights(self, prefix=0):
        for group in self.base_optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]['old_p' + str(prefix)].data.clone()

    def save_weights(self, prefix=0):
        for group in self.base_optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                if p not in self.state:
                    self.state[p] = {}
                self.state[p]["old_p" + str(prefix)] = p.data.clone()

    def update(self, meta_update=True):
        trajectories = self.trajectories
        outer_lr = self.outer_lr
        for group in self.base_optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                target_weights = sum([self.state[p]["old_p" + str(prefix)] for prefix in range(1, trajectories + 1)]) / trajectories
                if self.use_sgd:
                    p.grad = (p - target_weights)
                else:
                    p.data = (p - (p - target_weights) * outer_lr).data
        if self.use_sgd and meta_update:
            self.opt.step()

    def eval(self):
        self.save_weights(prefix='eval')
        self.recover_weights(prefix=0)

    def train(self):
        if len(self.base_optimizer.state) > 0:
            self.recover_weights(prefix='eval')

    @torch.no_grad()
    def step(self, force=False, meta_update=True):
        self.cur_step += 1

        if self.cur_step == 1:
            self.save_weights(0)

        # update inner loop
        self.base_optimizer.step()

        if self.cur_step % self.length == 0:
            self.save_weights(self.cur_step // self.length)  # 1, 2, 3
            self.recover_weights()

        # update slow weights
        if self.cur_step == self.update_step or force:
            self.cur_step = 0
            self.update(meta_update)


@TrainFuncs.register('mvrml_replicated')
def MVRML_rep(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = meta_optimizers.param_groups[0]['lr'] / 50

    trajectory, length = args.trajectory, args.length
    print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))

    iters = train_data

    if not hasattr(engine, 'ensemble_model'):
        ensemble_model = EnsembleModel()
        engine.ensemble_model = ensemble_model
        print('Init models')
    adam_opt = torch.optim.Adam(meta_model.parameters(), lr=1e-3, weight_decay=5e-4)
    wrapper = MVRMLWrapper(meta_model.parameters(), baseopt=adam_opt, outer_lr=0.05, length=length * 2, trajectories=trajectory)

    for it in range(len(train_data)):
        for i in range(trajectory):
            for j in range(length):
                data = iters.next()
                data = to(data, device)
                meta_train_data, meta_test_data = split_image_and_label(data, size=args.batch_size, loo=True)

                meta_train_out = meta_model.step(**meta_train_data)
                meta_train_loss = get_loss_and_acc(meta_train_out, running_loss, running_corrects)
                adam_opt.zero_grad()
                meta_train_loss.backward()
                wrapper.step(meta_update=False)

                meta_test_out = meta_model.step(**meta_test_data)
                meta_test_loss = get_loss_and_acc(meta_test_out, running_loss, running_corrects)
                adam_opt.zero_grad()
                meta_test_loss.backward()
                wrapper.step(meta_update=False)
        meta_optimizers.step()
    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data) // 2, model=meta_model)
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


@EvalFuncs.register('mvrml_content')
def deepall_eval(model, eval_data, lr, epoch, args, engine, mode):
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    device = engine.device

    model.eval()

    with torch.no_grad():
        if isinstance(eval_data, (tuple, list)):
            eval_data = eval_data[0]
        for i, data_list in enumerate(eval_data):
            data_list = to(data_list, device)
            outputs = model(**data_list, epoch=epoch, step=len(eval_data) * epoch + i, engine=engine, train_mode='test')
            get_loss_and_acc(outputs, running_loss, running_corrects)

    ensemble_model = engine.ensemble_model

    if mode == 'eval':
        val_loss = running_loss.get_average_dicts()['main']
        # ensemble_model.add_model(model, val_loss)
        ensemble_model.update_loss(val_loss)

    if mode == 'test':
        # save_dict = {
        #     'models': ensemble_model.cached_models,
        #     'losses': ensemble_model.val_losses,
        # }
        # torch.save(save_dict, os.path.join(engine.path, 'models', 'Ensemble.pt'))

        scales = [0, 0.5, 1, 3, 5, 10, 20]
        models = []
        for i, s in enumerate(scales):
            avg_model = ensemble_model.get_avg_model(model, s)
            avg_model = avg_model.to(device)
            models.append(avg_model)

        # AveragedModel(start_epoch=0, device=device).update_bn(engine.source_train, epoch, iters=len(engine.source_train) // 2, model=avg_model)
        outs = [reset_model(m) for m in models]
        loader = engine.source_train
        with torch.no_grad():
            if not hasattr(loader, 'next'):
                loader = iter(loader)
            for i in range(len(engine.source_train) // 2):
                if hasattr(loader, 'next'):
                    data_list = to(loader.next(), device)
                else:
                    data_list = to(next(loader), device)
                [m(**data_list) for m in models]
        [recover_model(m, *o) for m, o in zip(models, outs)]

        with torch.no_grad():
            if isinstance(eval_data, (tuple, list)):
                eval_data = eval_data[0]
            for i, data_list in enumerate(eval_data):
                data_list = to(data_list, device)
                for m, s in zip(models, scales):
                    outputs = m(**data_list)
                    get_loss_and_acc(outputs, running_loss, running_corrects, prefix='Ensemble-{}_'.format(s))
        print('save to Ensemble.pt')
        states = [m.state_dict() for m in models]

        save_dict = {
            'models': ensemble_model.cached_models,
            'losses': ensemble_model.val_losses,
            'states': states
        }
        torch.save(save_dict, os.path.join(engine.path, 'models', 'Ensemble.pt'))

    loss, acc = running_loss.get_average_dicts(), running_corrects.get_average_dicts()

    return acc['main'], (loss, acc)
