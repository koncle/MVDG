import copy


import numpy
import numpy as np
import torch
from torch import distributed as dist

from framework.loss_and_acc import get_loss_and_acc
from framework.registry import TrainFuncs
from models.meta_util import split_image_and_label, AveragedModel, split_image_and_label_with_fixed_size
from utils.param_utils import ParamOperator, ascend_step, descend_step
from utils.tensor_utils import AverageMeterDict, zero_and_update
from framework.registry import TrainFuncs, EvalFuncs
from models.meta_util import *
from utils.param_utils import ParamOperator, meta_learning_MAML, ascend_step, descend_step
from utils.tensor_utils import AverageMeterDict, zero_and_update


@TrainFuncs.register('mvrml_dist')
def MVRML_dist(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()

    meta_lr = args.meta_lr

    trajectory, length = args.trajectory, args.length
    operator = ParamOperator()
    world_size = dist.get_world_size()

    if epoch == 0:
        from dataloader.DataSets import CudaDataLoader
        train_data = CudaDataLoader(train_data, id=device, device=device)  # accelerate dataloader
        engine.train_data = train_data
        train_data.next()
        engine.optimizers = torch.optim.Adam(meta_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        meta_optimizers = engine.optimizers
    else:
        train_data = engine.train_data

    if engine.rank == 0:
        print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))
        print('Using noise', args.noise, 'ascend', args.ascend)
    meta_model.train()

    lrs = [args.lr] * 5
    meta_lrs = [0.05] * 5

    # if args.adam:
    #     meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lrs[engine.rank], betas=(0.9, 0.999), weight_decay=5e-4)

    total_iters = len(train_data) * world_size * 30
    for it in range(len(train_data) * world_size):
        # if it % 3 == 0:
        #     if not args.adam:
        #         meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lrs[engine.rank], betas=(0.9, 0.999), weight_decay=5e-4)

        with meta_model.no_sync():
            init_model = copy.deepcopy(meta_model)
            sma = init_model

            for j in range(length):
                meta_train_data, meta_test_data = split_image_and_label(train_data.next(), size=args.batch_size, loo=True)
                cur_iter = len(train_data)*world_size * epoch + j * 2
                update(cur_iter, total_iters, meta_train_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)
                cur_iter += 1
                update(cur_iter, total_iters, meta_test_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)

            interpolate2(init_model, meta_lrs[engine.rank], meta_model, operator, world_size, random=False)

    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data), model=meta_model, meta=False)
    if epoch == args.num_epoch - 1:
        if hasattr(engine, 'train_data'):
            engine.train_data.stop()
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


def proj_oth_direction(a, base_vector):
    return a - torch.dot(a, base_vector) / torch.dot(base_vector, base_vector) * base_vector


import torch.nn.functional as F
def gradient_oth(model, operator:ParamOperator, alpha=1, prev_noise=None):
    grad = operator.extract_params_with_grad(model)[1]
    # prev_grad = grad.clone()
    # torch.distributed.all_reduce(grad, op=torch.distributed.ReduceOp.SUM)

    # other_grad = (grad - prev_grad) / (dist.get_world_size() - 1)
    # grad_sim = F.cosine_similarity(prev_grad, other_grad, dim=0).item()
    # print('grad sim  :', F.cosine_similarity(prev_grad, other_grad, dim=0).item())

    # add gaussian noise
    # new_grad = grad * torch.bernoulli(grad, p=0.1).to(grad.device)

    grads = [param.grad.view(-1) for param in model.parameters() if param.grad is not None]
    sampler = torch.distributions.dirichlet.Dirichlet(torch.ones(dist.get_world_size()) * alpha)
    samples = sampler.sample((len(grads),)).to(grad.device).argmax(1)
    samples = F.one_hot(samples, num_classes=dist.get_world_size())
    rank = dist.get_rank()
    if rank == 0:
        # dist.broadcast(samples,src=0)
        dist.send(samples, dst=1)
        dist.send(samples, dst=2)
    else:
        dist.recv(samples, src=0)
    samples = samples[:, rank]

    new_grads = []
    # new_grad = grad * (torch.randn_like(grad) * (p / (1-p)) + 1)
    for i, g in enumerate(grads):
        p = samples[i]
        new_g = g * p #(torch.randn_like(g) * (p / (1-p)) + 1)
        # print(g.shape, p.shape, samples.shape)
        new_grads.append(new_g)
    new_grad = torch.cat(grads)

    # new_grad = grad / dist.get_world_size()
    # noise = torch.randn_like(prev_grad).to(prev_grad.device) * alpha
    # new_grad = prev_grad + noise
    # if prev_noise is not None:
    #     new_grad -= prev_noise
    # new_grad = prev_grad + other_grad * alpha
    # oth_grad = proj_oth_direction(prev_grad, other_grad)
    # product = torch.dot(oth_grad, other_grad)
    # assert product.abs() < 1e-5, 'what ? {}'.format(product)
    operator.put_grads(model, new_grad)
    return None


def interpolate3(init_model, meta_lr, meta_model, operator, world_size, random=False, sync=True, do_mask=False):
    init_param = operator.extract_params(init_model, split=True)
    target_param = operator.extract_params(meta_model, split=True)

    target_param = torch.cat(target_param)
    old_target_param = target_param.clone()
    torch.distributed.all_reduce(target_param, op=torch.distributed.ReduceOp.SUM)

    # split
    target_param = torch.split((target_param - old_target_param)/ (dist.get_world_size()-1), [p.numel() for p in init_param])
    old_target_param = torch.split(old_target_param, [p.numel() for p in init_param])

    sims = []
    for i_p, t_p, o_t_p in zip(init_param, target_param, old_target_param):
        sim = F.cosine_similarity(t_p - i_p, o_t_p - i_p, dim=0)
        sims.append(sim)
    sims = torch.stack(sims)
    torch.distributed.all_reduce(sims, op=torch.distributed.ReduceOp.SUM)

    sims = sims / world_size
    mask = sims > sims.mean()

    # print(mask.sum())

    idx = 0
    new_params = []
    for i, (p, t_p) in enumerate(zip(init_param, target_param)):
        t_p = t_p * mask[i]
        new_param = p * (1 - meta_lr) + t_p * meta_lr
        new_params.append(new_param)
        idx += p.numel()

    new_param = torch.cat(new_params)
    operator.put_parameters(meta_model, new_param, data=True)


def mask_grad(meta_model, operator, grad):
    new_grad = operator.extract_params_with_grad(meta_model)[1]
    mask = (torch.sign(new_grad) == torch.sign(grad)).float()
    print(mask.sum() / len(mask))
    new_grad = new_grad * mask
    operator.put_grads(meta_model, new_grad)


@TrainFuncs.register('mvrml_dist_adv')
def MVRML_dist(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()

    meta_lr = args.meta_lr

    trajectory, length = args.trajectory, args.length
    operator = ParamOperator()
    world_size = dist.get_world_size()

    if epoch == 0:
        from dataloader.DataSets import CudaDataLoader
        train_data = CudaDataLoader(train_data, id=device, device=device)  # accelerate dataloader
        engine.train_data = train_data
        train_data.next()
        engine.optimizers = torch.optim.Adam(meta_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        meta_optimizers = engine.optimizers
    else:
        train_data = engine.train_data

    if engine.rank == 0:
        print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))
        print('Using noise', args.noise, 'ascend', args.ascend)
    meta_model.train()

    lrs = [args.lr] * 5
    meta_lrs = [0.05] * 5

    def get_intermediate_model(meta_model, init_param, meta_lr):
        new_model = copy.deepcopy(meta_model)
        meta_param = operator.extract_params(meta_model)
        new_param = init_param * (1 - meta_lr) + meta_param * meta_lr
        operator.put_parameters(new_model, new_param, data=True)
        return new_model, (init_param - meta_param).norm().item()

    # if args.adam:
    #     meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lrs[engine.rank], betas=(0.9, 0.999), weight_decay=5e-4)

    total_iters = len(train_data) * world_size * 30
    for it in range(len(train_data) * world_size):
        # if it % 3 == 0:
        #     if not args.adam:
        #         meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lrs[engine.rank], betas=(0.9, 0.999), weight_decay=5e-4)

        noise = None
        with meta_model.no_sync():
            init_model = copy.deepcopy(meta_model)
            sma = init_model
            grads = []
            for j in range(int(length)):
                cur_iter = len(train_data)*world_size * epoch + j * 2

                if args.large_batch:
                    data = train_data.next()
                    update(cur_iter, total_iters, data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)

                meta_train_data, meta_test_data = split_image_and_label(train_data.next(), size=args.batch_size, loo=True)

                # if j == 0:
                #     meta_optimizers.zero_grad()
                #     new_model, param_dist = get_intermediate_model(meta_model, operator.extract_params(init_model), meta_lr)
                #     get_loss_and_acc(new_model(**meta_train_data)).backward()
                #     directions, grad_norm = ascend_step(new_model, rho=0.5, adaptive=True, target_model=meta_model)

                update(cur_iter, total_iters, meta_train_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)
                # if j == 0:
                #     descend_step(meta_model, directions)
                # meta_train_loss = get_loss_and_acc(meta_model(**meta_train_data), running_loss, running_corrects)
                # # zero_and_update(meta_optimizers, meta_train_loss)
                # meta_optimizers.zero_grad()
                # meta_train_loss.backward()
                # # noise = gradient_oth(meta_model, operator, args.unlearn_alpha, noise)
                # grad = operator.extract_params_with_grad(meta_model)[1]
                # meta_optimizers.step()
                # # grads.append(grad_sim)

                # meta_test_loss = get_loss_and_acc(meta_model(**meta_test_data), running_loss, running_corrects)
                update(cur_iter+1, total_iters, meta_test_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)
                # # zero_and_update(meta_optimizers, meta_test_loss)
                # meta_optimizers.zero_grad()
                # meta_test_loss.backward()
                # # mask_grad(meta_model, operator, grad)
                # # noise = gradient_oth(meta_model, operator, args.unlearn_alpha, noise)
                # meta_optimizers.step()

            interpolate2(init_model, meta_lrs[engine.rank], meta_model, operator, world_size, random=False, do_mask=False)

    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data), model=meta_model, meta=False)
    if epoch == args.num_epoch - 1:
        if hasattr(engine, 'train_data'):
            engine.train_data.stop()
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()



@TrainFuncs.register('mvrml_dist_metatest')
def MVRML_dist(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()

    meta_lr = args.meta_lr

    trajectory, length = args.trajectory, args.length
    operator = ParamOperator()
    world_size = dist.get_world_size()

    if epoch == 0:
        from dataloader.DataSets import CudaDataLoader
        train_data = CudaDataLoader(train_data, id=device, device=device)  # accelerate dataloader
        engine.train_data = train_data
        train_data.next()
        engine.optimizers = torch.optim.Adam(meta_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        meta_optimizers = engine.optimizers
    else:
        train_data = engine.train_data

    if engine.rank == 0:
        print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))
        print('Using noise', args.noise, 'ascend', args.ascend)
    meta_model.train()

    lrs = [args.lr] * 5
    meta_lrs = [0.05] * 5
    #
    # if args.adam:
    #     meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lrs[engine.rank], betas=(0.9, 0.999), weight_decay=5e-4)

    total_iters = len(train_data) * world_size * 30
    for it in range(len(train_data) * world_size):
        # if it % 3 == 0:
        #     if not args.adam:
        #         meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lrs[engine.rank], betas=(0.9, 0.999), weight_decay=5e-4)

        noise = None
        with meta_model.no_sync():
            init_model = copy.deepcopy(meta_model)
            sma = init_model
            grads = []
            for j in range(int(length)):
                cur_iter = len(train_data)*world_size * epoch + j * 2

                if args.large_batch:
                    data = train_data.next()
                    update(cur_iter, total_iters, data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)

                meta_train_data, meta_test_data = split_image_and_label(train_data.next(), size=args.batch_size, loo=True)

                update(cur_iter, total_iters, meta_train_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)

                meta_model.module.backbone.store_start = True
                loss1 = get_loss_and_acc(meta_model(**meta_train_data), running_loss, running_corrects)
                meta_model.module.backbone.store_start = False

                loss2 = get_loss_and_acc(meta_model(**meta_test_data), running_loss, running_corrects)
                zero_and_update(meta_optimizers, loss1 + loss2)

                # update(cur_iter+1, total_iters, meta_test_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)

            interpolate2(init_model, meta_lrs[engine.rank], meta_model, operator, world_size, random=False, do_mask=False)

    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data), model=meta_model, meta=False)
    if epoch == args.num_epoch - 1:
        if hasattr(engine, 'train_data'):
            engine.train_data.stop()
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


class Queue:
    def __init__(self, maxsize):
        self.maxsize = maxsize
        self.queue = []

    def put(self, item):
        if len(self.queue) >= self.maxsize:
            self.queue.pop(0)
        self.queue.append(item)

    def get(self):
        return self.queue.pop(0)

    def __len__(self):
        return len(self.queue)


@TrainFuncs.register('mvrml_dist_decoupled')
def MVRML_decoupled(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, running_opt = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()

    trajectory, length = args.trajectory, args.length
    operator = ParamOperator()
    world_size = dist.get_world_size()

    # gradient_sensitivity = args.gradient_sensitivity

    if epoch == 0:
        from dataloader.DataSets import CudaDataLoader
        train_data = CudaDataLoader(train_data, id=device, device=device)  # accelerate dataloader
        engine.train_data = train_data
        train_data.next()
        running_model = copy.deepcopy(meta_model)
        meta_optimizer = torch.optim.Adam(meta_model.parameters(), lr=5e-5, betas=(0.9, 0.999), weight_decay=5e-4)
        running_optimizer = torch.optim.Adam(running_model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=5e-4)

        engine.running_model = running_model #
        engine.running_optimizer = running_optimizer
        engine.meta_optimizer = meta_optimizer
        sensitivity = None
    else:
        train_data = engine.train_data
        running_model = engine.running_model
        running_optimizer = engine.running_optimizer
        meta_optimizer = engine.meta_optimizer
        sensitivity = engine.sensitivity

    meta_model.train()
    running_model.train()
    renew_opt = False

    @torch.no_grad()
    def update_two_model(loss, meta_model, running_model, running_opt, meta_opt, world_size, sensitivity=None):

        running_optimizer.zero_grad()
        meta_optimizer.zero_grad()
        loss.backward()

        # sync gradient
        param, grad = operator.extract_params_with_grad(running_model)

        # torch.distributed.all_reduce(grad, op=torch.distributed.ReduceOp.SUM)
        # grad = grad / 3
        operator.put_grads(meta_model, grad.clone())

        cur_sensitivity = (param * grad).abs()
        if sensitivity is None:
            sensitivity = cur_sensitivity
        else:
            alpha = 0.95
            sensitivity = sensitivity * alpha + cur_sensitivity * (1-alpha)

        # print(sensitivity.min(), sensitivity.max(), sensitivity.mean(), cur_sensitivity.min(), cur_sensitivity.max(), cur_sensitivity.mean())
        scale = ((cur_sensitivity - sensitivity).abs() + 1e-5)/ (sensitivity + 1e-5)
        # scale = 1/scale
        # print(scale.min(), scale.max(), scale.mean())

        # sync weight
        # meta_param = operator.extract_params(meta_model).clone()
        # operator.put_parameters(running_model, meta_param, data=True)

        # update
        running_optimizer.step()
        meta_optimizer.step()
        return sensitivity, scale

    def renew_opts():
        meta_optimizer = torch.optim.Adam(meta_model.parameters(), lr=5e-5, betas=(0.9, 0.999), weight_decay=5e-4)
        running_optimizer = torch.optim.Adam(running_model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=5e-4)
        engine.running_optimizer = running_optimizer
        engine.meta_optimizer = meta_optimizer
        return meta_optimizer, running_optimizer

    def merge_param(alpha=0.9):
        alpha = torch.clamp(torch.tensor(alpha), min=0., max=0.999)
        # alpha = 1 - alpha
        # print(alpha.mean(), alpha.min(), alpha.max())

        param = operator.extract_params(meta_model)
        running_param = operator.extract_params(running_model)
        # torch.distributed.all_reduce(param, op=torch.distributed.ReduceOp.SUM)
        # param = param / world_size
        param = alpha * param + (1 - alpha) * running_param
        operator.put_parameters(running_model, param, data=True)

    cur_it = len(train_data) * epoch
    total_iters = len(train_data) * args.num_epoch

    alpha = 0.13 - (cur_it / total_iters) * 0.06
    for it in range(len(train_data)):
        with meta_model.no_sync():
            for j in range(length):
                # meta_optimizer, running_optimizer = renew_opts()
                meta_train_data, meta_test_data = split_image_and_label(train_data.next(), size=args.batch_size, loo=True)

                meta_train_loss = get_loss_and_acc(running_model(**meta_train_data), running_loss, running_corrects, prefix='L{}'.format(j*2))
                sensitivity, scale = update_two_model(meta_train_loss, meta_model, running_model, running_optimizer, meta_optimizer, world_size, sensitivity)

                running_loss.update_dict({'s_min' : scale.min().item(), 's_max' : scale.max().item(), 's_mean' : scale.mean().item(), 's_std' : scale.std().item()})
                merge_param(alpha)

                meta_test_loss = get_loss_and_acc(running_model(**meta_test_data), running_loss, running_corrects, prefix='L{}'.format(j*2+1))
                sensitivity, scale = update_two_model(meta_test_loss, meta_model, running_model, running_optimizer, meta_optimizer, world_size, sensitivity)

                merge_param(alpha)

    engine.sensitivity = sensitivity
    meta_param = operator.extract_params(meta_model)
    torch.distributed.all_reduce(meta_param, op=torch.distributed.ReduceOp.SUM)
    meta_param = meta_param / world_size
    operator.put_parameters(meta_model, meta_param, data=True)
    # operator.put_parameters(running_model, meta_param.clone(), data=True)

    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data), model=meta_model, meta=False)

    if epoch == args.num_epoch - 1:
        if hasattr(engine, 'train_data'):
            engine.train_data.stop()
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()



@TrainFuncs.register('mvrml_o')
def meta_train_MVRML(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    import math
    assert args.loader == 'meta'
    assert isinstance(train_data, (tuple, list)), 'dataloader for meta_train must be a list of source domains'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = meta_optimizers.param_groups[0]['lr'] / 50
    domains, inner_loops = len(train_data), math.ceil(np.mean([len(train_data[i]) for i in range(len(train_data))]))

    paths, length = 3, 3
    print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, inner_loops, paths, length))

    opt_states = meta_model.opt_states if hasattr(meta_model, 'opt_states') else None

    def get_data(data, i, device, random=False):
        a = list(range(len(data)))
        if random:
            i = np.random.randint(len(data))
        a.pop(i)
        return get_image_and_label(data, a, device), get_image_and_label(data, [i, i], device)

    fast_opts = None
    for it in range(inner_loops):
        fast_models = []
        for i in range(paths):
            fast_model, fast_opts = init_network(meta_model, meta_lr, fast_opts, Adam=True, beta1=0.9, beta2=0.999)
            for _ in range(length):
                meta_train_data, meta_test_data = get_data(train_data, i, device, random=True)
                # a = list(range(len(train_data)))
                # i = np.random.randint(len(train_data))
                # a.pop(i)
                # meta_test_data = get_image_and_label(train_data, [i, i], device)
                zero_and_update(fast_opts, get_loss_and_acc(fast_model.step(**meta_train_data), running_loss, running_corrects))
                zero_and_update(fast_opts, get_loss_and_acc(fast_model.step(**meta_test_data), running_loss, running_corrects))

            fast_models.append(get_parameters(fast_model))
        # take a step towards target-models (fast models)
        update_meta_model(meta_model, fast_models, meta_optimizers, meta_lr=1)
        # avg_meta_model(meta_model, fast_models)
        opt_states = fast_opts.state_dict()

    # re-estimate BN
    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, meta=True, iters=inner_loops // 2, model=meta_model)

    meta_model.opt_states = opt_states

    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()

@TrainFuncs.register('mvrml_p')
def MVRML_paralleled(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader == 'meta'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = 1e-3  # meta_optimizers.param_groups[0]['lr'] / args.meta_lr_weight

    trajectory, length = args.trajectory, args.length
    domains, inner_loops = len(train_data), len(train_data)
    print('Meta lr : {}, loops : {}, trajectory : {}, length : {}'.format(meta_lr, inner_loops, trajectory, length))
    devices = [int(args.gpu) + i for i in range(0, trajectory)]
    # paralleled_devices = devices[:trajectory]
    paralleled_devices = [1, 0, 2]

    # fast_opts = None if not hasattr(meta_model, 'fast_opts') else meta_model.fast_opts
    def get_train_loader():
        return engine.get_loaders()[0][0]

    if not hasattr(engine, 'loaders'):
        # engine.loaders = [iter(CudaDataLoader(get_train_loader(), i, 'cuda:{}'.format(paralleled_devices[i]), queue_size=10)) for i in range(trajectory)]
        # engine.loaders = TupleDataLoader(engine.loaders, id='TutpleLoader', queue_size=10)
        engine.loaders = [(engine.get_loaders()[0][0]) for i in range(trajectory)]
        engine.paralleled_meta_model = ParallelUpdate(meta_model, meta_optimizers, meta_lr, paralleled_devices, trajectory, length)

    for it in range(inner_loops):
        try:
            engine.paralleled_meta_model(engine.loaders)
        except Exception as e:
            print(e)
            # engine.loaders = [iter(CudaDataLoader(engine.get_loaders()[0][0], i, 'cuda:{}'.format(paralleled_devices[i]), queue_size=5)) for i in range(trajectory)]

    AveragedModel(start_epoch=0, device=device).update_bn(engine.loaders[0], epoch, iters=inner_loops // 2, model=meta_model)
    if epoch == args.num_epoch - 1 and hasattr(engine.loaders, 'stop'):
        [l.stop() for l in engine.loaders]
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


@TrainFuncs.register('lookahead')
def MVRML(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = meta_optimizers.param_groups[0]['lr'] / args.meta_lr_weight

    trajectory, length = 1, 7
    meta_lr = 1e-3
    print('Meta lr : {}, loops : {}, path : {}, length : {}'.format(meta_lr, len(train_data), trajectory, length))

    # iters = CudaDataLoader(train_data, id=1, device=device, queue_size=10)
    iters = train_data

    fast_opts = None if not hasattr(meta_model, 'fast_opts') else meta_model.fast_opts
    for it in range(len(train_data) // length + 1):
        fast_models = []
        for i in range(1):
            fast_model, fast_opts = init_network(meta_model, meta_lr, fast_opts, Adam=True, beta1=0.9, beta2=0.999)
            for j in range(length):
                meta_train_data, meta_test_data = split_image_and_label(iters.next(), size=args.batch_size, loo=True)

                zero_and_update(fast_opts, get_loss_and_acc(fast_model.step(**meta_train_data), running_loss, running_corrects))
                zero_and_update(fast_opts, get_loss_and_acc(fast_model.step(**meta_test_data), running_loss, running_corrects))
            fast_models.append(get_parameters(fast_model))
        # print(it)
        update_meta_model(meta_model, fast_models, meta_optimizers, meta_lr=1)
    meta_model.fast_opts = fast_opts
    # re-estimate BN
    # iters.stop()
    AveragedModel(start_epoch=0, device=device).update_bn(train_data, epoch, iters=len(train_data) // 2, model=meta_model)
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


import torch.distributed as dist


def get_KL(meta_out, init_model, data, T):
    with torch.no_grad():
        init_out = init_model(**data)
    kl_loss = F.kl_div(F.log_softmax(meta_out['logits'] / T, dim=1), F.softmax(init_out['logits'] / T, dim=1)) \
              + F.kl_div(F.log_softmax(init_out['logits'] / T, dim=1), F.softmax(meta_out['logits'] / T, dim=1))
    return kl_loss


class MovingAvg(nn.Module):

    def __init__(self, network, sma_start_iter=100, sma_end_iter=9999999, freq=1, lambd=0.9):
        super(MovingAvg, self).__init__()
        self.network = network
        self.network_sma = copy.deepcopy(network)
        self.network_sma.eval()
        self.sma_start_iter = sma_start_iter
        self.sma_end_iter = sma_end_iter
        self.global_iter = 0
        self.sma_count = 0
        self.lambd = lambd
        self.freq = freq

    def forward(self, *args, **kwargs):
        return self.network_sma(*args, **kwargs)

    def change_count(self):
        self.sma_count = (1 - self.lambd) ** self.sma_count / (1 - self.lambd)

    def update_sma(self, network=None, avg=True):
        if network is None:
            network = self.network

        self.global_iter += 1
        if self.global_iter > self.sma_end_iter:
            return False

        if self.global_iter >= self.sma_start_iter:
            if self.global_iter % self.freq == 0:
                self.sma_count += 1
                for (name, param_q), param_k in zip(network.named_parameters(), self.network_sma.parameters()):
                    if avg or self.lambd == 0:
                        param_k.data = (param_k.data * self.sma_count + param_q.data) / (1. + self.sma_count)
                    else:
                        param_k.data = param_k.data * self.lambd + (1 - self.lambd) * param_q.data
                return True
            else:
                return False
        else:
            for param_q, param_k in zip(network.parameters(), self.network_sma.parameters()):
                param_k.data = param_q.data
            return False


# @torch.no_grad()
def ascend_step2(model, rho=2., adaptive=True):
    device = list(model.parameters())[0].device
    grad_norm = torch.norm(
        torch.stack([
            ((torch.abs(p) if adaptive else 1.0) * p.grad).norm(p=2).to(device)
            for p in model.parameters()
            if p.grad is not None
        ]),
        p=2
    )

    scale = rho / (grad_norm + 1e-12)

    params = {}
    directions = []
    for name, p in model.named_parameters():
        if p.grad is None: continue
        e_w = (torch.pow(p, 2) if adaptive else 1.0) * p.grad * scale.to(p)
        # p.add_(e_w)  # climb to the local maximum "w + e(w)"
        # params.append(p + e_w)
        params[name] = p + e_w
        directions.append(e_w)
    return directions, params


# @torch.no_grad()
def descend_step2(model, directions):
    params = {}
    for (name, p), e_w in zip(model.named_parameters(), directions):
        if p.grad is None: continue
        # p.sub_(e_w)  # climb to the local maximum "w + e(w)"
        params[name] = p - e_w
    return params


@TrainFuncs.register('mldg_sam')
def mldg(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader == 'meta'
    device, optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    print('Meta lr : {}, loops : {}'.format(meta_lr, len(train_data)))

    second_order = False
    rho = 2.
    adaptive = True

    meta_model.train()
    for data_list in train_data:
        meta_train_data, meta_test_data = split_image_and_label(to(data_list, device), size=args.batch_size, loo=True)

        with meta_learning_MAML(meta_model) as fast_model:
            opt = torch.optim.SGD(fast_model.parameters(), lr=meta_lr)

            loss = get_loss_and_acc(fast_model(**meta_train_data), running_loss, running_corrects)
            opt.zero_grad()
            loss.backward()
            # directions, params = ascend_step2(fast_model, rho, adaptive)
            # put_parameters(fast_model, params)

            meta_train_loss = get_loss_and_acc(fast_model(**meta_train_data))
            fast_model.meta_step(meta_train_loss, meta_lr, use_second_order=False)
            # params = descend_step2(fast_model, directions)
            # put_parameters(fast_model, params)

            meta_val_loss = get_loss_and_acc(fast_model.step(**meta_test_data), running_loss, running_corrects)

        zero_and_update(optimizers, (meta_val_loss))
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


class IncreasingEnsembleStrategy(MovingAvg):
    def __init__(self, network):
        super().__init__(network, sma_start_iter=20)
        self.current_loss = 100

    def update_sma(self, model, loss):
        super(IncreasingEnsembleStrategy, self).update_sma(model, avg=True)
        # if loss <= self.current_loss:
        #     super(IncreasingEnsembleStrategy, self).update_sma(model, avg=True)
        #     self.current_loss = loss
        #     print('update')


def interpolate(init_model, meta_lr, meta_model, operator, world_size, random=False, rand_interval=0.05):
    init_param = operator.extract_params(init_model)
    target_param = operator.extract_params(meta_model)
    new_param = init_param * (1 - meta_lr) + (target_param) * meta_lr
    torch.distributed.all_reduce(new_param, op=torch.distributed.ReduceOp.SUM)
    operator.put_parameters(meta_model, new_param / world_size, data=True)


def interpolate2(init_model, meta_lr, meta_model, operator, world_size, random=False, sync=True, do_mask=False):
    init_param = operator.extract_params(init_model)
    target_param = operator.extract_params(meta_model)

    if do_mask:
        dir = ((target_param - init_param)> 0).float()
        torch.distributed.all_reduce(dir, op=torch.distributed.ReduceOp.SUM)
        mask = ((dir).abs() > 2).float()
        # mask = 1
        # print(mask.sum().item() / len(mask))

    # sync start weight
    if random:
        torch.distributed.all_reduce(init_param, op=torch.distributed.ReduceOp.SUM)
        init_param = init_param / world_size

    if sync:
        torch.distributed.all_reduce(target_param, op=torch.distributed.ReduceOp.SUM)
        target_param = target_param / world_size

    if do_mask:
        target_param = target_param * mask + init_param * (1 - mask)

    new_param = init_param * (1 - meta_lr) + (target_param) * meta_lr
    operator.put_parameters(meta_model, new_param, data=True)


@torch.no_grad()
def get_pertuerbatio_loss(model, data, running_loss, running_corrects, j):
    for noise_s in (0.01, 0.05, 0.1, 0.2, 0.3):
        noise = noise_perturbate([model], noise_s)
        out = model(**data)
        remove_noise([model], noise)
        loss = get_loss_and_acc(out, running_loss, running_corrects, prefix='L{}-N{}-'.format(j, noise_s) if j > 0 else None)
        # print(noise_s, loss)


def update(current_iter, total_iters, data, model, opt, running_loss, running_corrects, args, sma=None):
    T = 1
    if args.noise > 0:  # and current_iter % 2 == 0:
        # min_noise = 0.05
        # max_noise = 0.2
        # noise_strength = current_iter / total_iters * (max_noise - min_noise) + min_noise
        noise_strength = args.noise # + (current_iter / total_iters * 0.05)
        noise = noise_perturbate([model], noise_strength, affine=args.affine)
        running_corrects.update("noise_strength", noise_strength)

    if args.ascend and current_iter % 2==0:
        out = model(**data)
        loss = get_loss_and_acc(out, running_loss, running_corrects, prefix='L{}-'.format(current_iter) if current_iter > 0 else None)
        opt.zero_grad()
        loss.backward()
        directions = ascend_step(model, rho=1, adaptive=True)

    # get_loss_and_acc(model(**data)).backward()
    # directions = ascend_step(model, rho=args.rho, adaptive=True, bn=True)

    out = model(**data)

    # running_loss.update(out['loss'].item(), n=out['loss'].size(0))
    # get_pertuerbatio_loss(model, data, running_loss, running_corrects, current_iter)

    if args.kl and current_iter % 2 == 0:
        out = model(**data)
        loss = get_KL(out, sma, data, T=1)
        out.update({'kl_loss': {'loss':loss}})

    zero_and_update(opt, get_loss_and_acc(out, running_loss, running_corrects, prefix='L{}-'.format(current_iter) if current_iter > 0 else None))

    # descend_step(model, directions)

    if args.ascend and current_iter % 2 == 0:
        descend_step(model, directions)

    if args.noise > 0:# and current_iter % 2 == 0:
        remove_noise([model], noise, affine=args.affine)


@EvalFuncs.register('mvrml_eval')
def deepall_eval(model, eval_data, lr, epoch, args, engine, mode):
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    device = engine.device

    model.eval()
    train_data = engine.source_train
    AveragedModel(start_epoch=0, device=device).update_bn(engine.source_train, epoch, iters=len(train_data), model=model)

    with torch.no_grad():
        if isinstance(eval_data, (tuple, list)):
            eval_data = eval_data[0]
        for i, data_list in enumerate(eval_data):
            data_list = to(data_list, device)
            outputs = model(**data_list, epoch=epoch, step=len(eval_data) * epoch + i, engine=engine, train_mode='test')
            get_loss_and_acc(outputs, running_loss, running_corrects)

    if args.distributed:
        running_loss.sync()
        running_corrects.sync()

    loss, acc = running_loss.get_average_dicts(), running_corrects.get_average_dicts()
    if 'main' in acc:
        return acc['main'], (loss, acc)
    else:
        return 0, (loss, acc)


@TrainFuncs.register('mvrml_dist_sma')
def MVRML(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader != 'standard'
    device, meta_optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    meta_lr = 0.05
    operator = ParamOperator()
    world_size = dist.get_world_size()

    iters = train_data

    meta_model.train()

    lr = meta_optimizers.param_groups[0]['lr']
    meta_lr = lr / 1e-3 * meta_lr

    # if epoch == 0:
    #     meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=5e-4)
    #     engine.optimizers = meta_optimizers
    #     # sma = IncreasingEnsembleStrategy(meta_model)
    #     # engine.sma = sma
    # else:
    #     meta_optimizers = engine.optimizers
    #     # sma = engine.sma

    for it in range(len(train_data) * world_size):
        if it % world_size == 0:
            meta_optimizers = torch.optim.Adam(meta_model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=5e-4)
        with meta_model.no_sync():
            init_model = copy.deepcopy(meta_model)
            sma = init_model

            get_loss_and_acc(meta_model(**iters.next())).backward()
            directions = ascend_step(meta_model, rho=0.1, adaptive=False)

            for j in range(args.length):
                meta_train_data, meta_test_data = split_image_and_label(iters.next(), size=args.batch_size // world_size, loo=True)
                update(j * 2, meta_train_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)
                update(j * 2 + 1, meta_test_data, meta_model, meta_optimizers, running_loss, running_corrects, args, sma=sma)

            # data = to(iters.next(), device)
            # out = meta_model(**data)
            # loss = get_KL(out, init_model, data, T=1)
            # zero_and_update(meta_optimizers, loss)

            descend_step(meta_model, directions)

            interpolate(init_model, meta_lr, meta_model, operator, world_size)

    AveragedModel(start_epoch=0, device=device).update_bn(iters, epoch, iters=len(train_data), model=meta_model)
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()
