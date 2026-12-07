import torch

from framework.loss_and_acc import get_loss_and_acc
from framework.registry import EvalFuncs, TrainFuncs
from utils.param_utils import meta_learning_MAML, split_image_and_label, zero_and_update, ascend_step, descend_step
from utils.tensor_utils import to, AverageMeterDict, Timer


@TrainFuncs.register('meta')
@TrainFuncs.register('deepall')
def deepall_train(model, train_data, lr, epoch, args, engine, mode):
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    optimizers, device = engine.optimizers, engine.device

    model.train()

    # with Timer(name='train'):
    for i, data_list in enumerate(train_data):
        data_list = to(data_list, device)
        # with model.no_sync():
        if True:
            output_dicts = model(**data_list, epoch=epoch, step=len(train_data) * epoch + i, engine=engine, train_mode='train')
            total_loss = get_loss_and_acc(output_dicts, running_loss, running_corrects)
            if total_loss is not None:
                total_loss.backward()
            # zero_and_update(optimizers, total_loss)
            optimizers.step()
            optimizers.zero_grad()

    if args.distributed:
        running_loss.sync()
        running_corrects.sync()
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


@EvalFuncs.register('meta')
@EvalFuncs.register('deepall')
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

    if args.distributed:
        running_loss.sync()
        running_corrects.sync()

    loss, acc = running_loss.get_average_dicts(), running_corrects.get_average_dicts()
    if 'main' in acc:
        return acc['main'], (loss, acc)
    else:
        return 0, (loss, acc)


@TrainFuncs.register('mldg')
def mldg(meta_model, train_data, meta_lr, epoch, args, engine, mode):
    assert args.loader == 'meta'
    device, optimizers = engine.device, engine.optimizers
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    print('Meta lr : {}, loops : {}'.format(meta_lr, len(train_data)))

    second_order = False

    meta_model.train()
    for data_list in train_data:
        meta_train_data, meta_test_data = split_image_and_label(to(data_list, device), size=args.batch_size, loo=True)

        with meta_learning_MAML(meta_model) as fast_model:
            meta_train_loss = get_loss_and_acc(fast_model.step(**meta_train_data), running_loss, running_corrects)
            fast_model.meta_step(meta_train_loss, meta_lr, use_second_order=second_order)
            meta_val_loss = get_loss_and_acc(fast_model.step(**meta_test_data), running_loss, running_corrects)

        zero_and_update(optimizers, (meta_train_loss + meta_val_loss))
    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


@TrainFuncs.register('sam')
def sam(model, train_data, lr, epoch, args, engine, mode):
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    optimizers, device = engine.optimizers, engine.device

    model.train()
    rho = 2.
    adaptive = True

    for i, data_list in enumerate(train_data):
        data_list = to(data_list, device)
        sam_step(data_list, model, optimizers, running_corrects, running_loss, adaptive, rho)

    return running_loss.get_average_dicts(), running_corrects.get_average_dicts()


def sam_step(data_list, model, optimizers, running_corrects=None, running_loss=None, adaptive=True, rho=2.0):
    loss = get_loss_and_acc(model(**data_list), running_loss, running_corrects)
    optimizers.zero_grad()
    loss.backward()
    directions = ascend_step(model, rho, adaptive)
    loss = get_loss_and_acc(model(**data_list))
    zero_and_update(optimizers, loss)
    descend_step(model, directions)
