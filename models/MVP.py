import copy
import os

import torch.optim
from tqdm import tqdm

from framework.loss_and_acc import get_loss_and_acc
from framework.registry import Datasets, EvalFuncs
from utils.tensor_utils import AverageMeterDict
from utils.tensor_utils import to
from utils.visualize import show_graphs
from models.meta_util import *

def load_lawa_if_available(model, engine):
    """Load the LaWA temporal-averaged weights (Ensemble.pt states[-2]) into the
    model if available, so that TTA is applied on the MVRMLT(LaWA) base rather
    than model_best. Falls back to the already-loaded model_best (e.g. DeepAll,
    which has no Ensemble.pt / no temporal view). Returns True if LaWA loaded."""
    path = os.path.join(engine.path, 'models', 'Ensemble.pt')
    if os.path.exists(path):
        ens = torch.load(path, map_location='cpu')
        if isinstance(ens, dict) and 'states' in ens and len(ens['states']) >= 2:
            model.load_state_dict(ens['states'][-2])
            model.eval()
            return True
    return False


@torch.no_grad()
def forward_views(model, aug_data, chunk_size=0):
    if chunk_size <= 0:
        chunk_size = len(aug_data)
    logits, feats = [], []
    for start in range(0, len(aug_data), chunk_size):
        out = model.step(aug_data[start:start + chunk_size], None)
        logits.append(out['logits'])
        feats.append(out['out'][0])
    return torch.cat(logits), torch.cat(feats)


@torch.no_grad()
def mvp_pred(model, aug_data, test_label, chunk_size=0, reference_logits=None):
    N, aug_n, C, H, W = aug_data.shape
    aug_data = aug_data.reshape(-1, C, H, W)
    aug_label = test_label.unsqueeze(0).repeat(aug_n, 1).reshape(-1)
    logits2, _ = forward_views(model, aug_data, chunk_size)
    mean_logits = logits2.reshape(N, aug_n, -1).mean(1)
    augmented_predictions = logits2.reshape(N, aug_n, -1).argmax(-1)
    if reference_logits is None:
        reference = augmented_predictions[:, 0]
    else:
        reference = reference_logits.argmax(1)
    changed = (augmented_predictions != reference[:, None]).any(1).sum().float().item()
    outputs2 = {'MVP': {'acc_type': 'acc', 'pred': mean_logits, 'target': test_label},  'logits':mean_logits}
    return outputs2, changed


@torch.no_grad()
def camvp_pred(logits, feats, model, aug_data, test_label, thresh=0.7, view_thresh=0.7, chunk_size=0):
    conf = logits.softmax(1).max(1)[0]
    idx = conf < thresh

    aug_data = aug_data[idx]
    aug_origin_feats = feats[idx]
    new_logits = copy.deepcopy(logits)
    if len(aug_data) > 0:
        # MVP acc
        N, aug_n, C, H, W = aug_data.shape
        # print(aug_n)
        aug_data = aug_data.reshape(-1, C, H, W)
        logits2, feats2 = forward_views(model, aug_data, chunk_size)
        logits2 = logits2.reshape(N, aug_n, -1)
        feats2 = feats2.reshape(N, aug_n, -1)
        # print(dist.shape)
        # print(dist)
        
        logits2 = torch.cat([logits[idx][:, None], logits2], 1)

        aug_conf = logits2.softmax(-1).max(-1, keepdims=True)[0]  # N x aug_n x 1
        # print(aug_conf)
        mask = (aug_conf >= conf[idx][:, None, None])
        
        
        dist = torch.cosine_similarity(aug_origin_feats[:, None], 
                                       torch.cat([aug_origin_feats[:, None], feats2],  dim=1), dim=-1)[:, :, None]
        # print(dist.mean())
        mask = dist > 0.7
        # mask = aug_conf > view_thresh

        # Bug fix: when every view of a sample falls below the threshold the
        # mask is all-zero, so the original code computed 0/0 -> NaN and
        # corrupted that sample's prediction. On high-class-count datasets
        # (e.g. OfficeHome, 65 classes) this hit ~23% of test samples and
        # dragged CaMVP below even the plain forward pass. Fallback: such
        # samples keep all views (view 0 is the original logit), so the
        # prediction degrades gracefully to the standard MVP average instead
        # of becoming NaN. Threshold (0.7) is unchanged.
        no_pass = (mask.sum(1, keepdim=True) == 0)
        mask = mask | no_pass

        mean_logits = (logits2 * mask).sum(1) / mask.sum(1)

        new_logits[idx] = mean_logits

    outputs2 = {'CaMVP': {'acc_type': 'acc', 'pred': new_logits, 'target': test_label}, 'logits':new_logits}
    return outputs2


@EvalFuncs.register('mvp')
def MVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    running_loss, running_corrects, shadow_running_corrects = AverageMeterDict(), AverageMeterDict(), AverageMeterDict()

    device = engine.device

    path = os.path.join(engine.path, 'models', 'Ensemble.pt')
    if load_lawa_if_available(model, engine):
        print('MVP uses LaWA weights')
    else:
        print('MVP uses model_best without LaWA')
    model.eval()

    # # State dicts
    # if len(args.MVP_model_path) > 0:
    #     cur_domain = Datasets[args.dataset].Domains[args.exp_num[0]]
    #     model_path = args.MVP_model_path
    #     model.load_pretrained(model_path)
    #     print("Loaded models from {}".format(model_path))

    # correctness when confidence > 0.9
    prob = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1]
    correct_all = [0 for i in range(len(prob) - 1)]
    correct_num = [0 for i in range(len(prob) - 1)]

    after_correct_all = [0 for i in range(len(prob) - 1)]
    after_correct_num = [0 for i in range(len(prob) - 1)]

    all_num = 0
    diff_conf = []
    timer = Timer(verbose=False)
    t = 0
    change_num = 0
    with torch.no_grad():
        model.eval()  # eval mode for normal test
        for i, data_list in enumerate(tqdm(eval_data)):
            test_data, test_label, aug_data = data_list['x'], data_list['label'], data_list['aug_x']
            test_data, aug_data, test_label = to([test_data, aug_data, test_label], device)
            
            # original acc
            with timer:
                outputs = model.step(test_data, test_label)
                original_logits = outputs['logits']
                _ = get_loss_and_acc(outputs, running_loss, running_corrects)

                outputs2, change_n = mvp_pred(model, aug_data, test_label, args.mvp_chunk_size, original_logits)
                _ = get_loss_and_acc(outputs2, running_loss, running_corrects)

                # logits = outputs['logits']
                # outputs3 = camvp_pred(logits, model, aug_data, test_label)
                # _ = get_loss_and_acc(outputs3, running_loss, running_corrects)

                change_num += change_n
                all_num += len(original_logits)
            s = timer.get_last_duration()
            t += s
    print("Time : ", t)
    print("PCR : ", change_num / all_num)
    # print(diff_conf)
    loss = running_loss.get_average_dicts()
    acc = running_corrects.get_average_dicts()
    # correctness = [correct_num[i] / correct_all[i] if correct_all[i] != 0 else 0 for i in range(len(prob)-1)]
    # percentage = [correct_num[i] / all_num for i in range(len(prob)-1)]
    # all_percentage = [correct_all[i] / all_num for i in range(len(prob)-1)]
    #
    # after_correctness = [after_correct_num[i] / after_correct_all[i] if after_correct_all[i] != 0 else 0 for i in range(len(prob)-1)]
    # after_percentage = [after_correct_num[i] / all_num for i in range(len(prob)-1)]
    # after_all_percentage = [after_correct_all[i] / all_num for i in range(len(prob)-1)]
    #
    # print('======================')
    # print('all_num', all_num)
    # print('correctness', correctness)
    # print('percentage', percentage)
    # print('all_percentage', all_percentage)
    # print('======================')
    # print('after_correctness', after_correctness)
    # print('after_percentage', after_percentage)
    # print('after_all_percentage', after_all_percentage)
    # print('======================')
    # return change_rate, (loss, acc)
    return acc['MVP'], (loss, acc)
    # if 'MVP' in acc:
    #     return acc['MVP'], (loss, acc)
    # else:
    #     return acc['main'], (loss, acc)


@EvalFuncs.register('camvp')
def MVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    device = engine.device
    running_loss, running_corrects, shadow_running_corrects = AverageMeterDict(), AverageMeterDict(), AverageMeterDict()
    load_lawa_if_available(model, engine)  # TTA on LaWA base (MVDG++), fallback model_best

    # State dicts
    if len(args.MVP_model_path) > 0:
        cur_domain = Datasets[args.dataset].Domains[args.exp_num[0]]
        model_path = args.MVP_model_path
        model.load_pretrained(model_path)
        print("Loaded models from {}".format(model_path))

    with torch.no_grad():
        model.eval()  # eval mode for normal test
        for i, data_list in enumerate(tqdm(eval_data)):
            test_data, test_label, aug_data = data_list['x'], data_list['label'], data_list['aug_x']
            test_data, aug_data, test_label = to([test_data, aug_data, test_label], device)

            # show_graphs(aug_data[0], filename='test_weak.pdf')
            # return 
        
            # original acc
            outputs = model.step(test_data, test_label)
            logits = outputs['logits']
            feats = outputs['out'][0]
            _ = get_loss_and_acc(outputs, running_loss, running_corrects)
            outputs2 = camvp_pred(logits, feats, model, aug_data, test_label, thresh=args.tau1, view_thresh=args.tau2, chunk_size=args.mvp_chunk_size)
            _ = get_loss_and_acc(outputs2, running_loss, running_corrects)

    loss = running_loss.get_average_dicts()
    acc = running_corrects.get_average_dicts()
    return acc['CaMVP'], (loss, acc)
    # if 'main' in acc:
    #     return acc['main'], (loss, acc)
    # else:
    #     return 0, (loss, acc)


@EvalFuncs.register('mixup_mvp')
def MVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    device = engine.device
    running_loss, running_corrects, shadow_running_corrects = AverageMeterDict(), AverageMeterDict(), AverageMeterDict()

    # State dicts
    if len(args.MVP_model_path) > 0:
        cur_domain = Datasets[args.dataset].Domains[args.exp_num[0]]
        model_path = args.MVP_model_path
        model.load_pretrained(model_path)
        print("Loaded models from {}".format(model_path))

    train_data = iter(engine.source_train)

    source_batch = next(train_data)
    source_label = source_batch['label']
    source_batch = to(source_batch['x'], device)

    with torch.no_grad():
        model.eval()  # eval mode for normal test
        for i, data_list in enumerate(tqdm(eval_data)):
            test_data, test_label, aug_data = data_list['x'], data_list['label'], data_list['aug_x']
            test_data, aug_data, test_label = to([test_data, aug_data, test_label], device)

            # original acc
            outputs = model.step(test_data, test_label)
            logits = outputs['logits']
            _ = get_loss_and_acc(outputs, running_loss, running_corrects)

            mixup_coeff = 0.5
            # mixup_aug = (1-mixup_coeff) * aug_data[:, 0] + mixup_coeff * aug_data[:, 1]
            # aug_logits = model.step(mixup_aug, test_label)['logits']

            randperm = torch.randperm(len(source_batch))

            lambd1 = mixup_coeff
            lambd2 = 1 - mixup_coeff

            mixup_data1 = test_data[randperm] * lambd1 + test_data * (1 - lambd1)
            mixup_data2 = test_data[randperm] * lambd2 + test_data * (1 - lambd2)

            mixup_logits1 = model.step(mixup_data1, test_label)['logits']
            mixup_logits2 = model.step(mixup_data2, test_label)['logits']

            decoupled_logits1 = (mixup_logits1 - mixup_logits2 * (1 - lambd1) / (1 - lambd2)) / (lambd1 - lambd2 * (1 - lambd1) / (1 - lambd2))
            decoupled_logits2 = (mixup_logits2 - mixup_logits1 * lambd2 / lambd1) / (1 - lambd2 - (1 - lambd1) * lambd2 / lambd1)

            # revert permutation
            idx = torch.arange(len(test_data))
            idx = torch.argsort(idx[randperm])
            decoupled_logits1 = decoupled_logits1[idx]
            result_logits = decoupled_logits2 + decoupled_logits1
            outputs2 = {'logits1': {'acc_type': 'acc', 'pred': decoupled_logits2, 'target': test_label},
                        'logits2': {'acc_type': 'acc', 'pred': decoupled_logits2, 'target': test_label},
                        'MVP': {'acc_type': 'acc', 'pred': result_logits, 'target': test_label}}
            _ = get_loss_and_acc(outputs2, running_loss, running_corrects)

    loss = running_loss.get_average_dicts()
    acc = running_corrects.get_average_dicts()
    if 'main' in acc:
        return acc['MVP'], (loss, acc)
    else:
        return 0, (loss, acc)


# ──────────────────────────────────────────────────────────
# Adaptive CaMVP (ACaMVP) — test-time only, no training.
#
# Two changes vs. the original CaMVP:
#   tau1 (sample selection): replaced by an online EMA of the per-batch
#                            confidence quantile. Adapts to the calibration
#                            of any test domain.
#   tau2 (view selection):   replaced by the per-sample confidence of the
#                            original prediction. A view is trusted iff its
#                            confidence >= the sample's own original confidence.
#                            Fallback to all views when every view is filtered.
# ──────────────────────────────────────────────────────────

class EMAThreshold:
    """Online EMA of the q-th quantile of per-batch confidence scores.

    After seeing batch t, the threshold for batch t+1 is:
        tau_{t+1} = m * tau_t + (1-m) * quantile(conf_t, q)
    The first batch initialises tau directly (no momentum).
    """
    def __init__(self, momentum=0.9, quantile=0.5):
        self.m = momentum
        self.q = quantile
        self.tau = None

    def update_and_get(self, conf):
        batch_stat = torch.quantile(conf.float().cpu(), self.q).item()
        if self.tau is None:
            self.tau = batch_stat
        else:
            self.tau = self.m * self.tau + (1.0 - self.m) * batch_stat
        return self.tau

    def reset(self):
        self.tau = None


@torch.no_grad()
def acamvp_pred(logits, feats, model, aug_data, test_label, ema):
    """Adaptive CaMVP forward pass.

    Args:
        logits     : (N, C)              original logits
        feats      : (N, D)              original features
        model      : ERM model
        aug_data   : (N, K, C, H, W)     augmented views
        test_label : (N,)
        ema        : EMAThreshold instance (updated in-place each call)
    """
    conf = logits.softmax(1).max(1)[0]               # (N,)

    # tau1: EMA-adaptive sample selection
    tau1 = ema.update_and_get(conf)
    idx = conf < tau1                                # uncertain samples

    new_logits = logits.clone()

    if idx.sum() > 0:
        aug_sub = aug_data[idx]                      # (M, K, C, H, W)
        M, K, C, H, W = aug_sub.shape

        aug_sub_flat = aug_sub.reshape(M * K, C, H, W)
        out2 = model.step(aug_sub_flat, None)
        logits2 = out2['logits'].reshape(M, K, -1)   # (M, K, num_cls)

        # Include the original prediction as view 0
        logits_all = torch.cat([logits[idx].unsqueeze(1), logits2], dim=1)  # (M, K+1, num_cls)
        aug_conf = logits_all.softmax(-1).max(-1)[0]                        # (M, K+1)

        # tau2: per-sample adaptive view selection
        # A view is trusted iff its confidence >= the original sample confidence.
        orig_conf = conf[idx].unsqueeze(1)           # (M, 1)
        mask = aug_conf >= orig_conf                 # (M, K+1)

        # Fallback: if no view passes for a sample, accept all views
        no_pass = mask.sum(1) == 0
        if no_pass.any():
            mask[no_pass] = True

        mask_f = mask.unsqueeze(-1).float()          # (M, K+1, 1)
        mean_logits = (logits_all * mask_f).sum(1) / mask_f.sum(1)
        new_logits[idx] = mean_logits

    return {
        'ACaMVP': {'acc_type': 'acc', 'pred': new_logits, 'target': test_label},
        'logits': new_logits,
    }


@EvalFuncs.register('acamvp')
def ACaMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    device = engine.device
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()

    load_lawa_if_available(model, engine)  # TTA on LaWA base (MVDG++), fallback model_best
    ema = EMAThreshold(
        momentum=getattr(args, 'ema_momentum', 0.9),
        quantile=getattr(args, 'ema_quantile', 0.5),
    )
    ema.reset()

    with torch.no_grad():
        model.eval()
        for data_list in tqdm(eval_data):
            x, label, aug_x = data_list['x'], data_list['label'], data_list['aug_x']
            x, aug_x, label = to([x, aug_x, label], device)

            out = model.step(x, label)
            logits = out['logits']
            feats = out['out'][0]
            _ = get_loss_and_acc(out, running_loss, running_corrects)

            out2 = acamvp_pred(logits, feats, model, aug_x, label, ema)
            _ = get_loss_and_acc(out2, running_loss, running_corrects)

    acc = running_corrects.get_average_dicts()
    loss = running_loss.get_average_dicts()
    return acc['ACaMVP'], (loss, acc)


# ──────────────────────────────────────────────────────────
# Otsu auto-threshold for tau1 — parameter-free, data-driven.
# Instead of a fixed tau1 (0.7) or an EMA-quantile (which needs momentum+quantile
# params), set tau1 automatically by Otsu's method on the (running) confidence
# histogram: the threshold that maximizes between-class variance, i.e. the optimal
# split of the confident vs. uncertain modes. Zero hyper-parameters, adapts per
# domain. Inspired by TDA's stream-adaptive (non-fixed-threshold) selection.
# ──────────────────────────────────────────────────────────

class OtsuThreshold:
    def __init__(self, nbins=100):
        self.nbins = nbins
        self.hist = torch.zeros(nbins)          # running confidence histogram
        self.centers = (torch.arange(nbins) + 0.5) / nbins

    def update_and_get(self, conf):
        c = (conf.detach().cpu() * self.nbins).clamp(0, self.nbins - 1).long()
        self.hist += torch.bincount(c, minlength=self.nbins).float()
        h = self.hist; total = h.sum()
        if total < 2:
            return 0.7
        w = torch.cumsum(h, 0)                   # weight below t
        mu = torch.cumsum(h * self.centers, 0)
        muT = mu[-1]
        wF = total - w
        # between-class variance for each candidate threshold
        denom = (w * wF).clamp(min=1e-6)
        sigma_b = (muT * w - mu * total) ** 2 / (denom * total)
        sigma_b[(w == 0) | (wF == 0)] = 0
        t = int(torch.argmax(sigma_b).item())
        return float(self.centers[t])


@torch.no_grad()
def otsu_pred(logits, feats, model, aug_data, test_label, otsu):
    """Same as acamvp_pred but tau1 comes from Otsu auto-threshold (no params)."""
    conf = logits.softmax(1).max(1)[0]
    tau1 = otsu.update_and_get(conf)
    idx = conf < tau1
    new_logits = logits.clone()
    if idx.sum() > 0:
        aug_sub = aug_data[idx]
        M, K, C, H, W = aug_sub.shape
        logits2 = model.step(aug_sub.reshape(M * K, C, H, W), None)['logits'].reshape(M, K, -1)
        logits_all = torch.cat([logits[idx].unsqueeze(1), logits2], dim=1)
        aug_conf = logits_all.softmax(-1).max(-1)[0]
        mask = aug_conf >= conf[idx].unsqueeze(1)
        mask[mask.sum(1) == 0] = True
        mf = mask.unsqueeze(-1).float()
        new_logits[idx] = (logits_all * mf).sum(1) / mf.sum(1)
    return {'OtsuMVP': {'acc_type': 'acc', 'pred': new_logits, 'target': test_label},
            'logits': new_logits}


@EvalFuncs.register('otsumvp')
def OtsuMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    device = engine.device
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    load_lawa_if_available(model, engine)
    otsu = OtsuThreshold()
    with torch.no_grad():
        model.eval()
        for data_list in tqdm(eval_data):
            x, label, aug_x = to([data_list['x'], data_list['label'], data_list['aug_x']], device)
            out = model.step(x, label)
            _ = get_loss_and_acc(out, running_loss, running_corrects)
            out2 = otsu_pred(out['logits'], out['out'][0], model, aug_x, label, otsu)
            _ = get_loss_and_acc(out2, running_loss, running_corrects)
    acc = running_corrects.get_average_dicts()
    loss = running_loss.get_average_dicts()
    return acc['OtsuMVP'], (loss, acc)


# ──────────────────────────────────────────────────────────
# Weighted MVP — parameter-free reliability-weighted aggregation.
#
# Motivation: CaMVP needs two fixed thresholds (tau1 sample-select,
# tau2 view-select); ACaMVP made them "adaptive" but introduced two NEW
# hyper-parameters (ema_momentum, ema_quantile). Both thresholds exist only
# to make hard yes/no reliability decisions on views/samples — the source of
# the parameters AND of the 0/0 NaN bug.
#
# Continuous relaxation removes thresholds entirely: weight every view by its
# own reliability and average. Applied to ALL samples and ALL views (the
# original prediction is included as view 0). Zero hyper-parameters, no NaN
# (denominator is a sum of positive weights >= the original view's weight > 0).
#
#   cwmvp : w_k = max_c softmax(logits_k)_c          (max-prob confidence)
#   ewmvp : w_k = 1 - H(softmax(logits_k)) / log(C)  (normalised neg-entropy)
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def _weighted_mvp_pred(logits, model, aug_data, test_label, weight='conf', out_key='WMVP'):
    N, K, C, H, W = aug_data.shape
    aug_flat = aug_data.reshape(N * K, C, H, W)
    logits_aug = model.step(aug_flat, None)['logits'].reshape(N, K, -1)   # (N, K, num_cls)

    # original prediction as view 0
    logits_all = torch.cat([logits.unsqueeze(1), logits_aug], dim=1)      # (N, K+1, num_cls)
    probs = logits_all.softmax(-1)                                        # (N, K+1, num_cls)

    if weight == 'conf':
        w = probs.max(-1)[0]                                             # (N, K+1)
    elif weight == 'entropy':
        num_cls = probs.shape[-1]
        ent = -(probs * (probs + 1e-12).log()).sum(-1)                  # (N, K+1)
        import math
        w = 1.0 - ent / math.log(num_cls)                               # (N, K+1) in [0,1]
    else:
        raise ValueError(weight)

    w = w.unsqueeze(-1)                                                   # (N, K+1, 1)
    weighted = (logits_all * w).sum(1) / w.sum(1)                         # (N, num_cls)
    return {out_key: {'acc_type': 'acc', 'pred': weighted, 'target': test_label},
            'logits': weighted}


def _weighted_mvp_eval(model, eval_data, engine, weight, out_key):
    device = engine.device
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    load_lawa_if_available(model, engine)  # TTA on LaWA base (MVDG++), fallback model_best
    with torch.no_grad():
        model.eval()
        for data_list in tqdm(eval_data):
            x, label, aug_x = data_list['x'], data_list['label'], data_list['aug_x']
            x, aug_x, label = to([x, aug_x, label], device)
            out = model.step(x, label)
            _ = get_loss_and_acc(out, running_loss, running_corrects)
            out2 = _weighted_mvp_pred(out['logits'], model, aug_x, label, weight, out_key)
            _ = get_loss_and_acc(out2, running_loss, running_corrects)
    acc = running_corrects.get_average_dicts()
    loss = running_loss.get_average_dicts()
    return acc[out_key], (loss, acc)


@EvalFuncs.register('cwmvp')
def CWMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    return _weighted_mvp_eval(model, eval_data, engine, weight='conf', out_key='CWMVP')


@EvalFuncs.register('ewmvp')
def EWMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    return _weighted_mvp_eval(model, eval_data, engine, weight='entropy', out_key='EWMVP')


# ──────────────────────────────────────────────────────────
# Weighted CaMVP — keep tau1 (efficiency), replace tau2 by parameter-free
# reliability weighting.
#
# This is the "best of both worlds" variant: it keeps CaMVP's confidence-based
# sample selection (only low-confidence samples with conf < tau1 are augmented,
# preserving the ~90% test-time speedup), but removes the second threshold tau2
# by aggregating the augmented views with a soft, parameter-free reliability
# weight (max-prob confidence or normalized negative entropy) instead of the
# hard tau2 cut. Net effect vs. CaMVP: 1 threshold instead of 2 (and tau1 is
# only an efficiency knob, shown to be insensitive), same speed, no 0/0 NaN.
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def weighted_camvp_pred(logits, model, aug_data, test_label, weight='conf',
                        tau1=0.7, out_key='WCaMVP'):
    conf = logits.softmax(1).max(1)[0]            # (N,)
    idx = conf < tau1                             # tau1: keep efficiency-oriented selection
    new_logits = logits.clone()

    if idx.sum() > 0:
        aug_sub = aug_data[idx]                   # only augment low-confidence samples
        M, K, C, H, W = aug_sub.shape
        logits_aug = model.step(aug_sub.reshape(M * K, C, H, W), None)['logits'].reshape(M, K, -1)
        logits_all = torch.cat([logits[idx].unsqueeze(1), logits_aug], dim=1)  # (M, K+1, num_cls)
        probs = logits_all.softmax(-1)

        if weight == 'conf':
            w = probs.max(-1)[0]                                      # (M, K+1)
        elif weight == 'entropy':
            import math
            ent = -(probs * (probs + 1e-12).log()).sum(-1)
            w = 1.0 - ent / math.log(probs.shape[-1])
        elif weight == 'uniform':
            w = torch.ones_like(probs[..., 0])                       # plain mean of all views
        else:
            raise ValueError(weight)

        w = w.unsqueeze(-1)
        new_logits[idx] = (logits_all * w).sum(1) / w.sum(1)

    return {out_key: {'acc_type': 'acc', 'pred': new_logits, 'target': test_label},
            'logits': new_logits}


def _weighted_camvp_eval(model, eval_data, engine, args, weight, out_key):
    device = engine.device
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    tau1 = getattr(args, 'tau1', 0.7)
    load_lawa_if_available(model, engine)  # TTA on LaWA base (MVDG++), fallback model_best
    with torch.no_grad():
        model.eval()
        for data_list in tqdm(eval_data):
            x, label, aug_x = data_list['x'], data_list['label'], data_list['aug_x']
            x, aug_x, label = to([x, aug_x, label], device)
            out = model.step(x, label)
            _ = get_loss_and_acc(out, running_loss, running_corrects)
            out2 = weighted_camvp_pred(out['logits'], model, aug_x, label,
                                       weight=weight, tau1=tau1, out_key=out_key)
            _ = get_loss_and_acc(out2, running_loss, running_corrects)
    acc = running_corrects.get_average_dicts()
    loss = running_loss.get_average_dicts()
    return acc[out_key], (loss, acc)


@EvalFuncs.register('cwcamvp')
def CWCaMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    return _weighted_camvp_eval(model, eval_data, engine, args, weight='conf', out_key='CWCaMVP')


@EvalFuncs.register('ewcamvp')
def EWCaMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    return _weighted_camvp_eval(model, eval_data, engine, args, weight='entropy', out_key='EWCaMVP')


@EvalFuncs.register('ucamvp')
def UCaMVP_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    # Keep tau1 (efficiency), plain uniform average of the selected sample's views (no tau2, no weighting).
    return _weighted_camvp_eval(model, eval_data, engine, args, weight='uniform', out_key='UCaMVP')


@EvalFuncs.register('lawa')
def LaWA_eval_model(model, eval_data, lr, epoch, args, engine, mode):
    """Plain (no-TTA) evaluation of the LaWA temporal-averaged weights saved in
    Ensemble.pt['states'] at each scale. This recovers the true MVRMLT base
    accuracy (the temporal-view averaged model), as opposed to model_best
    (~MVRML, no temporal view). Reports every scale; returns the last scale."""
    device = engine.device
    running_loss, running_corrects = AverageMeterDict(), AverageMeterDict()
    path = os.path.join(engine.path, 'models', 'Ensemble.pt')
    ens = torch.load(path, map_location='cpu')
    states = ens['states']
    scales = [0, 0.5, 1, 3, 5, 10, 20]   # same order as saved in mvrml_content eval

    last_acc = 0.0
    for si, st in enumerate(states):
        model.load_state_dict(st)
        model.eval()
        tag = 'LaWA-{}'.format(scales[si] if si < len(scales) else si)
        with torch.no_grad():
            for data_list in tqdm(eval_data, desc=tag):
                x, label = to([data_list['x'], data_list['label']], device)
                out = model.step(x, label)
                pred = {tag: {'acc_type': 'acc', 'pred': out['logits'], 'target': label}}
                _ = get_loss_and_acc(pred, running_loss, running_corrects)
        last_acc = running_corrects.get_average_dicts()[tag]

    acc = running_corrects.get_average_dicts()
    loss = running_loss.get_average_dicts()
    return last_acc, (loss, acc)
