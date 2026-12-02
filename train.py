# -*- coding: utf-8 -*-
import os, sys, json
sys.path.append(r'/HOME/scw7164/run/cc/SSRS-main/FTransUNet/model')
from skimage import io
import math
import numpy as np
from glob import glob
from tqdm.auto import tqdm 
from sklearn.metrics import confusion_matrix
import random
import time
import itertools
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torch.optim as optim
import torch.optim.lr_scheduler
import torch.nn.init
from collections import deque
from torch.autograd import Variable
from IPython.display import clear_output
try:
    from urllib.request import URLopener
except ImportError:
    from urllib import URLopener

from utils_isprs import ISPRSConfig, ISPRSModule, CrossEntropy2d, accuracy, convert_to_color
import csv
from utils_isprs import metrics as isprs_metrics
from pynvml import *
nvmlInit()
dev_idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
handle = nvmlDeviceGetHandleByIndex(dev_idx)
print("Device :", nvmlDeviceGetName(handle))


from S3AMF_Seg import S3AMF_Seg, LoRALinear, LoRAConv1x1


# ---------------- argparse & helpers ----------------
import argparse

def parse_int_tuple(s: str):
    if isinstance(s, (tuple, list)):
        return tuple(int(x) for x in s)
    return tuple(int(x.strip()) for x in str(s).split(','))

torch.backends.cudnn.benchmark = True

parser = argparse.ArgumentParser()

parser.add_argument("--config", default="sam2_hiera_t", type=str, help="Hydra config name (no .yaml)")
parser.add_argument("--hiera_path", required=True, type=str, help="Path to sam2_hiera_tiny.pt")
parser.add_argument("--use_lora", action="store_true", help="启用 LoRA on qkv")
parser.add_argument("--lora_rank", type=int, default=12)
parser.add_argument("--lora_alpha", type=int, default=24)
parser.add_argument("--lora_dropout", type=float, default=0.0)
parser.add_argument("--lora_lr_scale", type=float, default=3.0, help="LoRA 学习率倍率")
parser.add_argument("--fusion", type=str, default="scene",
                    choices=["ragate","corrmoe","attn_dp","bilevel","scene"],
                    help="多模态融合策略")

parser.add_argument("--num_classes", type=int, default=6)
parser.add_argument("--pair_mode", type=str, choices=["dsm", "sar"], default="dsm")
parser.add_argument("--sar_in_ch", type=int, default=1)
parser.add_argument("--adapter_r_pre", type=str, default="16,16,32,32")
parser.add_argument("--adapter_r_post", type=str, default="16,16,32,32")
parser.add_argument("--fpn_dim", type=int, default=256)
parser.add_argument("--no_side3", dest="use_side3", action="store_false")
parser.set_defaults(use_side3=True)

parser.add_argument("--data_path",default="/HOME/scw7164/run/Vaihingen/", type=str)
parser.add_argument("--sample_hw", type=str, default="512,512")
parser.add_argument("--window_size", type=str, default="512,512")
parser.add_argument("--stride", type=int, default=256)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--dataset", type=str, choices=["Potsdam", "Vaihingen"], default="Vaihingen")
parser.add_argument("--show_tqdm", action="store_true")

parser.add_argument("--base_lr", type=float, default=2e-4)
parser.add_argument("--trunk_lr_scale", type=float, default=0.2)

parser.add_argument("--weight_decay", type=float, default=5e-3)

parser.add_argument("--save_dir", type=str, default='./')
parser.add_argument("--miou_save",type=float, default=85)


parser.add_argument("--val_tta", action="store_true", help="验证时启用TTA(多尺度+翻转)")
parser.add_argument("--no_val_tta", dest="val_tta", action="store_false")
parser.set_defaults(val_tta=True)

args, unknown = parser.parse_known_args()

args.adapter_r_pre  = parse_int_tuple(args.adapter_r_pre)
args.adapter_r_post = parse_int_tuple(args.adapter_r_post)
args.sample_hw      = parse_int_tuple(args.sample_hw)
args.window_size    = parse_int_tuple(args.window_size)

print("\n===================== [Config / Arguments Dump] =====================")
for k, v in sorted(vars(args).items()):
    print(f"{k:25s}: {v}")
if unknown:
    print(f"(ignored unknown args)      : {unknown}")
print("=====================================================================\n")

sys.path.append('/HOME/scw7164/run/cc/SAM2-UNet-main')

from torch.amp import autocast, GradScaler 
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = GradScaler('cuda', enabled=(amp_dtype == torch.float16))

def set_seed(seed=42):
    import random, numpy as np, torch
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); 
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

class ModelEMA:
    def __init__(self, model: nn.Module, decay=0.999):
        self.decay = decay
        self.shadow = {}      # name -> tensor (same as in state_dict)
        self.collected = {}   # backup of current weights during apply_shadow
        self._init_from_model(model)

    @torch.no_grad()
    def _init_from_model(self, model: nn.Module):
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def refresh(self, model: nn.Module):
        """Hard reset: make shadow = current model (use once形状稳定后)."""
        self._init_from_model(model)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        # 如果新出现的 key 或形状变化，直接用当前值重建该项，避免形状不匹配
        for k, v in msd.items():
            if k not in self.shadow or self.shadow[k].shape != v.shape:
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module):
        """Swap to EMA weights (only same-shape keys)."""
        self.collected = {}
        msd = model.state_dict()
        for k, v in msd.items():
            if k in self.shadow and self.shadow[k].shape == v.shape:
                self.collected[k] = v.detach().clone()
                v.copy_(self.shadow[k])
        model.load_state_dict(msd, strict=False)  #

    @torch.no_grad()
    def restore(self, model: nn.Module):
        """Swap back original weights."""
        if not self.collected:
            return
        msd = model.state_dict()
        for k, v in self.collected.items():
            if k in msd and msd[k].shape == v.shape:
                msd[k].copy_(v)
        model.load_state_dict(msd, strict=False)
        self.collected = {}

class TTAModel(nn.Module):
    def __init__(self, model: nn.Module, scales=(0.75, 1.0, 1.25), flips=(None, 'h', 'v')):
        super().__init__()
        self.model = model
        self.scales = scales
        self.flips = flips

    @torch.no_grad()
    def forward(self, img: torch.Tensor, other: torch.Tensor):
        H, W = img.shape[-2:]
        main_sum, aux_sum, n = None, None, 0
        for s in self.scales:
            if s != 1.0:
                img_s = F.interpolate(img, scale_factor=s, mode='bilinear', align_corners=False)
                oth_s = F.interpolate(other, scale_factor=s, mode='bilinear', align_corners=False)
            else:
                img_s, oth_s = img, other
            for f in self.flips:
                if f == 'h':
                    img_sf, oth_sf = torch.flip(img_s, dims=[-1]), torch.flip(oth_s, dims=[-1])
                elif f == 'v':
                    img_sf, oth_sf = torch.flip(img_s, dims=[-2]), torch.flip(oth_s, dims=[-2])
                else:
                    img_sf, oth_sf = img_s, oth_s

                out = self.model(img_sf, oth_sf)
                if isinstance(out, (list, tuple)):
                    out_main = out[0]
                    out_aux1 = out[1] if len(out) > 1 else None
                else:
                    out_main, out_aux1 = out, None

                # 反翻转
                if f == 'h':
                    out_main = torch.flip(out_main, dims=[-1])
                    if out_aux1 is not None:
                        out_aux1 = torch.flip(out_aux1, dims=[-1])
                elif f == 'v':
                    out_main = torch.flip(out_main, dims=[-2])
                    if out_aux1 is not None:
                        out_aux1 = torch.flip(out_aux1, dims=[-2])

                # 回到原尺寸
                if s != 1.0:
                    out_main = F.interpolate(out_main, size=(H, W), mode='bilinear', align_corners=False)
                    if out_aux1 is not None:
                        out_aux1 = F.interpolate(out_aux1, size=(H, W), mode='bilinear', align_corners=False)

                main_sum = out_main if main_sum is None else (main_sum + out_main)
                if out_aux1 is not None:
                    aux_sum = out_aux1 if aux_sum is None else (aux_sum + out_aux1)
                n += 1
        main_avg = main_sum / max(1, n)
        aux_avg = aux_sum / max(1, n) if aux_sum is not None else main_avg
        return (main_avg, aux_avg)

# ===================== 模型 =====================
net = S3AMF_Seg(
    checkpoint_path=args.hiera_path,
    config_name=args.config,
    num_classes=args.num_classes,
    pair_mode=args.pair_mode,            # 'dsm'
    sar_in_ch=args.sar_in_ch,
    adapter_r_pre=tuple(args.adapter_r_pre),
    adapter_r_post=tuple(args.adapter_r_post),
    use_side3=args.use_side3,
    fpn_dim=args.fpn_dim,
    sample_hw=tuple(args.sample_hw),
    norm2d_kind='gn',
    lora_rank_qkv=args.lora_rank,
    lora_alpha=args.lora_alpha,
    lora_dropout=args.lora_dropout,
    fusion_strategy=args.fusion
).cuda()

net.apply_finetune_mode("adapter_ln")

with torch.no_grad():
    B, H, W = 1, args.sample_hw[0], args.sample_hw[1]
    rgb = torch.zeros(B, 3, H, W, device='cuda')
    if args.pair_mode == 'dsm':
        other = torch.zeros(B, 3, H, W, device='cuda')   # DSM 3通道
    else:
        other = torch.zeros(B, args.sar_in_ch, H, W, device='cuda')
    _ = net(rgb, other)

# LoRA/Adapter 
n_lora = sum(1 for _, m in net.backbone.trunk.named_modules() if isinstance(m, (LoRALinear, LoRAConv1x1)))
print(f"[CHK] injected LoRA modules in trunk: {n_lora}")

n_adapter = 0
for n, p in net.named_parameters():
    if p.requires_grad and any(k in n.lower() for k in ["adp_pre","adp_post","shared_up","down","scale","pw","pyr","dw","attn","se"]):
        n_adapter += p.numel()
print(f"[CHK] trainable Adapter params: {n_adapter}")

params = sum(p.nelement() for _, p in net.named_parameters())
print("Params:", params)

# ===================== 数据集 =====================
SHOW_TQDM = bool(args.show_tqdm)

cfg = ISPRSConfig(
    folder=args.data_path,
    dataset=args.dataset,
    window_size=args.window_size,
    stride=args.stride,
    in_channels=3,
    batch_size=args.batch_size,
    img_mode="irrg",   
    cache=True,
)
mod = ISPRSModule(cfg)

print("training : ", cfg.train_ids)
print("testing  : ", cfg.test_ids)
print("BATCH_SIZE:", cfg.batch_size)
print("Stride Size:", cfg.stride)

train_loader = mod.get_train_loader(shuffle=True, num_workers=2, pin_memory=True)

param_groups = net.get_param_groups(
    base_lr=args.base_lr,
    wd=args.weight_decay,
    trunk_lr_scale=args.trunk_lr_scale,
    lora_lr_scale=args.lora_lr_scale
)
optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))

for i, g in enumerate(optimizer.param_groups):
    name = g.get("name", f"group_{i}")
    print(f"[OPT-GRP] {name} | lr={g['lr']:.3e} | wd={g['weight_decay']}")

ema = ModelEMA(net, decay=0.999)

@torch.no_grad()
def test(model, test_ids, all=False, stride=None, batch_size=None, window_size_arg=None, use_tta=True):
    fuse = lambda outs: torch.softmax(outs[0], dim=1) + 0.4*torch.softmax(outs[1], dim=1)
    if window_size_arg is None:
        window_size_arg = cfg.window_size

    if stride is None:
        stride_eval = int(window_size_arg[0]//2)
    else:
        stride_eval = int(stride)

    run_model = model
    if use_tta:
        run_model = TTAModel(model, scales=(0.75, 1.0, 1.25), flips=(None, 'h', 'v'))
        run_model.eval()

    return mod.sliding_evaluate(
        run_model, cfg.test_ids,
        all_return=all,
        stride=stride_eval,
        window_size=window_size_arg,
        fuse_fn=fuse,
        use_eroded=True,
        show_tqdm=SHOW_TQDM,
    )


# ===================== Dice=====================
# ==== 
def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps=1e-6, C_active=5):

    probs = torch.softmax(logits, dim=1)[:, :C_active]     
    B, C, H, W = probs.shape
    with torch.no_grad():
        onehot = torch.zeros(B, C, H, W, device=logits.device, dtype=probs.dtype)
        tgt_clip = targets.clamp_max(C_active-1)
        onehot.scatter_(1, tgt_clip.unsqueeze(1), 1.0)
        onehot *= (targets.unsqueeze(1) < C_active).float()
    inter = (probs * onehot).sum(dim=(0,2,3))
    union = probs.sum(dim=(0,2,3)) + onehot.sum(dim=(0,2,3))
    dice = (2*inter + eps) / (union + eps)
    return 1.0 - dice.mean()

def lovasz_softmax_loss_placeholder(*args, **kwargs):
    return 0.0

# ===================== 训练 =====================

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _save_plot(xs, ys, title: str, ylabel: str, path: str, label: str):
    fig = plt.figure()
    plt.plot(xs, ys, ".-", label=label)
    plt.xlabel("epoch"); plt.ylabel(ylabel); plt.title(title)
    plt.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


WEIGHTS = torch.tensor([1.0, 1.0, 1.3, 1.0, 2.5, 1.0], dtype=torch.float32)

def train(model, optimizer, epochs, scheduler=None, weights=None, save_epoch=1):
    if weights is None:
        weights = torch.ones(args.num_classes, dtype=torch.float32, device='cuda')
    else:
        weights = torch.as_tensor(weights, dtype=torch.float32, device='cuda')

    losses = deque(maxlen=1000)
    mean_losses = deque(maxlen=1000)
    global_step = 0
    best_miou = -1.0
    best_acc  = -1.0    

    hist_epochs, hist_tr_loss, hist_va_miou6, hist_va_miou5 = [], [], [], []

    steps_per_epoch = len(train_loader)
    total_steps = epochs * max(1, steps_per_epoch)
    warmup_steps = min(7500, int(0.10 * total_steps))
    cooldown_steps = int(0.05 * total_steps)
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        body = total_steps - warmup_steps - cooldown_steps
        if step < warmup_steps + max(1, body):
            t = (step - warmup_steps) / max(1, body)
            return 0.5 * (1.0 + math.cos(math.pi * t))
        t = (step - (total_steps - cooldown_steps)) / max(1, cooldown_steps)
        return max(0.0, 1.0 - t)
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1)

    _ensure_dir(args.save_dir)
    csv_path = os.path.join(args.save_dir, "train_log.csv")
    if not os.path.exists(csv_path):
        cls_names = [c.replace(' ', '_').replace('.', '').replace('/', '_') for c in cfg.labels]
        header = [
            "epoch", "train_loss", "val_total_acc", "kappa",
            "mean_f1_5", "mean_f1_6", "val_mIoU5", "val_mIoU6", "lr"
        ]
        header += [f"acc_{n}" for n in cls_names]
        header += [f"f1_{n}" for n in cls_names]
        header += [f"iou_{n}" for n in cls_names]
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(header)

    for e in range(1, epochs + 1):

        prog = min(1.0, e / 5.0)
        for m in model.modules():
            if hasattr(m, "set_gate_warmup"):
                m.set_gate_warmup(prog)

        model.train()

        epoch_loss_sum = 0.0
        epoch_iters = 0

        for batch_idx, (data_img, dsm, target) in enumerate(train_loader):
            data_img = data_img.to('cuda', non_blocking=True)
            dsm      = dsm.to('cuda', non_blocking=True)
            target   = target.to('cuda', non_blocking=True)

            # DSM repeat 到 3 通道
            dsm = dsm.unsqueeze(1).repeat(1, 3, 1, 1)

            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=amp_dtype):
                out_main, out_aux1, _ = model(data_img, dsm)
                ce = CrossEntropy2d(out_main, target, weight=weights) \
                    + 0.4 * CrossEntropy2d(out_aux1, target, weight=weights)
                dl = dice_loss(out_main, target, C_active=5) * 0.5
                loss = ce + dl

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            scaler.step(optimizer)
            scaler.update()
            sched.step()

            ema.update(model)

            cur_loss = float(loss.item())
            epoch_loss_sum += cur_loss
            epoch_iters += 1

            losses.append(cur_loss)
            _tail = list(losses)[-100:] if len(losses) >= 1 else [cur_loss]
            mean_losses.append(float(np.mean(_tail)))

            if global_step % 200 == 0:
                with torch.no_grad():
                    prob = torch.softmax(out_main, dim=1) + 0.4 * torch.softmax(out_aux1, dim=1)
                    pred = prob.argmax(dim=1)
                    acc_print = accuracy(pred.detach().cpu().numpy()[0], target.detach().cpu().numpy()[0])
                clear_output()
                print('Train (epoch {}/{}) [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tAccuracy: {}'.format(
                    e, epochs, batch_idx, len(train_loader), 100.*batch_idx/len(train_loader), cur_loss, acc_print))

            global_step += 1
            del data_img, dsm, target, out_main, out_aux1, loss


        train_epoch_loss = epoch_loss_sum / max(1, epoch_iters)

        if e == 1:
            ema.refresh(model)  # 首次验证前，对齐形状，根治大小不匹配


        ema.apply_shadow(model)
        model.eval()
        with torch.no_grad():
            with autocast('cuda', dtype=amp_dtype):
                va_acc, va_preds, va_gts = test(model, cfg.test_ids, all=True)

        ema.restore(model)
        model.train()


        pred_flat = np.concatenate([p.ravel() for p in va_preds])
        gt_flat   = np.concatenate([g.ravel() for g in va_gts])

        cm = confusion_matrix(gt_flat, pred_flat, labels=range(args.num_classes))
        print("Confusion matrix :\n", cm)
        total = cm.sum()
        print(f"{total} pixels processed")

        oa = np.trace(cm) / float(total)
        print("Total accuracy : {:.2f}".format(oa * 100.0))
        print("-------------------------------------------------------")

        row_sum = np.clip(cm.sum(axis=1), 1, None)
        acc_arr = np.diag(cm) / row_sum
        for name, val in zip(cfg.labels, acc_arr):
            print(f"{name}: {val:.4f}")
        print("------------------------------------------------------")

        print("F1Score :")
        col_sum = np.clip(cm.sum(axis=0), 1, None)
        f1_arr = np.zeros(args.num_classes, dtype=np.float64)
        for i in range(args.num_classes):
            denom = cm[i, :].sum() + cm[:, i].sum()
            f1_arr[i] = (2.0 * cm[i, i] / denom) if denom > 0 else np.nan
        for name, val in zip(cfg.labels, f1_arr):
            print(f"{name}: {val:.4f}")
        print("mean F1Score: {:.4f}".format(float(np.nanmean(f1_arr[:5]))))
        print("------------------------------------------------------")

        pa = oa
        pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / float(total * total)
        kappa = (pa - pe) / (1 - pe + 1e-12)
        print("Kappa: {:.4f}".format(kappa))
        print("------------------------------------------------------")

        IoU = np.diag(cm) / np.clip(cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm), 1, None)
        print(IoU)
        miou5 = float(np.nanmean(IoU[:5]))
        miou6 = float(np.nanmean(IoU[:6]))
        print("MIoU5: {:.4f}".format(miou5))
        print("------------------------------------------------------")
        print("miou6:{:.4f}".format(miou6))
        print("------------------------------------------------------")

        acc2, Acc_arr, F1_arr, kappa2, IoU_arr, _miou5, _miou6 = isprs_metrics(pred_flat, gt_flat, cfg.labels)
        print(f"[Epoch {e}] TrainLoss: {train_epoch_loss:.6f} | Val Acc: {va_acc:.2f}")

        hist_epochs.append(e)
        hist_tr_loss.append(train_epoch_loss)
        hist_va_miou6.append(miou6)
        hist_va_miou5.append(miou5)

        csv_path = os.path.join(args.save_dir, "train_log.csv")
        with open(csv_path, "a", newline="") as f:
            row = [
                e,
                f"{train_epoch_loss:.6f}",
                f"{acc2:.2f}",
                f"{kappa2:.4f}",
                f"{float(np.nanmean(F1_arr[:5])):.4f}",
                f"{float(np.nanmean(F1_arr[:6])):.4f}",
                f"{miou5:.4f}",
                f"{miou6:.4f}",
                optimizer.param_groups[0]['lr']
            ]
            row += [f"{v:.4f}" for v in Acc_arr.tolist()]
            row += [f"{v:.4f}" for v in F1_arr.tolist()]
            row += [f"{v:.4f}" for v in IoU_arr.tolist()]
            csv.writer(f).writerow(row)

        MIoU_THRESH = args.miou_save
        os.makedirs(args.save_dir, exist_ok=True)

        if (e == 1) or (miou5 > best_miou + 1e-6):
            best_miou = float(miou5)
            best_path = os.path.join(args.save_dir, "best.pth")
            ema.apply_shadow(model)
            torch.save(model.state_dict(), best_path)
            ema.restore(model)
            print(f"[Saved Best by MIoU5] {best_path}  (MIoU5={best_miou*100:.2f}%, Acc={va_acc:.2f}%)")

        if miou5 * 100.0 >= MIoU_THRESH:
            over_path = os.path.join(
                args.save_dir,
                f"over{MIoU_THRESH:.0f}_ep{e}_miou5_{miou5*100:.2f}_acc{va_acc:.2f}.pth"
            )
            ema.apply_shadow(model)
            torch.save(model.state_dict(), over_path)
            ema.restore(model)
            print(f"[Saved ≥{MIoU_THRESH:.0f}% by MIoU5] {over_path}")

        _save_plot(hist_epochs, hist_tr_loss,  title="Loss per-epoch",              ylabel="loss",
                   path=os.path.join(args.save_dir, "loss_curve_epoch.png"), label="train")
        _save_plot(hist_epochs, hist_va_miou5, title="mIoU per-epoch",  ylabel="mIoU",
                   path=os.path.join(args.save_dir, "miou5_curve_epoch.png"), label="val mIoU5")

    print('Best mIoU5 (%): ', best_miou * 100.0)


if __name__ == '__main__':
    time_start = time.time()
    try:
        _weights = WEIGHTS
        if isinstance(_weights, torch.Tensor):
            _weights = _weights.detach().cpu().numpy().tolist()
    except NameError:
        _weights = [1.0] * args.num_classes
    train(net, optimizer, 60, weights=_weights)
    time_end = time.time()
    print('Total Time Cost: ', time_end - time_start)
