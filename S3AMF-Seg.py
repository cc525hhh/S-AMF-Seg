
# ---------------------------------------------------------

import re
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2
import math
import sys, os
# =========================================================
# 基础工具
# =========================================================
def assert_no_base_unfrozen(model: nn.Module):
    """
    确保所有 LoRA 模块中的 base（预训练大权重）完全冻结。
    """
    bad = []
    for mod_name, m in model.named_modules():
        if isinstance(m, (LoRALinear, LoRAConv1x1)):
            base_trainable = any(p.requires_grad for p in m.base.parameters())
            if base_trainable:
                bad.append(mod_name)
    if bad:
        raise RuntimeError(f"[Self-Check] Found unfrozen LoRA base in modules: {bad}")
    else:
        print("[Self-Check] All LoRA base weights are frozen. ✅")


def sanity_param_groups(model: nn.Module, verbose: bool = True):
    """
    确认 get_param_groups() 返回的分组合理：
      - 'lora' 组非空（包含 A/B）
      - LoRA 的 base 权重不在任何可训练组里
    """
    groups = model.get_param_groups()
    if verbose:
        sizes = {g.get("name", f"group_{i}"): sum(p.numel() for p in g["params"]) for i, g in enumerate(groups)}
        print("[Self-Check] Param groups & counts:", sizes)

    has_lora = any((g.get("name") == "lora") and (len(g["params"]) > 0) for g in groups)
    assert has_lora, "[Self-Check] 'lora' group is empty or missing!"

    for mod_name, m in model.named_modules():
        if isinstance(m, (LoRALinear, LoRAConv1x1)):
            assert all(not p.requires_grad for p in m.base.parameters()), \
                f"[Self-Check] LoRA base unexpectedly trainable in: {mod_name}"

    print("[Self-Check] LoRA group populated and base frozen. ✅")

def GN(c: int, g: int = 32):
    g = min(g, c)
    while g > 1 and c % g != 0:
        g -= 1
    return nn.GroupNorm(g, c)

# =========================================================
# 2D 归一化
# =========================================================
class LayerNorm2dNoAffine(nn.Module):
    """NCHW 按通道归一化（无仿射），数值稳定，设备无关。"""
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var  = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps)

class LazyGroupNorm1(nn.Module):

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gn: nn.GroupNorm | None = None
        self.C: int | None = None
        self._dev = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        if (self.gn is None) or (self.C != C) or (self._dev != x.device):
            # GroupNorm(1, C) + affine=True
            self.gn = nn.GroupNorm(1, C, eps=self.eps, affine=True).to(device=x.device, dtype=torch.float32)
            self.C = C
            self._dev = x.device
        y = self.gn(x.to(dtype=self.gn.weight.dtype))
        return y.to(dtype=x.dtype)



def make_norm2d(kind: str = "ln2d"):  # 'ln2d' | 'gn'
    if kind == "gn":
        return LazyGroupNorm1()
    return LayerNorm2dNoAffine()

class DepthwisePyramid(nn.Module):
    """并联多膨胀 DWConv，增强多尺度局部建模（工作在 r 通道）"""
    def __init__(self, c, dilations=(1,2,3)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c, bias=False) for d in dilations
        ])
        self.proj = nn.Conv2d(c*len(dilations), c, 1, bias=False)
    def forward(self, x):
        ys = [dw(x) for dw in self.convs]
        return self.proj(torch.cat(ys, dim=1))

class SEModule(nn.Module):
    """标准 SE：r 通道空间挤压→通道重标定"""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True), nn.ReLU(True),
            nn.Conv2d(hidden, channels, 1, bias=True), nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(self.avg(x))
        return x * w


class LinearAttnR(nn.Module):
    """
    轻量线性注意力
    """
    def __init__(self, c: int):
        super().__init__()
        mid = c  # 直接保持 r 维
        self.q = nn.Conv2d(c, mid, 1, bias=False)
        self.k = nn.Conv2d(c, mid, 1, bias=False)
        self.v = nn.Conv2d(c, mid, 1, bias=False)
        self.proj = nn.Conv2d(mid, c, 1, bias=False)

    def forward(self, x):
        q = F.relu(self.q(x))
        k = F.relu(self.k(x))
        v = self.v(x)
        # 按空间求和
        kv = (k * v).sum(dim=(2,3), keepdim=True)             # [B, C,1,1]
        ks = (k).sum(dim=(2,3), keepdim=True).clamp_min(1e-6) # [B, C,1,1]
        z = q * (kv / ks)
        return self.proj(z)

# ===== LoRA modules (Linear/Conv1x1) =====
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=None, dropout=0.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else r)
        self.scaling = self.alpha / max(1, self.r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # 低秩分解 A( in->r ), B( r->out )
        dev = base.weight.device
        dt  = base.weight.dtype
        self.lora_A = nn.Parameter(torch.zeros(self.r, self.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        y = self.base(x)
        if self.r > 0:
            # x:[..., in] -> A^T:[in,r] -> B^T:[r,out]
            lora = x @ self.lora_A.t() @ self.lora_B.t()
            y = y + self.scaling * self.drop(lora)
        return y

    @property
    def weight(self):  
        return self.base.weight
    @property
    def bias(self):
        return self.base.bias


class LoRAConv1x1(nn.Module):
    """用于 Q/K/V 若是 Conv2d(kernel=1) 的情况。"""
    def __init__(self, base: nn.Conv2d, r=4, alpha=None, dropout=0.0):
        super().__init__()
        assert isinstance(base, nn.Conv2d) and base.kernel_size == (1,1)
        self.base = base
        self.in_ch = base.in_channels
        self.out_ch = base.out_channels
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else r)
        self.scaling = self.alpha / max(1, self.r)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        dt  = base.weight.dtype
        self.lora_A = nn.Parameter(torch.zeros(self.r, self.in_ch, 1, 1, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(self.out_ch, self.r, 1, 1, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        y = self.base(x)
        if self.r > 0:
            lora = F.conv2d(self.drop(x), self.lora_A, bias=None, stride=1, padding=0)
            lora = F.conv2d(lora, self.lora_B, bias=None, stride=1, padding=0)
            y = y + self.scaling * lora
        return y

    @property
    def weight(self): return self.base.weight
    @property
    def bias(self):   return self.base.bias


# =====================================================
# ===============        融合模块        ===============
# =====================================================
class DotProductAttn2D(nn.Module):
    """
    标准 Q·K^T/√C 的 2D 注意力，默认对 H,W 做轻下采样再注意，控制显存。
    """
    def __init__(self, c: int, qkv_mid: int | None = None, downsample: int = 2):
        super().__init__()
        m = qkv_mid or max(32, c // 2)
        self.ds = int(max(1, downsample))
        self.q = nn.Conv2d(c, m, 1, bias=False)
        self.k = nn.Conv2d(c, m, 1, bias=False)
        self.v = nn.Conv2d(c, m, 1, bias=False)
        self.proj = nn.Sequential(nn.Conv2d(m, c, 1, bias=False), GN(c))

    def forward(self, x, y):
        # 可选下采样，显存/时延友好
        if self.ds > 1:
            xq = F.avg_pool2d(x, self.ds, self.ds)
            yk = F.avg_pool2d(y, self.ds, self.ds)
            yv = yk
        else:
            xq, yk, yv = x, y, y
        B, _, H, W = xq.shape
        q = self.q(xq).flatten(2).transpose(1, 2)    # (B, Nq, m)
        k = self.k(yk).flatten(2)                     # (B, m, Nk)
        v = self.v(yv).flatten(2).transpose(1, 2)    # (B, Nk, m)
        attn = torch.softmax((q @ k) / math.sqrt(k.shape[1] + 1e-6), dim=-1)  # (B, Nq, Nk)
        z = attn @ v                                  # (B, Nq, m)
        z = z.transpose(1, 2).reshape(B, -1, H, W)
        if self.ds > 1:
            z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + self.proj(z)

class TinyCrossAttnStable(nn.Module):
    def __init__(self, c, r=4, kernel=3):
        super().__init__()
        mid = max(8, c // r)
        self.qx = nn.Conv2d(c, mid, 1, bias=False)
        self.ky = nn.Conv2d(c, mid, 1, bias=False)
        self.vy = nn.Conv2d(c, mid, 1, bias=False)
        self.smooth = nn.Conv2d(mid, mid, kernel, padding=kernel // 2, groups=mid, bias=False)
        self.proj = nn.Sequential(nn.Conv2d(mid, c, 1, bias=False), GN(c))

    def forward(self, x, y):
        q = F.normalize(self.qx(x), dim=1)
        k = F.normalize(self.ky(y), dim=1)
        sim = self.smooth(q * k)
        sim = torch.tanh(sim)
        z = self.vy(y) * sim
        return x + self.proj(z)


class RAGateFusion(nn.Module):
    def __init__(self, c, use_cross=True, gate_temp=1.0):
        super().__init__()
        self.gx = nn.Conv2d(c, 1, 1)
        self.gy = nn.Conv2d(c, 1, 1)
        self.temp0 = float(gate_temp)
        self.temp = float(gate_temp)
        self.cross = TinyCrossAttnStable(c) if use_cross else None
        self.out = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), GN(c), nn.ReLU(True))
        self.unc_pred = nn.Sequential(
            nn.Conv2d(c, max(8, c // 8), 1, bias=False), nn.ReLU(True),
            nn.Conv2d(max(8, c // 8), 1, 1, bias=True)
        )
        self._unc_scale = 0.0

    @torch.no_grad()
    def set_gate_warmup(self, prog: float):
        prog = float(max(0.0, min(1.0, prog)))
        self.temp = self.temp0 * (1.0 - 0.5 * prog)
        self._unc_scale = 0.3 * prog

    def forward(self, x, y):
        wx = self.gx(x) / self.temp
        wy = self.gy(y) / self.temp
        w = torch.softmax(torch.cat([wx, wy], 1), 1)
        z = w[:, :1] * x + w[:, 1:] * y
        if self._unc_scale > 1e-6:
            ux = torch.sigmoid(self.unc_pred(x))
            uy = torch.sigmoid(self.unc_pred(y))
            w0 = w[:, :1] * (1.0 - self._unc_scale * ux)
            w1 = w[:, 1:] * (1.0 - self._unc_scale * uy)
            s = (w0 + w1).clamp_min(1e-6)
            w = torch.cat([w0 / s, w1 / s], 1)
            z = w[:, :1] * x + w[:, 1:] * y
        if self.cross is not None:
            z = self.cross(z, y)
        return self.out(z), w[:, :1], w[:, 1:]


# =====================================================
# =============== CorrMoE / BiLevel / Scene ============
# =====================================================
class WindowCrossConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, padding=1, groups=2*c, bias=False),
            nn.Conv2d(2*c, c, 1, bias=False),
            GN(c), nn.ReLU(True)
        )
    def forward(self, x, y):
        return self.block(torch.cat([x, y], dim=1))


class CorrMoE(nn.Module):
    def __init__(self, c, use_uncertainty=True, gate_temp=1.0):
        super().__init__()
        self.refineA = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.Conv2d(c, c, 1, bias=False),
            GN(c), nn.ReLU(True)
        )
        self.injectB = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.Conv2d(c, c, 1, bias=False),
            GN(c), nn.ReLU(True)
        )
        mid = max(8, c // 4)
        self.qx = nn.Conv2d(c, mid, 1, bias=False)
        self.ky = nn.Conv2d(c, mid, 1, bias=False)
        self.smooth = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False)
        self.proj_corr = nn.Conv2d(mid, 1, 1, bias=True)
        self.temp0 = float(gate_temp)
        self.temp = float(gate_temp)
        self.use_unc = use_uncertainty
        if use_uncertainty:
            self.unc = nn.Sequential(
                nn.Conv2d(c, max(8, c // 8), 1, bias=False), nn.ReLU(True),
                nn.Conv2d(max(8, c // 8), 1, 1, bias=True)
            )
            self._unc_scale = 0.0

    @torch.no_grad()
    def set_gate_warmup(self, prog):
        prog = float(max(0.0, min(1.0, prog)))
        self.temp = self.temp0 * (1.0 - 0.5 * prog)
        if self.use_unc:
            self._unc_scale = 0.3 * prog

    def forward(self, x, y):
        q = F.normalize(self.qx(x), dim=1)
        k = F.normalize(self.ky(y), dim=1)
        sim = self.smooth(q * k)
        corr = torch.sigmoid(self.proj_corr(sim) / self.temp)
        if self.use_unc and self._unc_scale > 1e-6:
            ux = torch.sigmoid(self.unc(x))
            corr = corr * (1.0 - self._unc_scale * ux)
        a = self.refineA(x)
        b = self.injectB(y)
        z = (1.0 - corr) * a + corr * b
        return z, corr


class BiLevelXAttn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pixel = TinyCrossAttnStable(c)
        hid = max(8, c // 4)
        self.chan = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, hid, 1), nn.ReLU(True),
            nn.Conv2d(hid, c, 1), nn.Sigmoid()
        )
        self.out = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), GN(c), nn.ReLU(True))

    def forward(self, x, y):
        z = self.pixel(x, y)
        wy = self.chan(y)
        z = z + x * wy
        return self.out(z)


class SceneGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        hid = max(16, c // 8)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(2 * c, hid, 1), nn.ReLU(True),
            nn.Conv2d(hid, 1, 1), nn.Sigmoid()
        )

    def forward(self, x, y):
        g = torch.cat([self.gap(x), self.gap(y)], dim=1)
        return self.mlp(g)


# =====================================================
# =============== 主类：ModalityAwareFusion ============
# =====================================================
class ModalityAwareFusion(nn.Module):

    def __init__(self, c, level, mode='dsm', strategy='ragate'):
        super().__init__()
        self.mode, self.level, self.strategy = mode, level, strategy.lower()

        if self.strategy == 'ragate':
            self.block = RAGateFusion(c, use_cross=True, gate_temp=0.7)
            self.kind = 'ragate'

        elif self.strategy == 'corrmoe':
            if level <= 2:
                self.fuse = CorrMoE(c, use_uncertainty=True, gate_temp=1.0)
                self.kind = 'corr12'
            elif level == 3:
                self.pre = WindowCrossConv(c)
                self.fuse = CorrMoE(c, use_uncertainty=True, gate_temp=0.9)
                self.kind = 'winx_corr3'
            else:
                self.cross = TinyCrossAttnStable(c)
                self.fuse = CorrMoE(c, use_uncertainty=True, gate_temp=0.8)
                self.scene = SceneGate(c)
                self.kind = 'tca_corr_scene4'

        elif self.strategy == 'attn_dp':
            self.dp = DotProductAttn2D(c, downsample=2 if level >= 3 else 4)
            self.kind = 'attn_dp'

        elif self.strategy == 'bilevel':
            self.block = BiLevelXAttn(c)
            self.kind = 'bilevel'

        elif self.strategy == 'scene':
            self.cross = TinyCrossAttnStable(c)
            self.fuse = CorrMoE(c, use_uncertainty=True, gate_temp=0.9)
            self.scene = SceneGate(c)
            self.kind = 'scene_all'

        else:
            raise ValueError(f"Unknown fusion strategy: {strategy}")

    @torch.no_grad()
    def set_gate_warmup(self, prog: float):
        if hasattr(self, 'fuse') and hasattr(self.fuse, 'set_gate_warmup'):
            self.fuse.set_gate_warmup(prog)
        if hasattr(self, 'block') and hasattr(self.block, 'set_gate_warmup'):
            self.block.set_gate_warmup(prog)

    def forward(self, x_rgb, x_other):
        s = self.strategy
        k = getattr(self, 'kind', '')

        if s == 'ragate':
            return self.block(x_rgb, x_other)

        if s == 'bilevel':
            z = self.block(x_rgb, x_other)
            return z, None, None

        if s == 'corrmoe':
            if k == 'corr12':
                z, corr = self.fuse(x_rgb, x_other)
                return z, corr, 1.0 - corr
            elif k == 'winx_corr3':
                pre = self.pre(x_rgb, x_other)
                z, corr = self.fuse(pre, x_other)
                return z, corr, 1.0 - corr
            else:
                z1 = self.cross(x_rgb, x_other)
                z2, corr = self.fuse(z1, x_other)
                sg = self.scene(z2, x_other)
                z = (1.0 - sg) * z1 + sg * z2
                return z, corr, 1.0 - corr

        if s == 'scene':
            z1 = self.cross(x_rgb, x_other)
            z2, corr = self.fuse(z1, x_other)
            sg = self.scene(z2, x_other)
            z = (1.0 - sg) * z1 + sg * z2
            return z, corr, 1.0 - corr

        if s == 'attn_dp':
            z = self.dp(x_rgb, x_other)
            return z, None, None


# =========================================================
# UPerNet++ 解码器
# =========================================================
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            GN(out_ch), nn.ReLU(True)
        )
    def forward(self, x): return self.conv(x)

class ScalarFusion(nn.Module):
    """将上采样后的高层与当前侧层，用可学习标量权重融合（ReLU6 归一化），再做一次轻量细化。"""
    def __init__(self, c, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(2))
        self.post = DepthwiseSeparableConv(c, c)
        self.eps = eps
    def forward(self, hi_up, lo_lat):
        # hi_up / lo_lat: [B, C, H, W] （hi 已经上采样到与 lo 同分辨率）
        w = F.relu6(self.w) + 1e-8 
        w = w / (w.sum() + self.eps)
        y = w[0] * lo_lat + w[1] * hi_up
        return self.post(y)

class WeightedAdd(nn.Module):
    def __init__(self, n=2, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n)); self.eps=eps
    def forward(self, xs: List[torch.Tensor]):
        w = F.relu(self.w); w = w / (w.sum() + self.eps)
        out = 0
        for i, x in enumerate(xs): out += w[i]*x
        return out

def entropy_confidence(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: [B, C, H, W]
    return: [B, H, W]  ——  (1 - 归一化熵) * top2 概率差
    数值稳定：用 log_softmax / softmax 计算。
    """
    B, C, H, W = logits.shape
    logp = F.log_softmax(logits, dim=1)
    p    = F.softmax(logits, dim=1)
    ent  = -(p * logp).sum(dim=1)                                # [B,H,W]
    ent  = ent / (math.log(float(C)) + 1e-8)
    conf = 1.0 - ent                                             # [B,H,W]
    top2 = torch.topk(p, k=2, dim=1).values                      # [B,2,H,W]
    margin = (top2[:, 0] - top2[:, 1]).clamp_min(0.)            # [B,H,W]
    return conf * margin

class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, rates=(1,6,12,18)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1, bias=False) if r==1 else
            nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False)
            for r in rates
        ])
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch*len(rates), out_ch, 1, bias=False),
            GN(out_ch),
            nn.ReLU(True)
        )
    def forward(self, x):
        return self.proj(torch.cat([s(x) for s in self.stages], 1))

class SceneScaleWeighter(nn.Module):
    """
    对四个尺度特征做逐图自适应加权：先各自 GAP→score，再 softmax 得到权重后线性融合。
    输入: list/tuple [p1m, p2m, p3m, p4m]，形状一致 (B,C,H,W)
    输出: scene_z (B,C,H,W) 与权重 w (B,4,1,1)
    """
    def __init__(self, c: int):
        super().__init__()
        self.scorers = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, 1, 1, bias=True))
            for _ in range(4)
        ])

    def forward(self, feats: List[torch.Tensor]):
        assert len(feats) == 4
        scores = [s(f) for s, f in zip(self.scorers, feats)]          # [(B,1,1,1)]*4
        S = torch.cat(scores, dim=1)                                  # (B,4,1,1)
        w = torch.softmax(S, dim=1)
        z = sum(w[:, i:i+1] * feats[i] for i in range(4))             # (B,C,H,W)
        return z, w

class UPerNetDecoderPlus(nn.Module):
    def __init__(self, in_channels: Tuple[int,int,int,int], num_classes: int,
                 use_side3: bool = True, fpn_dim: int = 256, temperature: float = 1.2):
        super().__init__()
        C1,C2,C3,C4 = in_channels
        self.temperature = float(temperature)

        ppm_out = max(32, C4//4)
        self.ppm = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(b), nn.Conv2d(C4, ppm_out, 1, bias=False), GN(ppm_out), nn.ReLU(True))
            for b in (1,2,3,6)
        ])
        self.aspp = ASPP(C4, ppm_out)
        self.ppm_fuse = nn.Sequential(nn.Conv2d(C4+ppm_out*5, fpn_dim, 1, bias=False), GN(fpn_dim), nn.ReLU(True))
        self.sr = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim*4, 3, padding=1, bias=False),
            nn.PixelShuffle(2),                  # ↑2
            GN(fpn_dim), nn.ReLU(True),
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            GN(fpn_dim), nn.ReLU(True)
        )
        self.merge_sr = nn.Conv2d(fpn_dim*2, fpn_dim, 1, bias=False)


        self.lat4 = nn.Conv2d(fpn_dim, fpn_dim, 1)
        self.lat3 = nn.Conv2d(C3, fpn_dim, 1)
        self.lat2 = nn.Conv2d(C2, fpn_dim, 1)
        self.lat1 = nn.Conv2d(C1, fpn_dim, 1)

        self.wfuse3 = ScalarFusion(fpn_dim)
        self.wfuse2 = ScalarFusion(fpn_dim)
        self.wfuse1 = ScalarFusion(fpn_dim)

        self.fuse3 = DepthwiseSeparableConv(fpn_dim, fpn_dim)
        self.fuse2 = DepthwiseSeparableConv(fpn_dim, fpn_dim)
        self.fuse1 = DepthwiseSeparableConv(fpn_dim, fpn_dim)

        self.out_conv = nn.Sequential(DepthwiseSeparableConv(fpn_dim*4, fpn_dim),
                                      nn.Conv2d(fpn_dim, num_classes, 1))

        self.scene_weight = SceneScaleWeighter(fpn_dim)
        # 轻量 OCR + 边界细化
        self.brr = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False),
            nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False),
            GN(fpn_dim), nn.ReLU(True),
            nn.Conv2d(fpn_dim, num_classes, 1, bias=False)
        )
        self.ocr_proj = nn.Conv2d(num_classes, fpn_dim, 1, bias=False)
        self.ocr_fuse = nn.Sequential(nn.Conv2d(fpn_dim * 2, fpn_dim, 1, bias=False), GN(fpn_dim), nn.ReLU(True))

        self.side2 = nn.Conv2d(fpn_dim, num_classes, 1)
        self.use_side3 = bool(use_side3)
        if self.use_side3:
            self.side3 = nn.Conv2d(fpn_dim, num_classes, 1)

    def forward(self, feats: List[torch.Tensor]):
        def _unwrap(x):
            return x[0] if isinstance(x, (tuple, list)) else x

        x4, x3, x2, x1 = [_unwrap(f) for f in feats]
        Ht, Wt = x1.shape[-2]*4, x1.shape[-1]*4

        outs = [x4] + [F.interpolate(m(x4), x4.shape[-2:], mode="bilinear", align_corners=False) for m in self.ppm]
        outs += [self.aspp(x4)]
        x4 = self.ppm_fuse(torch.cat(outs, 1))
        sr2 = self.sr(x4)  # [B, fpn_dim, H4*2, W4*2]
        x4_up = F.interpolate(x4, sr2.shape[-2:], mode="bilinear", align_corners=False)
        x4 = self.merge_sr(torch.cat([x4_up, sr2], dim=1))

        p4 = self.lat4(x4)
        p3 = self.wfuse3(F.interpolate(p4, x3.shape[-2:], mode="bilinear", align_corners=False), self.lat3(x3))
        p2 = self.wfuse2(F.interpolate(p3, x2.shape[-2:], mode="bilinear", align_corners=False), self.lat2(x2))
        p1 = self.wfuse1(F.interpolate(p2, x1.shape[-2:], mode="bilinear", align_corners=False), self.lat1(x1))

        p3 = self.fuse3(p3); p2 = self.fuse2(p2); p1 = self.fuse1(p1)

        T = x2.shape[-2:]  # 半分辨率
        p4m = F.interpolate(p4, T, mode="bilinear", align_corners=False)
        p3m = F.interpolate(p3, T, mode="bilinear", align_corners=False)
        p2m = F.interpolate(p2, T, mode="bilinear", align_corners=False)
        p1m = F.interpolate(p1, T, mode="bilinear", align_corners=False)

        out_mid = self.out_conv(torch.cat([p1m, p2m, p3m, p4m], dim=1))  # [B, C, *T]

        scene_z, scene_w = self.scene_weight([p1m, p2m, p3m, p4m])   # scene_w:(B,4,1,1)
        # === OCR 类上下文 + 边界细化 ===
        temp = self.temperature
        prob_mid = torch.softmax(out_mid / temp, dim=1)                 # 
        ctx = prob_mid.mean(dim=(2, 3), keepdim=True)                   # [B, C, 1, 1]
        ctx_f = self.ocr_proj(ctx)                                      # [B, fpn_dim, 1, 1]
        feat_mid =  scene_z 
        fuse = self.ocr_fuse(torch.cat([feat_mid, ctx_f.expand_as(feat_mid)], dim=1))
        out_mid = out_mid + self.brr(fuse)                              # [B, C, *T]

        # === 基于熵×top2差距的自适应加权（主支 vs 辅支），同一 temperature 保持一致 ===
        aux_mid = self.side2(scene_z).to(dtype=out_mid.dtype)
        w_main = entropy_confidence(out_mid / temp)                     # [B,Th,Tw]
        w_aux  = entropy_confidence(aux_mid / temp)                     # [B,Th,Tw]
        W = torch.stack([w_main, w_aux], dim=1)                         # [B,2,Th,Tw]
        W = (W + 1e-6) / (W.sum(dim=1, keepdim=True) + 1e-6)
        out_mid = W[:,0:1] * out_mid + W[:,1:2] * aux_mid

        # 再上采样到最终分辨率
        out = F.interpolate(out_mid, (Ht, Wt), mode="bilinear", align_corners=False)

        side2 = F.interpolate(self.side2(p2), (Ht, Wt), mode="bilinear", align_corners=False)
        if self.use_side3:
            side3 = F.interpolate(self.side3(p3), (Ht, Wt), mode="bilinear", align_corners=False)
        else:
            side3 = torch.zeros_like(out)

        return out, side2, side3


# =========================================================
# Conv-Adapter：stage 共享 up（r->C_stage），down 懒初始化（C->r）
# =========================================================
class StageSharedUpConv(nn.Module):
    def __init__(self, r: int):
        super().__init__(); self.r = int(r)
        self.up: nn.Conv2d | None = None; self._cout: int | None = None; self._dev=None
    def forward(self, z: torch.Tensor, target_c: int):
        need = (self.up is None) or (self._cout != target_c) or (self._dev != z.device)
        if need:
            self.up = nn.Conv2d(self.r, target_c, 1, bias=False).to(device=z.device, dtype=torch.float32)
            nn.init.zeros_(self.up.weight)
            self._cout = target_c; self._dev = z.device
        y = self.up(z.to(dtype=self.up.weight.dtype))
        return y.to(dtype=z.dtype)

# ---------------- 替换版：AdapterConv_SharedUp ----------------
class AdapterConv_SharedUp(nn.Module):
    """
    升级版 Conv-Adapter（可配置 Pro）：
      Norm2d → 1x1 降维(C→r)
              → 多膨胀 DW 金字塔 (+可选 多尺度支路 / 轻量自注意力 / SE)
              → PW-1x1 → GELU → (可选 SE)
              → StageShared 1x1 升维(r→C_stage, zero-init)
              → Dual-gated + LayerScale: x + σ(g1)·tanh(g2)·(ls·z)
    """
    def __init__(self, r: int, shared_up: StageSharedUpConv, norm2d_kind: str = 'ln2d',
                 pro: bool = True,
                 dilations: Tuple[int,...] = (1,2,3),
                 use_ms_branch: bool = True,
                 use_linear_attn: bool = True,
                 use_se: bool = True,
                 layerscale_init: float = 1e-4):
        super().__init__()
        self.norm = make_norm2d(norm2d_kind)
        self.down: nn.Conv2d | None = None   # 懒创建(C->r)
        self.r = int(r)
        self.shared_up = shared_up

        # Pro 功能开关 & 超参
        self.pro = bool(pro)
        self.dilations = tuple(dilations)
        self.use_ms_branch = bool(use_ms_branch)
        self.use_linear_attn = bool(use_linear_attn)
        self.use_se = bool(use_se)

        # 懒创建占位
        self.dw = None
        self.pyr = None
        self.pw = None
        self.se  = None
        self.attn= None

        # 输入通道缓存 & LayerScale 初值
        self._c_in: int | None = None
        self._layerscale_init = float(layerscale_init)
        self.ls: nn.Parameter | None = None   # 每通道 LayerScale，形状 [C,1,1]，在 _ensure_proj 中创建

        # 多尺度支路占位
        self.ms_down = None
        self.ms_dw   = None
        self.ms_up   = None

        # 双门控（残差门控）
        self.g1 = nn.Parameter(torch.tensor(1.0))     # → sigmoid≈0.73
        self.g2 = nn.Parameter(torch.tensor(0.20))    # → tanh≈0.20

    def _ensure_proj(self, x: torch.Tensor):
        C = x.shape[1]
        need = (self.down is None) or (self._c_in != C) or (self.down.weight.device != x.device)
        if need:
            dev, dt = x.device, torch.float32  # 计算用 fp32，更稳
            self.down = nn.Conv2d(C, self.r, 1, bias=False).to(dev, dt)

            if self.pro:
                self.pyr = DepthwisePyramid(self.r, self.dilations).to(dev, dt)
            else:
                self.dw  = nn.Conv2d(self.r, self.r, 3, padding=1, groups=self.r, bias=False).to(dev, dt)

            # 多尺度支路
            if self.pro and self.use_ms_branch:
                self.ms_down = nn.AvgPool2d(2, stride=2)
                self.ms_dw   = nn.Conv2d(self.r, self.r, 3, padding=1, groups=self.r, bias=False).to(dev, dt)
                self.ms_up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

            # 轻量自注意力
            if self.pro and self.use_linear_attn:
                self.attn = LinearAttnR(self.r).to(dev, dt)

            # PW-1x1、SE
            self.pw = nn.Conv2d(self.r, self.r, 1, bias=False).to(dev, dt)
            if self.pro and self.use_se:
                self.se = SEModule(self.r, reduction=8).to(dev, dt)

            # 每次 C/device 变化时重建每通道 LayerScale
            self.ls = nn.Parameter(torch.full((C, 1, 1), self._layerscale_init, dtype=torch.float32, device=dev))
            self._c_in = C

    def forward(self, x: torch.Tensor):
        a = self.norm(x)
        self._ensure_proj(a)

        # 降维 & 在 r 空间做主支运算
        z = self.down(a.to(dtype=self.down.weight.dtype))

        if self.pro:
            z_main = self.pyr(z)
        else:
            z_main = self.dw(z)

        # 可选多尺度分支
        if self.pro and self.use_ms_branch:
            z_ms = self.ms_up(self.ms_dw(self.ms_down(z)))
            z = z_main + z_ms
        else:
            z = z_main

        # 可选：轻量自注意力
        if self.pro and self.use_linear_attn:
            z = self.attn(z)

        # PW + 激活 + 可选 SE
        z = self.pw(z)
        z = F.gelu(z)
        if self.pro and self.use_se:
            z = self.se(z)

        # 共享 up（zero-init）并回到输入 dtype
        z = self.shared_up(z, target_c=x.shape[1]).to(dtype=x.dtype)

        # Dual-gated + per-channel LayerScale（最小扰动）
        gate = torch.sigmoid(self.g1) * torch.tanh(self.g2)
        if self.ls is not None:
            z = self.ls.to(dtype=x.dtype) * z
        return x + gate.to(dtype=x.dtype) * z


class DualAdapterPrePostBlock(nn.Module):
  
    def __init__(self, blk: nn.Module, r_pre: int, r_post: int,
                 shared_up_pre: StageSharedUpConv | None,
                 shared_up_post: StageSharedUpConv | None,
                 enable_pre: bool = True, enable_post: bool = True,
                 norm2d_kind: str = 'ln2d',
                 adapter_cfg_pre: dict | None = None,
                 adapter_cfg_post: dict | None = None):
        super().__init__()
        self.blk = blk
        for p in self.blk.parameters(): p.requires_grad = False

        self.enable_pre  = bool(enable_pre)
        self.enable_post = bool(enable_post)

        adapter_cfg_pre = adapter_cfg_pre or {}
        adapter_cfg_post = adapter_cfg_post or {}

        self.adp_pre  = AdapterConv_SharedUp(r_pre,  shared_up_pre,  norm2d_kind, **adapter_cfg_pre) if (self.enable_pre  and shared_up_pre  is not None) else None
        self.adp_post = AdapterConv_SharedUp(r_post, shared_up_post, norm2d_kind, **adapter_cfg_post) if (self.enable_post and shared_up_post is not None) else None
    def forward(self, x):
        if self.adp_pre is not None:
            x = self.adp_pre(x)
        y = self.blk(x)
        if self.adp_post is not None:
            y = self.adp_post(y)
        return y

# =========================================================
# Stage 边界自动探测 + 构建 stage 共享 up
# =========================================================
@torch.no_grad()
def _infer_stage_splits(trunk: nn.Module, sample_hw=(256,256), device=None):
    feats_hw = []
    hooks = []
    blocks = getattr(trunk, "blocks", None)
    if blocks is None or len(blocks) == 0:
        return [2,5,8,11][:4], []
    def _mk_hook(idx):
        def _hook(mod, inp, out):
            t = out[0] if isinstance(out, (list,tuple)) else out
            if t.dim() == 4:
                _, C, H, W = t.shape
                area = H*W
            elif t.dim() == 3:
                B, N, C = t.shape
                sq = int(N ** 0.5)
                if sq * sq == N:
                    H = W = sq
                else:
                    H, W = 1, N
                area = H * W 
            else:
                C = t.shape[1]; H=W=1; area=1
            feats_hw.append((idx, C, H, W, area))
        return _hook
    for i, b in enumerate(blocks):
        hooks.append(b.register_forward_hook(_mk_hook(i)))
    ok = True
    try:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _ = trunk(torch.zeros(1, 3, sample_hw[0], sample_hw[1], device=dev))
    except Exception:
        ok = False
    for h in hooks: h.remove()
    if (not ok) or (len(feats_hw) == 0):
        n = len(blocks)
        seg = max(1, n//4)
        return [seg-1, min(2*seg-1,n-1), min(3*seg-1,n-1), n-1], []
    stage_last = []
    last_area = feats_hw[0][4]
    for (idx, C, H, W, area) in feats_hw[1:]:
        if area < last_area:
            stage_last.append(idx-1)
        last_area = area
    stage_last.append(feats_hw[-1][0])
    if len(stage_last) != 4:
        n = len(blocks); seg = max(1, n//4)
        stage_last = [seg-1, min(2*seg-1,n-1), min(3*seg-1,n-1), n-1]
    return stage_last, feats_hw

def wrap_trunk_with_stage_adapters_prepost(
    trunk: nn.Module,
    r_by_stage_pre  = (16, 16, 32, 32),
    r_by_stage_post = ( 8, 16, 16, 16),
    sample_hw=(256,256),
    enable_pre=True,
    enable_post=True,
    norm2d_kind: str = 'ln2d',
):
    """为每个 stage 的首/末 block 注入 Conv-Adapter，并构建 stage 共享 up。
       组合策略：**every1** —— 四个 stage 的每一个 block 都注入（pre/post 全开）。
    """
    # ---------- 原有 stage 切分 ----------
    stage_last, feats = _infer_stage_splits(trunk, sample_hw)
    blocks = getattr(trunk, "blocks", None)
    assert blocks is not None and len(blocks) > 0, "SAM2 trunk 不含 blocks"

    ranges = []
    start = 0
    for last in stage_last:
        last = min(last, len(blocks)-1)
        ranges.append((start, last))
        start = last + 1
    if ranges[-1][1] != len(blocks)-1:
        ranges[-1] = (ranges[-1][0], len(blocks)-1)
    assert len(ranges) == 4, f"期望 4 个 stage，得到 {ranges}"

    # 仅用于打印参考
    C_stages = []
    for si, (lo, hi) in enumerate(ranges):
        C_est = None
        if feats:
            for (idx, C, H, W, area) in feats:
                if idx == hi:
                    C_est = int(C); break
        if C_est is None:
            C_est = [96,192,384,768][si]
        C_stages.append(C_est)

    def _enable_for_block(si, bi, lo, hi):
        """every1：该 stage 中 **所有** block 均启用 pre/post 注入。"""
        enable_pre_blk  = True
        enable_post_blk = True
        return enable_pre_blk, enable_post_blk

    # ---------- 在 ranges/C_stages 计算完成后，添加默认的 per-stage adapter 配置 ----------
    adapter_cfg_pre_by_stage = [
        dict(pro=False),  # Stage0 (C1)：保守
        dict(pro=True,  dilations=(1,2),   use_ms_branch=False, use_linear_attn=False, use_se=True),
        dict(pro=True,  dilations=(1,2,3), use_ms_branch=True,  use_linear_attn=True,  use_se=True),
        dict(pro=True,  dilations=(1,2,3), use_ms_branch=True,  use_linear_attn=True,  use_se=True),
    ]
    adapter_cfg_post_by_stage = [
        dict(pro=False),
        dict(pro=True,  dilations=(1,2),   use_ms_branch=False, use_linear_attn=False, use_se=True),
        dict(pro=True,  dilations=(1,2,3), use_ms_branch=True,  use_linear_attn=True,  use_se=True),
        dict(pro=True,  dilations=(1,2,3), use_ms_branch=True,  use_linear_attn=True,  use_se=True),
    ]

    # ---------- 共享 up ----------
    shared_up_pre  = [StageSharedUpConv(r_by_stage_pre[si])  if r_by_stage_pre[si]  > 0 else None for si in range(4)]
    shared_up_post = [StageSharedUpConv(r_by_stage_post[si]) if r_by_stage_post[si] > 0 else None for si in range(4)]

    new_blocks = []
    for si, (lo, hi) in enumerate(ranges):
        for bi in range(lo, hi+1):
            en_pre_blk, en_post_blk = _enable_for_block(si, bi, lo, hi)
            new_blocks.append(
                DualAdapterPrePostBlock(
                    blocks[bi],
                    r_pre = r_by_stage_pre[si],
                    r_post= r_by_stage_post[si],
                    shared_up_pre  = shared_up_pre[si],
                    shared_up_post = shared_up_post[si],
                    enable_pre  = (enable_pre  and en_pre_blk  and r_by_stage_pre[si]  > 0),
                    enable_post = (enable_post and en_post_blk and r_by_stage_post[si] > 0),
                    norm2d_kind = norm2d_kind,
                    adapter_cfg_pre = adapter_cfg_pre_by_stage[si] if (si < len(adapter_cfg_pre_by_stage)) else None,
                    adapter_cfg_post = adapter_cfg_post_by_stage[si] if (si < len(adapter_cfg_post_by_stage)) else None,
                )
            )
    trunk.blocks = nn.Sequential(*new_blocks)
    print(f"[StageDetect] stage_last={stage_last}  ranges={ranges}  Cstage={C_stages}  | inject=every1(pre+post)")
    return trunk, ranges, C_stages

#====================================================
#       自动注入 LoRA 到 trunk 的 Q/K/V
#===================================================
def _looks_like_qkv(name: str):
    n = name.lower()
    return (("q" in n or "k" in n or "v" in n) and ("proj" in n or "to_" in n or n.endswith("q") or n.endswith("k") or n.endswith("v"))) \
           or ("qkv" in n)

def _looks_like_qkv_child(child_name: str) -> bool:
    n = child_name.lower()
    return bool(re.fullmatch(r"(q(_?proj)?|k(_?proj)?|v(_?proj)?|to_[qkv]|qkv)", n))

def inject_lora_to_trunk_qkv(trunk: nn.Module, rank=4, alpha=None, dropout=0.0, verbose=True):
    targets = []
    for parent_full_name, parent in trunk.named_modules():
        if parent.__class__.__name__.lower().startswith("lora"):
            continue
        for child_name, child in parent.named_children():
            if not _looks_like_qkv_child(child_name):
                continue
            if child.__class__.__name__.lower().startswith("lora"):
                continue
            if isinstance(child, nn.Linear) or (isinstance(child, nn.Conv2d) and child.kernel_size == (1,1)):
                targets.append((parent, child_name, child, parent_full_name))

    count = 0
    for parent, child_name, orig, parent_full_name in targets:
        wrapped = (LoRALinear(orig, r=rank, alpha=alpha, dropout=dropout)
                   if isinstance(orig, nn.Linear)
                   else LoRAConv1x1(orig, r=rank, alpha=alpha, dropout=dropout))
        setattr(parent, child_name, wrapped)
        count += 1
        if verbose:
            full_name = f"{parent_full_name}.{child_name}" if parent_full_name else child_name
            print(f"[LoRA] injected into {full_name} (type={orig.__class__.__name__}, r={rank})")

    if verbose:
        print(f"[LoRA] total injected modules: {count}")
    return trunk


# =========================================================
# SAM2 编码器
# =========================================================
class SAM2DualAdapterEncoder(nn.Module):
    def __init__(self, checkpoint_path=None, config_name='sam2_hiera_tiny',
                 adapter_r_pre=(16,16,32,32), adapter_r_post=(8,16,16,16),
                 sample_hw=(256,256), norm2d_kind: str = 'ln2d',
                 lora_rank_qkv: int = 0, lora_alpha: float | None = None, lora_dropout: float = 0.0):
        super().__init__()
        
        sam2_cfg_dir = os.environ.get(
            "SAM2_CONFIG_DIR",
            "/HOME/scw7164/run/cc/swin_d/SSRS-main/FTransUNet/sam2_configs"
        )

        m = build_sam2(
            config_file=config_name,           # 例如 "sam2.1/sam2.1_hiera_s"
            ckpt_path=checkpoint_path,
            config_dir=sam2_cfg_dir,           # 关键：显式指定配置目录
            hydra_overrides_extra=[]           # 不再用 hydra.searchpath
        )



        # m = build_sam2(config_name, checkpoint_path) if checkpoint_path else build_sam2(config_name)
        for name in ["sam_mask_decoder","sam_prompt_encoder","memory_encoder","memory_attention",
                     "mask_downsample","obj_ptr_tpos_proj","obj_ptr_proj"]:
            if hasattr(m, name): delattr(m, name)
        if hasattr(m.image_encoder, "neck"): delattr(m.image_encoder, "neck")
        self.trunk = m.image_encoder.trunk
        for p in self.trunk.parameters(): p.requires_grad = False
        self.trunk, self.stage_ranges, self.C_stages = wrap_trunk_with_stage_adapters_prepost(
            self.trunk, adapter_r_pre, adapter_r_post, sample_hw=sample_hw,
            enable_pre=True, enable_post=True, norm2d_kind=norm2d_kind,
        )

        if int(lora_rank_qkv) > 0:
            inject_lora_to_trunk_qkv(self.trunk, rank=int(lora_rank_qkv),
                                     alpha=lora_alpha, dropout=lora_dropout, verbose=True)

        self.channels = (96,192,384,768)  # 首次前向后覆盖
        self._shape_cached = False
    def _split_pyramid(self, feats: List[torch.Tensor]):
        sizes = [f.shape[-2]*f.shape[-1] for f in feats]
        order = sorted(range(len(feats)), key=lambda i: sizes[i], reverse=True)
        feats = [feats[i] for i in order]
        if len(feats) < 4:
            while len(feats) < 4:
                feats.append(feats[-1])
        return feats[:4]
    def _maybe_cache_channels(self, x1,x2,x3,x4):
        if not self._shape_cached:
            self.channels = (x1.shape[1], x2.shape[1], x3.shape[1], x4.shape[1])
            self._shape_cached = True
    def encode(self, x: torch.Tensor, branch: str):
        feats = self.trunk(x)
        if not isinstance(feats, (list, tuple)):
            raise RuntimeError("trunk(x) 未返回多层特征")
        x1,x2,x3,x4 = self._split_pyramid(list(feats))
        self._maybe_cache_channels(x1,x2,x3,x4)
        return x1,x2,x3,x4

# =========================================================
# SAR Stem（把 1/2 通道映射到 3 通道）
# =========================================================
class SARStem(nn.Module):
    def __init__(self, in_ch=1, out_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1, bias=False), GN(16), nn.ReLU(True),
            nn.Conv2d(16, out_ch, 1, bias=False)
        )
    def forward(self, x): return self.net(x)

# =========================================================
# 主网络：S3AMF_Seg（X=DSM/SAR/DoLP）
# =========================================================
class S3AMF_Seg(nn.Module):
    def __init__(self, checkpoint_path=None, config_name='sam2_hiera_tiny',
                 num_classes: int = 6,
                 pair_mode: str = 'dsm', sar_in_ch: int = 1,
                 adapter_r_pre=(16,16,32,32), adapter_r_post=(8,16,16,16),
                 use_side3: bool = True, fpn_dim: int = 256,
                 sample_hw=(256,256), norm2d_kind: str = 'ln2d',
                 lora_rank_qkv: int = 0, lora_alpha: float | None = None, lora_dropout: float = 0.0,
                 fusion_strategy: str | None = None):
        super().__init__()
        self.pair_mode = pair_mode.lower()
        self.fusion_strategy = (fusion_strategy or 'auto').lower()

        self.backbone = SAM2DualAdapterEncoder(
            checkpoint_path=checkpoint_path, config_name=config_name,
            adapter_r_pre=adapter_r_pre, adapter_r_post=adapter_r_post,
            sample_hw=sample_hw, norm2d_kind=norm2d_kind,
            lora_rank_qkv=lora_rank_qkv, lora_alpha=lora_alpha, lora_dropout=lora_dropout
        )

        # 先跑一次 dummy 让 backbone 缓存真实通道
        with torch.no_grad():
            params = list(self.backbone.parameters())
            dev = params[0].device if len(params) else torch.device("cpu")
            dummy = torch.zeros(1, 3, sample_hw[0], sample_hw[1], device=dev)
            _ = self.backbone.encode(dummy, branch="rgb")    # 触发 _maybe_cache_channels

        C1, C2, C3, C4 = self.backbone.channels

        if self.pair_mode == 'sar':
            self.sar_stem = SARStem(sar_in_ch, 3)

        self.f1 = ModalityAwareFusion(C1, 1, mode=self.pair_mode, strategy=self.fusion_strategy)
        self.f2 = ModalityAwareFusion(C2, 2, mode=self.pair_mode, strategy=self.fusion_strategy)
        self.f3 = ModalityAwareFusion(C3, 3, mode=self.pair_mode, strategy=self.fusion_strategy)
        self.f4 = ModalityAwareFusion(C4, 4, mode=self.pair_mode, strategy=self.fusion_strategy)
        self.decoder = UPerNetDecoderPlus((C1, C2, C3, C4), num_classes=num_classes, use_side3=use_side3, fpn_dim=fpn_dim)

        print(f"[Fusion] strategy = {self.fusion_strategy} | mode = {self.pair_mode}")

    def forward(self, rgb: torch.Tensor, other: torch.Tensor):
        if self.pair_mode == 'sar':
            other = self.sar_stem(other)
        assert other.shape[1] == 3, f"Expect 3-ch 'other' for pair_mode={self.pair_mode}, got {tuple(other.shape)}"

        x1_r,x2_r,x3_r,x4_r = self.backbone.encode(rgb,   branch="rgb")
        x1_o,x2_o,x3_o,x4_o = self.backbone.encode(other, branch=self.pair_mode)
        x1,_,_ = self.f1(x1_r, x1_o)
        x2,_,_ = self.f2(x2_r, x2_o)
        x3,_,_ = self.f3(x3_r, x3_o)
        x4,_,_ = self.f4(x4_r, x4_o)
        return self.decoder([x4,x3,x2,x1])

    # ==================== 可切换微调策略 ====================
    @staticmethod
    def _is_norm(m: nn.Module):
        return isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                              nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm, nn.LocalResponseNorm))
    @staticmethod
    def _set_requires_grad(module: nn.Module, flag: bool):
        for p in module.parameters(): p.requires_grad = flag
    def apply_finetune_mode(self, mode: str, last_n_blocks: int = 1):
        mode = (mode or "adapter").lower()
        self._set_requires_grad(self.backbone.trunk, False)
        for name, m in self.named_modules():
            lname = name.lower()
            lname = name.lower()
            trainable_hits = [
                # 适配器 & 共享up
                "adapter", "adp_pre", "adp_post", "shared_up",
                # 解码器 & 头部
                "decoder", "head", "side", "aspp", "ppm", "weightedadd", "refine", "boundary", "ocr",
                # 融合策略相关
                "fusion", "ragate", "corrmoe", "bilevel", "attn", "scene",
                # LoRA 等
                "lora"
            ]
            if any(k in lname for k in trainable_hits):
                self._set_requires_grad(m, True)

        if mode == "adapter":
            pass
        elif mode == "adapter_ln":
            for m in self.backbone.trunk.modules():
                if self._is_norm(m):
                    self._set_requires_grad(m, True)
        elif mode.startswith("partial_last"):
            mobj = re.search(r"partial_last(\d+)", mode)
            if mobj:
                last_n_blocks = int(mobj.group(1))

            blocks = getattr(self.backbone.trunk, "blocks", None)
            if blocks is None:
                raise RuntimeError("找不到 trunk.blocks")

            # 兜底：先关主干
            for b in blocks:
                if hasattr(b, "blk"):
                    for p in b.blk.parameters():
                        p.requires_grad = False

            n = len(blocks)
            start = max(0, n - last_n_blocks)

            # 打开最后 N 个 block（整块微调）
            for i in range(start, n):
                self._set_requires_grad(blocks[i], True)

            # 前面的 block：整块关闭，仅开 adp_pre/adp_post
            for i in range(0, start):
                for p in blocks[i].parameters():
                    p.requires_grad = False
                if hasattr(blocks[i], "adp_pre") and blocks[i].adp_pre is not None:
                    for p in blocks[i].adp_pre.parameters():
                        p.requires_grad = True
                if hasattr(blocks[i], "adp_post") and blocks[i].adp_post is not None:
                    for p in blocks[i].adp_post.parameters():
                        p.requires_grad = True
        else:
            raise ValueError(f"未知微调模式: {mode}")

        # quick sanity print：哪些 trunk blk（非 norm/非 LoRA）被整体打开
        open_blk = []
        blocks = getattr(self.backbone.trunk, "blocks", None)
        if blocks is not None:
            for i, b in enumerate(blocks):
                any_main = False
                if hasattr(b, "blk"):
                    for name, p in b.blk.named_parameters():
                        lname = name.lower()
                        if ("norm" in lname) or ("lora" in lname):
                            continue
                        if p.requires_grad:
                            any_main = True
                            break
                if any_main:
                    open_blk.append(i)
        print(f"[partial_last(main-only)] trainable trunk blk idx: {open_blk}")

        # 强制锁回 LoRA base，只训练 A/B
        for m in self.modules():
            if isinstance(m, LoRALinear):
                if hasattr(m.base, "weight") and m.base.weight is not None:
                    m.base.weight.requires_grad = False
                if hasattr(m.base, "bias") and m.base.bias is not None:
                    m.base.bias.requires_grad = False
                m.lora_A.requires_grad = True
                m.lora_B.requires_grad = True
            elif isinstance(m, LoRAConv1x1):
                if hasattr(m.base, "weight") and m.base.weight is not None:
                    m.base.weight.requires_grad = False
                if hasattr(m.base, "bias") and m.base.bias is not None:
                    m.base.bias.requires_grad = False
                m.lora_A.requires_grad = True
                m.lora_B.requires_grad = True

    # ================ 参数分组（给优化器更好 lr/wd） ================
    def get_param_groups(self, base_lr=1e-4, wd=1e-4, trunk_lr_scale=0.1, lora_lr_scale=1.0):
        def no_wd(p, pn): return (p.ndim <= 1) or ("bias" in pn.lower())

        from_types_lora    = (LoRALinear, LoRAConv1x1)
        from_types_adapter = (AdapterConv_SharedUp, StageSharedUpConv)

        groups = {
            "main":               {"params": [], "lr": base_lr,                 "weight_decay": wd,  "name": "main"},
            "main_nowd":          {"params": [], "lr": base_lr,                 "weight_decay": 0.0, "name": "main_nowd"},
            "trunk_lowlr":        {"params": [], "lr": base_lr*trunk_lr_scale,  "weight_decay": wd,  "name": "trunk_lowlr"},
            "trunk_lowlr_nowd":   {"params": [], "lr": base_lr*trunk_lr_scale,  "weight_decay": 0.0, "name": "trunk_lowlr_nowd"},
            "adapter":            {"params": [], "lr": base_lr,                 "weight_decay": wd,  "name": "adapter"},
            "adapter_nowd":       {"params": [], "lr": base_lr,                 "weight_decay": 0.0, "name": "adapter_nowd"},
            "lora":               {"params": [], "lr": base_lr*lora_lr_scale,   "weight_decay": 0.0, "name": "lora"},
        }

        seen = set()
        def _add_param(group_key, p):
            if id(p) in seen: return
            groups[group_key]["params"].append(p)
            seen.add(id(p))

        for mod_name, m in self.named_modules():
            lname = mod_name.lower()
            in_trunk = (".trunk" in mod_name or mod_name.startswith("trunk") or "backbone.trunk" in mod_name)
            is_lora_mod    = isinstance(m, from_types_lora) or m.__class__.__name__.lower().startswith("lora")
            is_adapter_mod = isinstance(m, from_types_adapter) or ("adp_pre" in lname) or ("adp_post" in lname)

            if is_lora_mod:
                for pn, p in m.named_parameters(recurse=False):
                    if p.requires_grad:
                        _add_param("lora", p)
                continue

            if is_adapter_mod:
                for pn, p in m.named_parameters(recurse=True):
                    if not p.requires_grad: 
                        continue
                    _add_param("adapter_nowd" if no_wd(p, pn) else "adapter", p)
                continue

            for pn, p in m.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue
                _add_param("trunk_lowlr_nowd" if (in_trunk and no_wd(p, pn)) else
                        "trunk_lowlr"      if  in_trunk                  else
                        "main_nowd"        if               no_wd(p, pn) else
                        "main", p)

        return [g for g in groups.values() if len(g["params"]) > 0]

    # ================ 统计可训练参数 ================
    def trainable_summary(self, max_lines: int = 60):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines = [f"Total params: {total/1e6:.2f}M | Trainable: {trainable/1e6:.2f}M ({100.0*trainable/total:.2f}%)"]
        shown = 0
        for n, p in self.named_parameters():
            if p.requires_grad:
                lines.append(f"  + {n}: {p.numel()/1e6:.3f}M")
                shown += 1
                if shown >= max_lines:
                    lines.append("  ..."); break
        return "\n".join(lines)

# =========================================================
# CLI / Quick test
# =========================================================
if __name__ == "__main__":
    import argparse, os, random
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, default=r'C:\\Users\\Lenovo\\Desktop\\SAM2-UNet-main\\sam2_configs\\checkpoints\\sam2\\sam2_hiera_tiny.pt')
    parser.add_argument("--config_name", type=str, default=r'C:\\Users\\Lenovo\\Desktop\\SAM2-UNet-main\\sam2_configs\\sam2_hiera_t.yaml')
    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--pair_mode", type=str, default="dsm", choices=["dsm","sar","dolp"])
    parser.add_argument("--sar_in_ch", type=int, default=1)
    parser.add_argument("--fusion", type=str, default="ragate",choices=["ragate","corrmoe","attn_dp","bilevel","scene"],
                        help="融合策略：ragate / corrmoe / attn_dp / bilevel / scene")
    parser.add_argument("--norm2d_kind", type=str, default="gn", choices=["gn","ln2d"])
    parser.add_argument("--fpn_dim", type=int, default=256)
    parser.add_argument("--use_side3", action="store_true", default=False)
    parser.add_argument("--sample_hw", type=int, nargs=2, default=[512,512])
    parser.add_argument("--adapter_r_pre", type=int, nargs=4, default=[16,16,32,32])
    parser.add_argument("--adapter_r_post", type=int, nargs=4, default=[8,16,16,16])
    parser.add_argument("--lora_rank_qkv", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--finetune_mode", type=str, default="adapter_ln",
                        help="adapter / adapter_ln / partial_last{N}")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--dry-run", action="store_true", help="不做前向，仅构图与自检")
    parser.add_argument("--save", type=str, default=None, help="保存模型到该路径（会自动加融合后缀）")
    args = parser.parse_args()

    # 固定随机种子
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 构建模型
    model = S3AMF_Seg(
        checkpoint_path=args.checkpoint_path,
        config_name=args.config_name,
        num_classes=args.num_classes,
        pair_mode=args.pair_mode,
        sar_in_ch=args.sar_in_ch,
        adapter_r_pre=tuple(args.adapter_r_pre),
        adapter_r_post=tuple(args.adapter_r_post),
        use_side3=args.use_side3,
        fpn_dim=args.fpn_dim,
        sample_hw=tuple(args.sample_hw),
        norm2d_kind=args.norm2d_kind,
        lora_rank_qkv=args.lora_rank_qkv,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        fusion_strategy=args.fusion
    ).to(device)

    # 统计 LoRA 注入数量
    n_lora = sum(1 for _, m in model.backbone.trunk.named_modules()
                 if isinstance(m, (LoRALinear, LoRAConv1x1)))
    print(f"[Sanity] LoRA modules in trunk: {n_lora}")

    # 应用微调策略
    model.apply_finetune_mode(args.finetune_mode)

    # 自检：LoRA base 全冻结
    assert_no_base_unfrozen(model)
    # 自检：参数分组
    sanity_param_groups(model, verbose=True)
    # 可训练参数摘要
    print(model.trainable_summary())

    if not args.dry_run:
        # 一次前向，确认无维度问题
        B, H, W = 1, args.sample_hw[0], args.sample_hw[1]
        rgb   = torch.randn(B, 3, H, W, device=device)
        other_ch = 3 if args.pair_mode in ('dsm','dolp') else args.sar_in_ch
        other = torch.randn(B, other_ch, H, W, device=device)

        model.eval()
        with torch.no_grad():
            out, side2, side3 = model(rgb, other)
        print(f"Main out shape : {tuple(out.shape)}")
        print(f"Side2 shape    : {tuple(side2.shape)}")
        print(f"Side3 shape    : {tuple(side3.shape)}")

    # 按策略自动改保存名
    if args.save is not None:
        root, ext = os.path.splitext(args.save)
        tag = args.fusion.lower()
        save_path = f"{root}_{tag}{ext or '.pth'}"
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(),
                    "fusion": args.fusion,
                    "config_name": args.config_name,
                    "num_classes": args.num_classes,
                    "pair_mode": args.pair_mode,
                    "fpn_dim": args.fpn_dim,
                    "norm2d_kind": args.norm2d_kind,
                    "lora_rank_qkv": args.lora_rank_qkv,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "adapter_r_pre": tuple(args.adapter_r_pre),
                    "adapter_r_post": tuple(args.adapter_r_post),
                    "finetune_mode": args.finetune_mode,
                    "seed": args.seed}, save_path)
        print(f"[Save] checkpoint -> {save_path}")
