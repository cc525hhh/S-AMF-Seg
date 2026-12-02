
import re
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2
import math
# =========================================================
# 基础工具
# =========================================================
def assert_no_base_unfrozen(model: nn.Module):
    """
    目的：确保所有 LoRA 模块中的 base（预训练大权重）完全冻结。
    如果发现有 base.* 的参数被误解冻，会直接抛错。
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
    目的：确认 get_param_groups() 返回的分组合理：
      - 'lora' 组非空（包含 A/B）
      - LoRA 的 base 权重不在任何可训练组里
    """
    groups = model.get_param_groups()
    if verbose:
        sizes = {g.get("name", f"group_{i}"): sum(p.numel() for p in g["params"]) for i, g in enumerate(groups)}
        print("[Self-Check] Param groups & counts:", sizes)

    # LoRA 组必须存在且非空
    has_lora = any((g.get("name") == "lora") and (len(g["params"]) > 0) for g in groups)
    assert has_lora, "[Self-Check] 'lora' group is empty or missing!"

    # 再次确保 LoRA base 全部冻结（冗余校验，和上面的 assert_no_base_unfrozen 一致）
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
# 2D 归一化（小 batch 友好）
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
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        if (self.gn is None) or (self.C != C) or (self.gn.weight.device != x.device):
            # 只在 C 或 device 变化时重建（默认用 fp32 权重更稳）
            self.gn = nn.GroupNorm(1, C, eps=self.eps, affine=True).to(device=x.device, dtype=torch.float32)
            self.C = C
        # 计算用权重 dtype（fp32），输出再回到输入 dtype
        y = self.gn(x.to(dtype=self.gn.weight.dtype))
        return y.to(dtype=x.dtype)


def make_norm2d(kind: str = "ln2d"):  # 'ln2d' | 'gn'
    if kind == "gn":
        return LazyGroupNorm1()
    return LayerNorm2dNoAffine()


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
    def weight(self):  # 兼容性访问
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

# =========================================================
# 融合模块
# =========================================================
class FiLM(nn.Module):
    """用 cond(DSM/SAR) 的全局统计调制 feat(RGB) —— 适合 C1/C2 低层"""
    def __init__(self, c, r=8):
        super().__init__()
        m = max(8, c//r)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp  = nn.Sequential(nn.Conv2d(c, m, 1), nn.ReLU(True), nn.Conv2d(m, 2*c, 1))
        self.out  = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), GN(c), nn.ReLU(True))
    def forward(self, feat_rgb, cond):
        g = self.pool(cond)
        gamma, beta = self.mlp(g).chunk(2, dim=1)
        y = feat_rgb * (1 + torch.tanh(gamma)) + beta
        return self.out(y)

class TinyCrossAttnStable(nn.Module):
    """稳定 cross：通道归一化 + 深度可分离 3x3 平滑，避免大矩阵乘法。"""
    def __init__(self, c, r=4, kernel=3):
        super().__init__()
        mid = max(8, c//r)
        self.qx = nn.Conv2d(c, mid, 1, bias=False)
        self.ky = nn.Conv2d(c, mid, 1, bias=False)
        self.vy = nn.Conv2d(c, mid, 1, bias=False)
        self.smooth = nn.Conv2d(mid, mid, kernel, padding=kernel//2, groups=mid, bias=False)
        self.proj = nn.Sequential(nn.Conv2d(mid, c, 1, bias=False), GN(c))
    def forward(self, x, y):
        q = F.normalize(self.qx(x), dim=1)
        k = F.normalize(self.ky(y), dim=1)
        sim = q * k
        sim = self.smooth(sim)
        sim = torch.tanh(sim)
        z = self.vy(y) * sim
        return x + self.proj(z)

class RAGateFusion(nn.Module):
    """可靠性门控：像素级选择 x/y；高层可配合 cross 细化。"""
    def __init__(self, c, use_cross=True, gate_temp=1.0):
        super().__init__()
        self.gx = nn.Conv2d(c, 1, 1)
        self.gy = nn.Conv2d(c, 1, 1)
        self.temp = gate_temp
        self.cross = TinyCrossAttnStable(c) if use_cross else None
        self.out = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), GN(c), nn.ReLU(True))
    def forward(self, x, y):
        wx = self.gx(x) / self.temp
        wy = self.gy(y) / self.temp
        w  = torch.softmax(torch.cat([wx, wy], 1), 1)
        z  = w[:, :1] * x + w[:, 1:] * y
        if self.cross is not None:
            z = self.cross(z, y)
        return self.out(z), w[:, :1], w[:, 1:]

class ModalityAwareFusion(nn.Module):
    def __init__(self, c, level, mode='dsm'):
        super().__init__()
        self.mode, self.level = mode.lower(), level
        if self.mode == 'dsm':
            if level <= 2:
                self.block = FiLM(c); self.kind='film'
            else:
                self.block = RAGateFusion(c, use_cross=True, gate_temp=0.7); self.kind='ragate'
        else:  # sar
            use_cross = (level >= 3)
            temp = 1.1 if level == 1 else (1.0 if level == 2 else 0.7)
            self.block = RAGateFusion(c, use_cross=use_cross, gate_temp=temp); self.kind='ragate'
    def forward(self, x_rgb, x_other):
        if self.kind == 'film':
            z = self.block(x_rgb, x_other)
            return z, None, None
        else:
            return self.block(x_rgb, x_other)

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

class WeightedAdd(nn.Module):
    def __init__(self, n=2, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n)); self.eps=eps
    def forward(self, xs: List[torch.Tensor]):
        w = F.relu(self.w); w = w / (w.sum() + self.eps)
        out = 0
        for i, x in enumerate(xs): out += w[i]*x
        return out

class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, rates=(1,6,12,18)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1, bias=False) if r==1 else
            nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False)
            for r in rates
        ])
        # 输出改为 out_ch
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch*len(rates), out_ch, 1, bias=False),
            GN(out_ch),
            nn.ReLU(True)
        )
    def forward(self, x):
        return self.proj(torch.cat([s(x) for s in self.stages], 1))


class UPerNetDecoderPlus(nn.Module):
    def __init__(self, in_channels: Tuple[int,int,int,int], num_classes: int, use_side3: bool = True, fpn_dim: int = 256):
        super().__init__()
        C1,C2,C3,C4 = in_channels
        ppm_out = max(32, C4//4)
        self.ppm = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(b), nn.Conv2d(C4, ppm_out, 1, bias=False), GN(ppm_out), nn.ReLU(True))
            for b in (1,2,3,6)
        ])
        self.aspp = ASPP(C4, ppm_out)
        self.ppm_fuse = nn.Sequential(nn.Conv2d(C4+ppm_out*5, fpn_dim, 1, bias=False), GN(fpn_dim), nn.ReLU(True))

        self.lat4 = nn.Conv2d(fpn_dim, fpn_dim, 1)
        self.lat3 = nn.Conv2d(C3, fpn_dim, 1)
        self.lat2 = nn.Conv2d(C2, fpn_dim, 1)
        self.lat1 = nn.Conv2d(C1, fpn_dim, 1)

        self.wfuse3 = WeightedAdd(2)
        self.wfuse2 = WeightedAdd(2)
        self.wfuse1 = WeightedAdd(2)

        self.fuse3 = DepthwiseSeparableConv(fpn_dim, fpn_dim)
        self.fuse2 = DepthwiseSeparableConv(fpn_dim, fpn_dim)
        self.fuse1 = DepthwiseSeparableConv(fpn_dim, fpn_dim)

        self.out_conv = nn.Sequential(DepthwiseSeparableConv(fpn_dim*4, fpn_dim), nn.Conv2d(fpn_dim, num_classes, 1))
        self.side2 = nn.Conv2d(fpn_dim, num_classes, 1)
        self.use_side3 = bool(use_side3)
        if self.use_side3:
            self.side3 = nn.Conv2d(fpn_dim, num_classes, 1)

    def forward(self, feats: List[torch.Tensor]):
        x4, x3, x2, x1 = feats
        Ht, Wt = x1.shape[-2]*4, x1.shape[-1]*4

        outs = [x4] + [F.interpolate(m(x4), x4.shape[-2:], mode="bilinear", align_corners=False) for m in self.ppm]
        outs += [self.aspp(x4)]
        x4 = self.ppm_fuse(torch.cat(outs, 1))

        p4 = self.lat4(x4)
        p3 = self.wfuse3([F.interpolate(p4, x3.shape[-2:], mode="bilinear", align_corners=False), self.lat3(x3)])
        p2 = self.wfuse2([F.interpolate(p3, x2.shape[-2:], mode="bilinear", align_corners=False), self.lat2(x2)])
        p1 = self.wfuse1([F.interpolate(p2, x1.shape[-2:], mode="bilinear", align_corners=False), self.lat1(x1)])

        p3 = self.fuse3(p3); p2 = self.fuse2(p2); p1 = self.fuse1(p1)

        T = x2.shape[-2:]  # 半分辨率（相对最终输出）
        p4m = F.interpolate(p4, T, mode="bilinear", align_corners=False)
        p3m = F.interpolate(p3, T, mode="bilinear", align_corners=False)
        p2m = F.interpolate(p2, T, mode="bilinear", align_corners=False)
        p1m = F.interpolate(p1, T, mode="bilinear", align_corners=False)

        # 在中等分辨率上 concat -> out_conv
        out_mid = self.out_conv(torch.cat([p1m, p2m, p3m, p4m], dim=1))  # [B, num_classes, *T]
        # 再一次性上采样到最终输出分辨率
        out = F.interpolate(out_mid, (Ht, Wt), mode="bilinear", align_corners=False)

        # 辅头维持与原逻辑一致（先在各自层出，再上到最终输出分辨率）
        side2 = F.interpolate(self.side2(p2), (Ht, Wt), mode="bilinear", align_corners=False)
        if self.use_side3:
            side3 = F.interpolate(self.side3(p3), (Ht, Wt), mode="bilinear", align_corners=False)
        else:
            side3 = torch.zeros_like(out)

        return out, side2, side3

# =========================================================
# Conv-Adapter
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


class AdapterConv_SharedUp(nn.Module):
    """
    升级版 Conv-Adapter： Norm2d → 1x1 降维(C→r) → DW-3x3 → PW-1x1 → GELU → StageShared 1x1 升维(r→C_stage, zero-init) → 双门控残差: x + [sigmoid(g1)*tanh(g2)] * z
    说明：
    - DW-3x3（深度卷积）引入局部空间信息，几乎不增参；
    - 双门控在训练前期更稳，后期表达更强；
    - 仍保持 up 层零初始化与残差微扰特性。
    """
    def __init__(self, r: int, shared_up: StageSharedUpConv, norm2d_kind: str = 'ln2d'):
        super().__init__()
        self.norm = make_norm2d(norm2d_kind)
        self.down: nn.Conv2d | None = None   # 懒创建(C->r)
        self.r = int(r)
        self.shared_up = shared_up
        # 中间轻量卷积：DW 3x3 + PW 1x1
        self.dw = None   # 懒创建，确保与 down 的 dtype/device 对齐
        self.pw = None
        self._c_in: int | None = None

        # 双门控参数：训练早期数值更稳
        self.g1 = nn.Parameter(torch.tensor(0.0))   # 用 sigmoid
        self.g2 = nn.Parameter(torch.tensor(0.05))  # 用 tanh

    def _ensure_proj(self, x: torch.Tensor):
        C = x.shape[1]
        need = (self.down is None) or (self._c_in != C) or (self.down.weight.device != x.device)
        if need:
            # 计算权重统一用 fp32，更稳；输出再转回输入 dtype
            self.down = nn.Conv2d(C, self.r, kernel_size=1, bias=False).to(device=x.device, dtype=torch.float32)
            self.dw   = nn.Conv2d(self.r, self.r, kernel_size=3, padding=1, groups=self.r, bias=False).to(device=x.device, dtype=torch.float32)
            self.pw   = nn.Conv2d(self.r, self.r, kernel_size=1, bias=False).to(device=x.device, dtype=torch.float32)
            self._c_in = C

    def forward(self, x: torch.Tensor):
        # 归一化
        a = self.norm(x)
        # 懒创建投影
        self._ensure_proj(a)

        # 降维 & 轻量空间建模
        z = self.down(a.to(dtype=self.down.weight.dtype))
        z = self.dw(z)
        z = self.pw(z)
        z = F.gelu(z)

        # 共享 up（zero-init）并回到输入 dtype
        z = self.shared_up(z, target_c=x.shape[1]).to(dtype=x.dtype)

        # 双门控：sigmoid(g1) * tanh(g2)
        gate = torch.sigmoid(self.g1) * torch.tanh(self.g2)
        gate = gate.to(dtype=x.dtype)

        return x + gate * z



class DualAdapterPrePostBlock(nn.Module):
    """给 trunk 的单个 block 增加 pre 与 post 两个注入点（卷积版 Adapter）"""
    def __init__(self, blk: nn.Module, r_pre: int, r_post: int,
                 shared_up_pre: StageSharedUpConv | None,
                 shared_up_post: StageSharedUpConv | None,
                 enable_pre: bool = True, enable_post: bool = True,
                 norm2d_kind: str = 'ln2d'):
        super().__init__()
        self.blk = blk
        for p in self.blk.parameters(): p.requires_grad = False
        self.enable_pre  = bool(enable_pre)
        self.enable_post = bool(enable_post)
        self.adp_pre  = AdapterConv_SharedUp(r_pre,  shared_up_pre,  norm2d_kind) if (self.enable_pre  and shared_up_pre  is not None) else None
        self.adp_post = AdapterConv_SharedUp(r_post, shared_up_post, norm2d_kind) if (self.enable_post and shared_up_post is not None) else None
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
                B,N,C = t.shape
                H,W = 1, int(N); area = N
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
       组合策略：C1/C2 = last2，C3/C4 = every2(后半段隔一个)。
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

    # 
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

    #---------- block 启用规则 ----------

    def _enable_for_block(si, bi, lo, hi):
        """
        si: stage idx (0..3), bi: block idx, lo/hi: 当前stage的首末block索引
        规则：四个 stage 都用 every2（仅后半段隔一个 block 注入）
        pre：命中的 block 开
        post：命中的 block 开 + stage 末固定开
        """
        mid = (lo + hi) // 2
        in_late = (bi >= mid)
        every2  = ((bi - mid) % 2 == 0)
        hit = (in_late and every2)
        enable_pre  = hit
        enable_post = hit or (bi == hi)
        return enable_pre, enable_post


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
                )
            )
    trunk.blocks = nn.Sequential(*new_blocks)
    print(f"[StageDetect] stage_last={stage_last}  ranges={ranges}  Cstage={C_stages}")
    return trunk, ranges, C_stages
#====================================================
#       自动注入 LoRA 到 trunk 的 Q/K/V
#===================================================
def _looks_like_qkv(name: str):
    n = name.lower()
    # 
    return (("q" in n or "k" in n or "v" in n) and ("proj" in n or "to_" in n or n.endswith("q") or n.endswith("k") or n.endswith("v"))) \
           or ("qkv" in n)

def _looks_like_qkv_child(child_name: str) -> bool:
    n = child_name.lower()
    # q, k, v, qproj/q_proj, to_q/to_k/to_v, qkv
    return bool(re.fullmatch(r"(q(_?proj)?|k(_?proj)?|v(_?proj)?|to_[qkv]|qkv)", n))

def inject_lora_to_trunk_qkv(trunk: nn.Module, rank=4, alpha=None, dropout=0.0, verbose=True):
    targets = []
    for parent_full_name, parent in trunk.named_modules():
        # 
        if parent.__class__.__name__.lower().startswith("lora"):
            continue
        for child_name, child in parent.named_children():
            if not _looks_like_qkv_child(child_name):
                continue
            # 
            if child.__class__.__name__.lower().startswith("lora"):
                continue
            # —— trunk 已被冻结 ——  

            # 仅包 Linear 或 1x1 Conv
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
# SAM2 编码器（带 Conv-Adapter ）
# =========================================================
class SAM2DualAdapterEncoder(nn.Module):
    def __init__(self, checkpoint_path=None, config_name='sam2_hiera_tiny',
                 adapter_r_pre=(16,16,32,32), adapter_r_post=(8,16,16,16),
                 sample_hw=(256,256), norm2d_kind: str = 'ln2d',
                 lora_rank_qkv: int = 0, lora_alpha: float | None = None, lora_dropout: float = 0.0):
        super().__init__()
        m = build_sam2(config_name, checkpoint_path) if checkpoint_path else build_sam2(config_name)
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
# main
# =========================================================
class SAM2UPerNetPlus(nn.Module):
    def __init__(self, checkpoint_path=None, config_name='sam2_hiera_tiny',
                 num_classes: int = 6,
                 pair_mode: str = 'dsm', sar_in_ch: int = 1,
                 adapter_r_pre=(16,16,32,32), adapter_r_post=(8,16,16,16),
                 use_side3: bool = True, fpn_dim: int = 256,
                 sample_hw=(256,256), norm2d_kind: str = 'ln2d',
                 lora_rank_qkv: int = 0, lora_alpha: float | None = None, lora_dropout: float = 0.0):
        super().__init__()
        self.backbone = SAM2DualAdapterEncoder(
            checkpoint_path=checkpoint_path, config_name=config_name,
            adapter_r_pre=adapter_r_pre, adapter_r_post=adapter_r_post,
            sample_hw=sample_hw, norm2d_kind=norm2d_kind,
            lora_rank_qkv=lora_rank_qkv, lora_alpha=lora_alpha, lora_dropout=lora_dropout
        )

        # ---- ----
        with torch.no_grad():
            dev = next(self.backbone.parameters()).device if len(list(self.backbone.parameters())) else torch.device("cpu")
            dummy = torch.zeros(1, 3, sample_hw[0], sample_hw[1], device=dev)
            _ = self.backbone.encode(dummy, branch="rgb")    #  _maybe_cache_channels
        # -----------------------------------------------

        C1, C2, C3, C4 = self.backbone.channels

        self.pair_mode = pair_mode.lower()
        if self.pair_mode == 'sar':
            self.sar_stem = SARStem(sar_in_ch, 3)
        # 四尺度模态自适应融合
        self.f1 = ModalityAwareFusion(C1, 1, mode=self.pair_mode)
        self.f2 = ModalityAwareFusion(C2, 2, mode=self.pair_mode)
        self.f3 = ModalityAwareFusion(C3, 3, mode=self.pair_mode)
        self.f4 = ModalityAwareFusion(C4, 4, mode=self.pair_mode)
        self.decoder = UPerNetDecoderPlus((C1, C2, C3, C4), num_classes=num_classes, use_side3=use_side3, fpn_dim=fpn_dim)

    def forward(self, rgb: torch.Tensor, other: torch.Tensor):
        if self.pair_mode == 'sar':
            other = self.sar_stem(other)
        x1_r,x2_r,x3_r,x4_r = self.backbone.encode(rgb,   branch="rgb")
        x1_o,x2_o,x3_o,x4_o = self.backbone.encode(other, branch="dsm")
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
            if any(k in lname for k in ["adapter", "adp_pre", "adp_post", "decoder", "fuse", "film", "ragate",
                            "aspp","ppm","weightedadd","upsample","side","head","refine","boundary", "lora"]):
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

            # 先把 trunk 的主干 blk 全关
            for b in blocks:
                if hasattr(b, "blk"):
                    for p in b.blk.parameters():
                        p.requires_grad = False

            n = len(blocks)
            start = max(0, n - last_n_blocks)

            # 打开最后 N 个 block
            for i in range(start, n):
                self._set_requires_grad(blocks[i], True)

            # adp_pre / adp_post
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
        # ---- quick sanity print ----
        open_blk = []
        blocks = getattr(self.backbone.trunk, "blocks", None)
        if blocks is not None:
            for i, b in enumerate(blocks):
                # 只要 blk 里存在非 norm/非 LoRA 且 requires_grad=True 的参数才算“整块开”
                any_main = False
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



        # ===  ===
        # 
        # === 
        for m in self.modules():
            if isinstance(m, LoRALinear):
                # 强制锁回 base
                if hasattr(m.base, "weight") and m.base.weight is not None:
                    m.base.weight.requires_grad = False
                if hasattr(m.base, "bias") and m.base.bias is not None:
                    m.base.bias.requires_grad = False
                # 只开 LoRA
                m.lora_A.requires_grad = True
                m.lora_B.requires_grad = True

            elif isinstance(m, LoRAConv1x1):
                if hasattr(m.base, "weight") and m.base.weight is not None:
                    m.base.weight.requires_grad = False
                if hasattr(m.base, "bias") and m.base.bias is not None:
                    m.base.bias.requires_grad = False
                m.lora_A.requires_grad = True
                m.lora_B.requires_grad = True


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

        seen = set()  # 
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
                # LoRA：直接拿本模块的（非递归即可，A/B 都在当前层）
                for pn, p in m.named_parameters(recurse=False):
                    if p.requires_grad:
                        _add_param("lora", p)
                continue

            if is_adapter_mod:
                # Adapter：必须递归，把 down/up 也加上
                for pn, p in m.named_parameters(recurse=True):
                    if not p.requires_grad: 
                        continue
                    _add_param("adapter_nowd" if no_wd(p, pn) else "adapter", p)
                continue

            # 其他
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
# Quick test
# =========================================================

if __name__ == "__main__":
    pair_mode = "dsm"   # or 'sar'
    num_classes = 6
    ckpt = r'C:\Users\Lenovo\Desktop\SAM2-UNet-main\sam2_configs\checkpoints\sam2\sam2_hiera_tiny.pt'
    cfg  = r'C:\Users\Lenovo\Desktop\SAM2-UNet-main\sam2_configs\sam2_hiera_t.yaml'
    finetune_mode = "adapter_ln"
    sar_in_ch = 1

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SAM2UPerNetPlus(
        checkpoint_path=ckpt,
        config_name=cfg,
        num_classes=num_classes,
        pair_mode=pair_mode,
        sar_in_ch=sar_in_ch,
        adapter_r_pre=(16,16,32,32),
        adapter_r_post=(8,16,16,16),
        use_side3=False,
        fpn_dim=256,
        sample_hw=(512,512),
        norm2d_kind='gn',   # 
        lora_rank_qkv=4,     # or 8
        lora_alpha=8,        # 
        lora_dropout=0.0
    ).to(device)

    n_lora = sum(1 for _, m in model.backbone.trunk.named_modules()
                 if isinstance(m, (LoRALinear, LoRAConv1x1)))
    print("[Sanity] LoRA modules in trunk:", n_lora)

    # === 应用微调策略 ===
    model.apply_finetune_mode(finetune_mode)

    # ===确保所有 LoRA base 权重已冻结 ===
    assert_no_base_unfrozen(model)

    # === 检查参数分组，确认 LoRA 组非空，且 base 不会被训练 ===
    sanity_param_groups(model, verbose=True)

    # 可视化当前可训练参数（应不再出现 qkv.base.* 等 base 项）
    print(model.trainable_summary())

    # 一次前向
    B, H, W = 1, 512, 512
    rgb   = torch.randn(B, 3, H, W, device=device)
    other = torch.randn(B, 3 if pair_mode=='dsm' else sar_in_ch, H, W, device=device)

    model.eval()
    with torch.no_grad():
        out, side2, side3 = model(rgb, other)
    print(f"Main out shape : {tuple(out.shape)}")
    print(f"Side2 shape    : {tuple(side2.shape)}")
    print(f"Side3 shape    : {tuple(side3.shape)}")

