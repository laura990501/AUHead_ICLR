import torch
import torch.nn as nn
from diffusers import ConfigMixin, ModelMixin
import torch.nn.functional as F
from einops import rearrange
from typing import Tuple



# --------- 小工具 ----------
def zero_module(module: nn.Module) -> nn.Module:
    """
    将一个模块的全部参数置零并返回该模块。
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


# --------- 主网络 ----------
class LmkProjModel(ModelMixin, ConfigMixin):
    """
    把 landmark 序列特征 [B, F, S, C=3, 512, 512] → token 嵌入 [B, F, 320, 768]
    B  = batch_size
    F  = video_length / 采样帧数 (例如 14)
    S  = seq_len (例如 5)
    C  = 输入通道数 (RGB=3)
    320 = S * 8 * 8
    768 = 嵌入维度
    """

    def __init__(
        self,
        seq_len: int = 5,
        in_channels: int = 3,
        block_out_channels: Tuple[int, ...] = (16, 32, 64, 128, 256, 512, 768),
        token_dim: int = 320,   # S * 8 * 8
        embed_dim: int = 768,   # 最终通道数
    ):
        super().__init__()

        self.seq_len = seq_len
        self.token_dim = token_dim
        self.embed_dim = embed_dim

        # ------------------------------
        # 1) 减少分辨率: 512 → 8 (共 6 次 stride=2)
        # 2) 通道数逐步增加，最终得到 768
        # ------------------------------
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1)

        self.blocks = nn.ModuleList()
        for i in range(len(block_out_channels) - 1):
            cin = block_out_channels[i]
            cout = block_out_channels[i + 1]
            self.blocks.append(nn.Conv2d(cin, cin, kernel_size=3, padding=1))
            self.blocks.append(nn.Conv2d(cin, cout, kernel_size=3, padding=1, stride=2))

        self.conv_out = zero_module(nn.Conv2d(block_out_channels[-1],
                                              block_out_channels[-1],
                                              kernel_size=3, padding=1))

            # ---------- 便捷属性 ----------
    @property
    def device(self):
        # 返回模型当前所在设备
        return next(self.parameters()).device

    @property
    def dtype(self):
        # 返回模型当前参数的数据类型
        return next(self.parameters()).dtype

    # ---------- 语法糖 ----------
    def tp(self, device="cpu", dtype=torch.float32):
        """
        简写：model.tp(device="cuda", dtype=torch.float16)
        等价于 model.to(device=device, dtype=dtype) ，并返回自己
        """
        return self.to(device=device, dtype=dtype)


    def forward(self, lmk_imgs: torch.Tensor) -> torch.Tensor:

        b, f, s, c, h, w = lmk_imgs.shape     # ← 全部小写
        assert s == self.seq_len, f"期望 seq_len={self.seq_len}, 但输入为 {s}"

        # 展平成 (b*f*s, c, h, w)
        x = rearrange(lmk_imgs, "b f s c h w -> (b f s) c h w")

        x = F.silu(self.conv_in(x))           # 这里的 F 仍然是 torch.nn.functional
        for block in self.blocks:
            x = F.silu(block(x))

        x = self.conv_out(x)                  # (b*f*s, 768, 8, 8)
        x = rearrange(x, "(b f s) c h w -> b f s c h w", b=b, f=f, s=s)

        x = rearrange(x, "b f s c h w -> b f c (s h w)")   # [b, f, 768, 320]
        tokens = x.permute(0, 1, 3, 2).contiguous()        # [b, f, 320, 768]
        return tokens



# --------- 调试主函数 ----------
def main():
    # 1. 创建随机数据，模拟输入：B=1, F=14, S=5, C=3, H=512, W=512
    input_tensor = torch.randn(1, 14, 5, 3, 512, 512).to(device="cuda", dtype=torch.float16)

    # 2. 实例化模型
    model = LmkProjModel(
        seq_len=5,
        in_channels=3,
        block_out_channels=(16, 32, 64, 128, 256, 512, 768)
    ).to(device="cuda", dtype=torch.float16)

    # 3. 执行前向传播
    output = model(input_tensor)

    # 4. 打印输出形状
    print(f"输出形状: {output.shape}")


if __name__ == "__main__":
    main()
