import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from diffusers import ModelMixin, ConfigMixin

class AuProjModel(ModelMixin, ConfigMixin):
    def __init__(
        self,
        seq_len=5,
        channels=24,
        intermediate_dim=512,
        output_dim=768,
        context_tokens=32,
    ):
        super().__init__()

        # 注册这些参数到 config.json（用于 from_pretrained()）
        self.register_to_config(
            seq_len=seq_len,
            channels=channels,
            intermediate_dim=intermediate_dim,
            output_dim=output_dim,
            context_tokens=context_tokens,
        )

        self.seq_len = seq_len
        self.channels = channels
        self.intermediate_dim = intermediate_dim
        self.output_dim = output_dim
        self.context_tokens = context_tokens

        self.proj1 = nn.Linear(channels, intermediate_dim)
        self.proj2 = nn.Linear(seq_len * intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)
        self.norm = nn.LayerNorm(output_dim)

        # 可选初始化
        nn.init.zeros_(self.proj3.weight)
        nn.init.zeros_(self.proj3.bias)

    def forward(self, au_embeds):
        """
        au_embeds: [batch_size, video_length, seq_len, channels]
        returns: [batch_size, video_length, context_tokens, output_dim]
        """
        bz, f, s, c = au_embeds.shape

        x = self.proj1(au_embeds)
        x = F.relu(x)
        x = x.view(bz, f, s * self.intermediate_dim)
        x = self.proj2(x)
        x = F.relu(x)
        x = self.proj3(x)
        x = x.view(bz, f, self.context_tokens, self.output_dim)
        context_tokens = self.norm(x)

        return context_tokens

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype




# import torch
# from diffusers import ModelMixin
# from einops import rearrange
# from torch import nn
# import torch.nn.functional as F

# class AuProjModel(ModelMixin):
#     def __init__(
#         self,
#         seq_len=5,  # 采样的序列长度
#         # blocks=12,  # 可能用于分块处理
#         channels=24,  # 目标嵌入维度
#         intermediate_dim=512,  # 中间隐藏层
#         output_dim=768,  # 最终输出维度
#         context_tokens=32,  # 生成的 token 数量
#         # n_sample_frames=16,  # 目标时间步长
#     ):
#         super().__init__()

#         self.seq_len = seq_len
#         # self.blocks = blocks
#         self.channels = channels
#         # 这里的 input_dim = seq_len * channels = 5 * 24 = 120
#         self.input_dim = seq_len * channels
        
#         print(f"Initializing AuProjModel with seq_len={seq_len}, channels={channels}, input_dim={seq_len*channels}")
#         self.intermediate_dim = intermediate_dim
#         self.output_dim = output_dim
#         self.context_tokens = context_tokens
#         # self.n_sample_frames = n_sample_frames

#         # 定义三层全连接网络，将 input_dim -> intermediate_dim -> (context_tokens*output_dim)
#         self.proj1 = nn.Linear(self.input_dim, intermediate_dim)
#         self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
#         self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)

#         self.norm = nn.LayerNorm(output_dim)

#         # # 在这里进行 0 初始化
#         # nn.init.zeros_(self.proj1.weight)
#         # nn.init.zeros_(self.proj1.bias)
#         # nn.init.zeros_(self.proj2.weight)
#         # nn.init.zeros_(self.proj2.bias)
#         nn.init.zeros_(self.proj3.weight)
#         nn.init.zeros_(self.proj3.bias)

#     def forward(self, au_embeds):
#         """
#         参数:
#             au_embeds: 形状 [batch_size, video_length, seq_len, 24]
#                        例如 [2, 14, 5, 24]

#         返回:
#             context_tokens: 形状 [batch_size, video_length, context_tokens, output_dim]
#                             例如 [2, 14, 32, 768]
#         """
        
#         # 1) 先记录 video_length 维度，以便最后还原形状
#         video_length = au_embeds.shape[1]  # e.g. 14

#         # 2) 合并 batch_size 和 video_length 两个维度，方便后续做线性映射
#         #    [bz, f, w, c] -> [bz*f, w, c]，假设 bz=2, f=14 -> bz*f=28
#         #    原 [2, 14, 5, 24] -> [28, 5, 24]
#         au_embeds = rearrange(au_embeds, "bz f w c -> (bz f) w c")

#         # 3) 展平 seq_len 和 channels: [28, 5, 24] -> [28, 5*24] = [28, 120]
#         batch_size, w, c = au_embeds.shape  # batch_size=28, w=5, c=24
#         au_embeds = au_embeds.view(batch_size, w * c)

#         # 4) 依次通过三层线性映射 + ReLU
#         au_embeds = torch.relu(self.proj1(au_embeds))  # [28, 512]
#         au_embeds = torch.relu(self.proj2(au_embeds))  # [28, 512]
        
#         # 5) 最后一层投影到 (context_tokens * output_dim)，再 reshape
#         #    例如 context_tokens=32, output_dim=768 -> 32*768=24576
#         context_tokens = self.proj3(au_embeds)           # [28, 24576]
#         context_tokens = context_tokens.reshape(
#             batch_size, self.context_tokens, self.output_dim
#         )  # [28, 32, 768]

#         # 6) LayerNorm
#         context_tokens = self.norm(context_tokens)        # [28, 32, 768]

#         # 7) 恢复 (bz*f) -> (bz, f)，得到 [2, 14, 32, 768]
#         context_tokens = rearrange(
#             context_tokens, "(bz f) m c -> bz f m c", f=video_length
#         )
        
#         return context_tokens

# -----------------------
# 测试一下:
# if __name__ == "__main__":
#     # 假设 au_embeds 的形状是 [2, 14, 5, 24]
#     dummy_au = torch.randn(2, 14, 5, 24)
    
#     model = AuProjModel(seq_len=5, channels=24, intermediate_dim=512, output_dim=768, context_tokens=32)
#     out = model(dummy_au)
    
#     print("输入形状:", dummy_au.shape)   # [2, 14, 5, 24]
#     print("输出形状:", out.shape)        # [2, 14, 32, 768]