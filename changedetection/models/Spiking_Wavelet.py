import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward, DWTInverse
from classification.models.vmamba import VSSBlock, Permute
from einops import rearrange
from timm.models.layers import trunc_normal_


class MSAttention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0., bias=True):
        super(MSAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_conv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_conv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out) + x

        return out


class SSL(nn.Module):
    def __init__(self, encoder_dims, channel_first, norm_layer, ssm_act_layer, mlp_act_layer, img_size, **kwargs):
        super(SSL, self).__init__()

        self.st_block_mamba = nn.Sequential(
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(hidden_dim=encoder_dims, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                     ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                     ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                     ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                     ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                     forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'], mlp_act_layer=mlp_act_layer,
                     mlp_drop_rate=kwargs['mlp_drop_rate'],
                     gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )

        self.conv_ylh = nn.Conv2d(encoder_dims, encoder_dims, kernel_size=3, padding=1, groups=encoder_dims, bias=False)
        self.conv_yhl = nn.Conv2d(encoder_dims, encoder_dims, kernel_size=3, padding=1, groups=encoder_dims, bias=False)
        self.conv_yhh = nn.Conv2d(encoder_dims, encoder_dims, kernel_size=3, padding=1, groups=encoder_dims, bias=False)

        self.dynamic_pos_embed = nn.Conv2d(encoder_dims, encoder_dims, kernel_size=1)
        self.st_block_trans = MSAttention(dim=encoder_dims*4, num_heads=8)
        self.gelu = nn.GELU()

        self.aa = DWTForward(J=1, mode='zero', wave='db3').cuda()
        self.ifm = DWTInverse(wave='db3', mode='zero').cuda()

    def forward(self, x):

        x = x + self.dynamic_pos_embed(x)
        x1 = self.st_block_mamba(x)

        yl, yh = self.aa(x)
        yh_out = yh[0]

        ylh = self.conv_ylh(yh_out[:, :, 0, :, :])
        yhl = self.conv_yhl(yh_out[:, :, 1, :, :])
        yhh = self.conv_yhh(yh_out[:, :, 2, :, :])

        y = torch.cat([yl, ylh, yhl, yhh], dim=1)
        y = self.st_block_trans(y)

        # 从 y 中提取 yl, ylh, yhl, yhh
        h_y = yl.shape[1]
        re_yl = y[:, :h_y, :, :]  # 提取 yl
        re_ylh = y[:, h_y:2*h_y, :, :]  # 提取 ylh
        re_yhl = y[:, 2*h_y:3*h_y, :, :]  # 提取 yhl
        re_yhh = y[:, 3*h_y:, :, :]  # 提取 yhh

        re_yh = [torch.stack((re_ylh, re_yhl, re_yhh), dim=2)]
        y = self.ifm((re_yl, re_yh)) + x1

        y = self.gelu(y)

        return y
