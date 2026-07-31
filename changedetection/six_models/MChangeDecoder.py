##########################################################
import torch
import torch.nn as nn
import torch.nn.functional as F
from classification.models.vmamba import VSSBlock, Permute


class ChangeDecoder(nn.Module):
    def __init__(self, encoder_dims, channel_first, norm_layer, ssm_act_layer, mlp_act_layer, **kwargs):
        super(ChangeDecoder, self).__init__()

        # =========================
        # Stage 4
        # =========================
        self.st_block_41 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-1] * 6, out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_42 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-1], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_43 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-1], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )

        # =========================
        # Stage 3
        # =========================
        self.st_block_31 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-2] * 6, out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_32 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-2], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_33 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-2], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )

        # =========================
        # Stage 2
        # =========================
        self.st_block_21 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-3] * 6, out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_22 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-3], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_23 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-3], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )

        # =========================
        # Stage 1
        # =========================
        self.st_block_11 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-4] * 6, out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_12 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-4], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )
        self.st_block_13 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=encoder_dims[-4], out_channels=128),
            Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
            VSSBlock(
                hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'],
                mlp_act_layer=mlp_act_layer, mlp_drop_rate=kwargs['mlp_drop_rate'],
                gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']
            ),
            Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
        )

        # fuse
        self.fuse_layer_4 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=128 * (1 + 6 + 6), out_channels=128),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.fuse_layer_3 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=128 * (1 + 6 + 6), out_channels=128),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.fuse_layer_2 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=128 * (1 + 6 + 6), out_channels=128),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.fuse_layer_1 = nn.Sequential(
            nn.Conv2d(kernel_size=1, in_channels=128 * (1 + 6 + 6), out_channels=128),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # smooth
        self.smooth_layer_3 = ResBlock(in_channels=128, out_channels=128, stride=1)
        self.smooth_layer_2 = ResBlock(in_channels=128, out_channels=128, stride=1)
        self.smooth_layer_1 = ResBlock(in_channels=128, out_channels=128, stride=1)

    def _upsample_add(self, x, y):
        _, _, H, W = y.size()
        return F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False) + y

    def _build_h_tensor(self, feats):
        # feats: list of [B, C, H, W]
        B, C, H, W = feats[0].shape
        device = feats[0].device
        dtype = feats[0].dtype
        out = torch.empty(B, C, len(feats) * H, W, device=device, dtype=dtype)
        for i, f in enumerate(feats):
            out[:, :, i * H:(i + 1) * H, :] = f
        return out

    def _build_w_tensor(self, feats):
        B, C, H, W = feats[0].shape
        device = feats[0].device
        dtype = feats[0].dtype
        out = torch.empty(B, C, H, len(feats) * W, device=device, dtype=dtype)
        for i, f in enumerate(feats):
            out[:, :, :, i * W:(i + 1) * W] = f
        return out

    def _split_h_to_channel(self, x, H, num_t=6):
        parts = [x[:, :, i * H:(i + 1) * H, :] for i in range(num_t)]
        return torch.cat(parts, dim=1)

    def _split_w_to_channel(self, x, W, num_t=6):
        parts = [x[:, :, :, i * W:(i + 1) * W] for i in range(num_t)]
        return torch.cat(parts, dim=1)

    def forward(self, feat_t1, feat_t2, feat_t3, feat_t4, feat_t5, feat_t6):
        feat_1_1, feat_1_2, feat_1_3, feat_1_4 = feat_t1
        feat_2_1, feat_2_2, feat_2_3, feat_2_4 = feat_t2
        feat_3_1, feat_3_2, feat_3_3, feat_3_4 = feat_t3
        feat_4_1, feat_4_2, feat_4_3, feat_4_4 = feat_t4
        feat_5_1, feat_5_2, feat_5_3, feat_5_4 = feat_t5
        feat_6_1, feat_6_2, feat_6_3, feat_6_4 = feat_t6

        # =========================
        # Stage I (level 4)
        # =========================
        feats4 = [feat_1_4, feat_2_4, feat_3_4, feat_4_4, feat_5_4, feat_6_4]
        p41 = self.st_block_41(torch.cat(feats4, dim=1))

        B, C, H, W = feat_1_4.size()
        ct_tensor_42 = self._build_h_tensor(list(reversed(feats4)))
        p42 = self.st_block_42(ct_tensor_42)

        ct_tensor_43 = self._build_w_tensor(feats4)
        p43 = self.st_block_43(ct_tensor_43)

        p42 = self._split_h_to_channel(p42, H, num_t=6)
        p43 = self._split_w_to_channel(p43, W, num_t=6)

        p4 = self.fuse_layer_4(torch.cat([p41, p42, p43], dim=1))

        # =========================
        # Stage II (level 3)
        # =========================
        feats3 = [feat_1_3, feat_2_3, feat_3_3, feat_4_3, feat_5_3, feat_6_3]
        p31 = self.st_block_31(torch.cat(feats3, dim=1))

        B, C, H, W = feat_1_3.size()
        ct_tensor_32 = self._build_h_tensor(list(reversed(feats3)))
        p32 = self.st_block_32(ct_tensor_32)

        ct_tensor_33 = self._build_w_tensor(feats3)
        p33 = self.st_block_33(ct_tensor_33)

        p32 = self._split_h_to_channel(p32, H, num_t=6)
        p33 = self._split_w_to_channel(p33, W, num_t=6)

        p3 = self.fuse_layer_3(torch.cat([p31, p32, p33], dim=1))
        p3 = self._upsample_add(p4, p3)
        p3 = self.smooth_layer_3(p3)

        # =========================
        # Stage III (level 2)
        # =========================
        feats2 = [feat_1_2, feat_2_2, feat_3_2, feat_4_2, feat_5_2, feat_6_2]
        p21 = self.st_block_21(torch.cat(feats2, dim=1))

        B, C, H, W = feat_1_2.size()
        ct_tensor_22 = self._build_h_tensor(list(reversed(feats2)))
        p22 = self.st_block_22(ct_tensor_22)

        ct_tensor_23 = self._build_w_tensor(feats2)
        p23 = self.st_block_23(ct_tensor_23)

        p22 = self._split_h_to_channel(p22, H, num_t=6)
        p23 = self._split_w_to_channel(p23, W, num_t=6)

        p2 = self.fuse_layer_2(torch.cat([p21, p22, p23], dim=1))
        p2 = self._upsample_add(p3, p2)
        p2 = self.smooth_layer_2(p2)

        # =========================
        # Stage IV (level 1)
        # =========================
        feats1 = [feat_1_1, feat_2_1, feat_3_1, feat_4_1, feat_5_1, feat_6_1]
        p11 = self.st_block_11(torch.cat(feats1, dim=1))

        B, C, H, W = feat_1_1.size()
        ct_tensor_12 = self._build_h_tensor(list(reversed(feats1)))
        p12 = self.st_block_12(ct_tensor_12)

        ct_tensor_13 = self._build_w_tensor(feats1)
        p13 = self.st_block_13(ct_tensor_13)

        p12 = self._split_h_to_channel(p12, H, num_t=6)
        p13 = self._split_w_to_channel(p13, W, num_t=6)

        p1 = self.fuse_layer_1(torch.cat([p11, p12, p13], dim=1))
        p1 = self._upsample_add(p2, p1)
        p1 = self.smooth_layer_1(p1)

        return p1


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out