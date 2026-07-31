###################################################################################
import torch
import torch.nn.functional as F

import torch
import torch.nn as nn
from changedetection.models.Mamba_backbone import Backbone_VSSM
from classification.models.vmamba import VSSM, LayerNorm2d, VSSBlock, Permute
import os
import time
import math
import copy
from functools import partial
from typing import Optional, Callable, Any
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_
from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count, parameter_count
from changedetection.six_models.MChangeDecoder import ChangeDecoder
from changedetection.models.SemanticDecoder import SemanticDecoder


class STMambaSCD(nn.Module):
    def __init__(self, output_cd, output_clf, pretrained, **kwargs):
        super(STMambaSCD, self).__init__()
        self.encoder = Backbone_VSSM(out_indices=(0, 1, 2, 3), pretrained=pretrained, **kwargs)

        _NORMLAYERS = dict(
            ln=nn.LayerNorm,
            ln2d=LayerNorm2d,
            bn=nn.BatchNorm2d,
        )

        _ACTLAYERS = dict(
            silu=nn.SiLU,
            gelu=nn.GELU,
            relu=nn.ReLU,
            sigmoid=nn.Sigmoid,
        )

        self.channel_first = self.encoder.channel_first
        print(f"channel_first: {self.channel_first}")

        norm_layer: nn.Module = _NORMLAYERS.get(kwargs['norm_layer'].lower(), None)
        ssm_act_layer: nn.Module = _ACTLAYERS.get(kwargs['ssm_act_layer'].lower(), None)
        mlp_act_layer: nn.Module = _ACTLAYERS.get(kwargs['mlp_act_layer'].lower(), None)

        clean_kwargs = {k: v for k, v in kwargs.items() if k not in ['norm_layer', 'ssm_act_layer', 'mlp_act_layer']}

        # 注意：
        # 这里假设你的 ChangeDecoder 已经被你同步修改为支持 6 时相输入
        self.decoder_bcd = ChangeDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )

        self.decoder_T1 = SemanticDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )
        self.decoder_T2 = SemanticDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )
        self.decoder_T3 = SemanticDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )
        self.decoder_T4 = SemanticDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )
        self.decoder_T5 = SemanticDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )
        self.decoder_T6 = SemanticDecoder(
            encoder_dims=self.encoder.dims,
            channel_first=self.encoder.channel_first,
            norm_layer=norm_layer,
            ssm_act_layer=ssm_act_layer,
            mlp_act_layer=mlp_act_layer,
            **clean_kwargs
        )

        self.main_clf_cd = nn.Conv2d(in_channels=128, out_channels=output_cd, kernel_size=1)
        self.aux_clf = nn.Conv2d(in_channels=128, out_channels=output_clf, kernel_size=1)

    def forward(self, img_1, img_2, img_3, img_4, img_5, img_6):
        # Encoder
        features_1 = self.encoder(img_1)
        features_2 = self.encoder(img_2)
        features_3 = self.encoder(img_3)
        features_4 = self.encoder(img_4)
        features_5 = self.encoder(img_5)
        features_6 = self.encoder(img_6)

        # BCD decoder
        # 注意：这里要求 ChangeDecoder.forward 已支持 6 个输入
        output_bcd = self.decoder_bcd(
            features_1, features_2, features_3,
            features_4, features_5, features_6
        )

        # Semantic decoders
        output_T1 = self.decoder_T1(features_1)
        output_T2 = self.decoder_T2(features_2)
        output_T3 = self.decoder_T3(features_3)
        output_T4 = self.decoder_T4(features_4)
        output_T5 = self.decoder_T5(features_5)
        output_T6 = self.decoder_T6(features_6)

        # Classification heads
        output_bcd = self.main_clf_cd(output_bcd)
        output_bcd = F.interpolate(output_bcd, size=img_6.size()[-2:], mode='bilinear', align_corners=False)

        output_T1 = self.aux_clf(output_T1)
        output_T1 = F.interpolate(output_T1, size=img_1.size()[-2:], mode='bilinear', align_corners=False)

        output_T2 = self.aux_clf(output_T2)
        output_T2 = F.interpolate(output_T2, size=img_2.size()[-2:], mode='bilinear', align_corners=False)

        output_T3 = self.aux_clf(output_T3)
        output_T3 = F.interpolate(output_T3, size=img_3.size()[-2:], mode='bilinear', align_corners=False)

        output_T4 = self.aux_clf(output_T4)
        output_T4 = F.interpolate(output_T4, size=img_4.size()[-2:], mode='bilinear', align_corners=False)

        output_T5 = self.aux_clf(output_T5)
        output_T5 = F.interpolate(output_T5, size=img_5.size()[-2:], mode='bilinear', align_corners=False)

        output_T6 = self.aux_clf(output_T6)
        output_T6 = F.interpolate(output_T6, size=img_6.size()[-2:], mode='bilinear', align_corners=False)

        return (
            output_bcd,
            output_T1, output_T2, output_T3,
            output_T4, output_T5, output_T6
        )