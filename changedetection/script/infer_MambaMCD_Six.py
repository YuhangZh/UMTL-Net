import sys
sys.path.append('/root/VMambaMCD')

import argparse
import os
import numpy as np
import imageio

from changedetection.configs.config import get_config

import torch
from torch.utils.data import DataLoader
from thop import profile
from tqdm import tqdm

from changedetection.datasets.six_dataset.make_data_loader_mcd import MSCDataset,make_test_data_loader
from changedetection.six_models.STMambaMCD import STMambaSCD
from changedetection.utils_func.mcd_utils import accuracy, SCDD_eval_all, AverageMeter

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =========================
# DynamicEarth 颜色映射
# =========================
ori_label_value_dict_Dynamic = {
    'impervious surface': (95, 95, 95),
    'agriculture': (204, 204, 0),
    'forest & other vegetation': (0, 204, 0),
    'wetlands': (0, 0, 153),
    'soil': (153, 76, 0),
    'water': (0, 127, 255),
    'snow & ice': (138, 178, 197),
}

target_label_value_dict_Dynamic = {
    'impervious surface': 0,
    'agriculture': 1,
    'forest & other vegetation': 2,
    'wetlands': 3,
    'soil': 4,
    'water': 5,
    'snow & ice': 6,
}


def map_labels_to_colors(labels, ori_label_value_dict, target_label_value_dict):
    """
    将语义类别图映射为彩色语义图
    labels: [H, W], 值域为 0~6
    """
    target_to_ori = {v: k for k, v in target_label_value_dict.items()}

    h, w = labels.shape
    color_mapped_labels = np.zeros((h, w, 3), dtype=np.uint8)

    for target_label, ori_label in target_to_ori.items():
        mask = labels == target_label
        color_mapped_labels[mask] = ori_label_value_dict[ori_label]

    return color_mapped_labels


def map_changed_labels_to_colors(labels, change_mask, ori_label_value_dict, target_label_value_dict,
                                 background_color=(0, 0, 0)):
    """
    生成“语义变化图”
    - 变化区域：显示真实语义颜色
    - 未变化区域：显示背景色（默认黑色）
    labels: [H, W], 语义类别 0~6
    change_mask: [H, W], 0/1
    """
    target_to_ori = {v: k for k, v in target_label_value_dict.items()}

    h, w = labels.shape
    color_mapped_labels = np.zeros((h, w, 3), dtype=np.uint8)
    color_mapped_labels[:, :] = np.array(background_color, dtype=np.uint8)

    changed = (change_mask > 0)

    for target_label, ori_label in target_to_ori.items():
        mask = (labels == target_label) & changed
        color_mapped_labels[mask] = ori_label_value_dict[ori_label]

    return color_mapped_labels


class Inference(object):
    def __init__(self, args):
        self.args = args
        config = get_config(args)

        self.deep_model = STMambaSCD(
            output_cd=1,
            output_clf=args.n_class,   # 现在类别是 0~6，共 7 类
            pretrained=args.pretrained_weight_path,
            patch_size=config.MODEL.VSSM.PATCH_SIZE,
            in_chans=config.MODEL.VSSM.IN_CHANS,
            num_classes=config.MODEL.NUM_CLASSES,
            depths=config.MODEL.VSSM.DEPTHS,
            dims=config.MODEL.VSSM.EMBED_DIM,
            ssm_d_state=config.MODEL.VSSM.SSM_D_STATE,
            ssm_ratio=config.MODEL.VSSM.SSM_RATIO,
            ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
            ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK == "auto"
                         else int(config.MODEL.VSSM.SSM_DT_RANK)),
            ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER,
            ssm_conv=config.MODEL.VSSM.SSM_CONV,
            ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
            ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE,
            ssm_init=config.MODEL.VSSM.SSM_INIT,
            forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
            mlp_ratio=config.MODEL.VSSM.MLP_RATIO,
            mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER,
            mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            patch_norm=config.MODEL.VSSM.PATCH_NORM,
            norm_layer=config.MODEL.VSSM.NORM_LAYER,
            downsample_version=config.MODEL.VSSM.DOWNSAMPLE,
            patchembed_version=config.MODEL.VSSM.PATCHEMBED,
            gmlp=config.MODEL.VSSM.GMLP,
            use_checkpoint=config.TRAIN.USE_CHECKPOINT,
        )

        self.deep_model = self.deep_model.to(device)

        # =========================
        # 结果保存路径
        # 1) 原始语义图
        # 2) 语义变化图
        # 3) 二元变化图
        # =========================
        base_dir = os.path.join(args.result_saved_path, args.dataset, args.model_type)

        # 原始语义图
        self.semantic_map_T1_saved_path = os.path.join(base_dir, 'semantic_map_T1')
        self.semantic_map_T2_saved_path = os.path.join(base_dir, 'semantic_map_T2')
        self.semantic_map_T3_saved_path = os.path.join(base_dir, 'semantic_map_T3')
        self.semantic_map_T4_saved_path = os.path.join(base_dir, 'semantic_map_T4')
        self.semantic_map_T5_saved_path = os.path.join(base_dir, 'semantic_map_T5')
        self.semantic_map_T6_saved_path = os.path.join(base_dir, 'semantic_map_T6')

        # 语义变化图（只保留变化区域语义）
        self.change_semantic_map_T1_saved_path = os.path.join(base_dir, 'change_semantic_map_T1')
        self.change_semantic_map_T2_saved_path = os.path.join(base_dir, 'change_semantic_map_T2')
        self.change_semantic_map_T3_saved_path = os.path.join(base_dir, 'change_semantic_map_T3')
        self.change_semantic_map_T4_saved_path = os.path.join(base_dir, 'change_semantic_map_T4')
        self.change_semantic_map_T5_saved_path = os.path.join(base_dir, 'change_semantic_map_T5')
        self.change_semantic_map_T6_saved_path = os.path.join(base_dir, 'change_semantic_map_T6')

        # 二元变化图
        self.change_map_saved_path = os.path.join(base_dir, 'change_map')

        os.makedirs(self.semantic_map_T1_saved_path, exist_ok=True)
        os.makedirs(self.semantic_map_T2_saved_path, exist_ok=True)
        os.makedirs(self.semantic_map_T3_saved_path, exist_ok=True)
        os.makedirs(self.semantic_map_T4_saved_path, exist_ok=True)
        os.makedirs(self.semantic_map_T5_saved_path, exist_ok=True)
        os.makedirs(self.semantic_map_T6_saved_path, exist_ok=True)

        os.makedirs(self.change_semantic_map_T1_saved_path, exist_ok=True)
        os.makedirs(self.change_semantic_map_T2_saved_path, exist_ok=True)
        os.makedirs(self.change_semantic_map_T3_saved_path, exist_ok=True)
        os.makedirs(self.change_semantic_map_T4_saved_path, exist_ok=True)
        os.makedirs(self.change_semantic_map_T5_saved_path, exist_ok=True)
        os.makedirs(self.change_semantic_map_T6_saved_path, exist_ok=True)

        os.makedirs(self.change_map_saved_path, exist_ok=True)

        if args.resume is not None:
            if not os.path.isfile(args.resume):
                raise RuntimeError("=> no checkpoint found at '{}'".format(args.resume))

            checkpoint = torch.load(args.resume, map_location='cpu')
            model_dict = {}
            state_dict = self.deep_model.state_dict()
            for k, v in checkpoint.items():
                if k in state_dict:
                    model_dict[k] = v
            state_dict.update(model_dict)
            self.deep_model.load_state_dict(state_dict)
            print('pretrained weight has been loaded')

        self.deep_model.eval()

    def infer(self):
        torch.cuda.empty_cache()

        val_data_loader = make_test_data_loader(self.args)

        acc_meter = AverageMeter()
        preds_all = []
        labels_all = []

        # =========================
        # 计算单样本 FLOPs / Params
        # =========================
        # first_batch = next(iter(val_data_loader))
        # im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6, names = first_batch

        # im1 = im1.to(device)
        # im2 = im2.to(device)
        # im3 = im3.to(device)
        # im4 = im4.to(device)
        # im5 = im5.to(device)
        # im6 = im6.to(device)

        # flops, params = profile(
        #     self.deep_model,
        #     inputs=(im1, im2, im3, im4, im5, im6),
        #     verbose=False
        # )
        # print('Params = %.2f M, FLOPs = %.2f G' % (params / 1e6, flops / 1e9))
        # =========================
        # 计算 256x256 单样本 FLOPs / Params
        # =========================
        first_batch = next(iter(val_data_loader))
        im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6, names = first_batch
        
        im1 = im1.to(device)
        im2 = im2.to(device)
        im3 = im3.to(device)
        im4 = im4.to(device)
        im5 = im5.to(device)
        im6 = im6.to(device)
        
        # 临时缩放到 256x256，仅用于 FLOPs 统计
        im1_256 = torch.nn.functional.interpolate(im1, size=(256, 256), mode='bilinear', align_corners=False)
        im2_256 = torch.nn.functional.interpolate(im2, size=(256, 256), mode='bilinear', align_corners=False)
        im3_256 = torch.nn.functional.interpolate(im3, size=(256, 256), mode='bilinear', align_corners=False)
        im4_256 = torch.nn.functional.interpolate(im4, size=(256, 256), mode='bilinear', align_corners=False)
        im5_256 = torch.nn.functional.interpolate(im5, size=(256, 256), mode='bilinear', align_corners=False)
        im6_256 = torch.nn.functional.interpolate(im6, size=(256, 256), mode='bilinear', align_corners=False)
        
        flops, params = profile(
            self.deep_model,
            inputs=(im1_256, im2_256, im3_256, im4_256, im5_256, im6_256),
            verbose=False
        )
        
        print('Input size for FLOPs: 256x256')
        print('Params = %.2f M, FLOPs = %.2f G' % (params / 1e6, flops / 1e9))
        with torch.no_grad():
            for itera, data in enumerate(tqdm(val_data_loader)):
                im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6, names = data

                im1 = im1.to(device)
                im2 = im2.to(device)
                im3 = im3.to(device)
                im4 = im4.to(device)
                im5 = im5.to(device)
                im6 = im6.to(device)

                label1 = label1.to(device).long()
                label2 = label2.to(device).long()
                label3 = label3.to(device).long()
                label4 = label4.to(device).long()
                label5 = label5.to(device).long()
                label6 = label6.to(device).long()

                outputs = self.deep_model(im1, im2, im3, im4, im5, im6)
                output_cd = outputs[0]
                output_semantic_t1 = outputs[1]
                output_semantic_t2 = outputs[2]
                output_semantic_t3 = outputs[3]
                output_semantic_t4 = outputs[4]
                output_semantic_t5 = outputs[5]
                output_semantic_t6 = outputs[6]

                labels_1 = label1.cpu().numpy()
                labels_2 = label2.cpu().numpy()
                labels_3 = label3.cpu().numpy()
                labels_4 = label4.cpu().numpy()
                labels_5 = label5.cpu().numpy()
                labels_6 = label6.cpu().numpy()

                outputs_1 = output_semantic_t1.cpu().detach()
                outputs_2 = output_semantic_t2.cpu().detach()
                outputs_3 = output_semantic_t3.cpu().detach()
                outputs_4 = output_semantic_t4.cpu().detach()
                outputs_5 = output_semantic_t5.cpu().detach()
                outputs_6 = output_semantic_t6.cpu().detach()

                # 二元变化图
                change_mask = (torch.sigmoid(output_cd).cpu().detach() > 0.5)

                # 语义预测：直接 argmax
                preds_1 = torch.argmax(outputs_1, dim=1).numpy()
                preds_2 = torch.argmax(outputs_2, dim=1).numpy()
                preds_3 = torch.argmax(outputs_3, dim=1).numpy()
                preds_4 = torch.argmax(outputs_4, dim=1).numpy()
                preds_5 = torch.argmax(outputs_5, dim=1).numpy()
                preds_6 = torch.argmax(outputs_6, dim=1).numpy()

                # batch_size = 1，但这里仍按通用写法
                for b in range(preds_1.shape[0]):
                    pred_1 = preds_1[b]
                    pred_2 = preds_2[b]
                    pred_3 = preds_3[b]
                    pred_4 = preds_4[b]
                    pred_5 = preds_5[b]
                    pred_6 = preds_6[b]

                    lab_1 = labels_1[b]
                    lab_2 = labels_2[b]
                    lab_3 = labels_3[b]
                    lab_4 = labels_4[b]
                    lab_5 = labels_5[b]
                    lab_6 = labels_6[b]

                    change_mask_b = change_mask[b].squeeze().cpu().numpy().astype(np.uint8)

                    # =========================
                    # 1) 原始语义图
                    # =========================
                    semantic_map_T1 = map_labels_to_colors(
                        pred_1, ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic)
                    semantic_map_T2 = map_labels_to_colors(
                        pred_2, ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic)
                    semantic_map_T3 = map_labels_to_colors(
                        pred_3, ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic)
                    semantic_map_T4 = map_labels_to_colors(
                        pred_4, ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic)
                    semantic_map_T5 = map_labels_to_colors(
                        pred_5, ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic)
                    semantic_map_T6 = map_labels_to_colors(
                        pred_6, ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic)

                    # =========================
                    # 2) 语义变化图
                    # 未变化区域统一显示为黑色背景
                    # =========================
                    change_semantic_map_T1 = map_changed_labels_to_colors(
                        pred_1, change_mask_b,
                        ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic,
                        background_color=(255,255, 255)
                    )
                    change_semantic_map_T2 = map_changed_labels_to_colors(
                        pred_2, change_mask_b,
                        ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic,
                        background_color=(255,255, 255)
                    )
                    change_semantic_map_T3 = map_changed_labels_to_colors(
                        pred_3, change_mask_b,
                        ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic,
                        background_color=(255,255, 255)
                    )
                    change_semantic_map_T4 = map_changed_labels_to_colors(
                        pred_4, change_mask_b,
                        ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic,
                        background_color=(255,255, 255)
                    )
                    change_semantic_map_T5 = map_changed_labels_to_colors(
                        pred_5, change_mask_b,
                        ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic,
                        background_color=(255,255, 255)
                    )
                    change_semantic_map_T6 = map_changed_labels_to_colors(
                        pred_6, change_mask_b,
                        ori_label_value_dict_Dynamic, target_label_value_dict_Dynamic,
                        background_color=(255,255, 255)
                    )

                    # =========================
                    # 3) 二元变化图
                    # =========================
                    binary_change_map = change_mask_b * 255

                    image_name = names[b][0:-4] + '.png'

                    # 保存原始语义图
                    imageio.imwrite(os.path.join(self.semantic_map_T1_saved_path, image_name), semantic_map_T1.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.semantic_map_T2_saved_path, image_name), semantic_map_T2.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.semantic_map_T3_saved_path, image_name), semantic_map_T3.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.semantic_map_T4_saved_path, image_name), semantic_map_T4.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.semantic_map_T5_saved_path, image_name), semantic_map_T5.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.semantic_map_T6_saved_path, image_name), semantic_map_T6.astype(np.uint8))

                    # 保存语义变化图
                    imageio.imwrite(os.path.join(self.change_semantic_map_T1_saved_path, image_name), change_semantic_map_T1.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.change_semantic_map_T2_saved_path, image_name), change_semantic_map_T2.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.change_semantic_map_T3_saved_path, image_name), change_semantic_map_T3.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.change_semantic_map_T4_saved_path, image_name), change_semantic_map_T4.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.change_semantic_map_T5_saved_path, image_name), change_semantic_map_T5.astype(np.uint8))
                    imageio.imwrite(os.path.join(self.change_semantic_map_T6_saved_path, image_name), change_semantic_map_T6.astype(np.uint8))

                    # 保存二元变化图
                    imageio.imwrite(os.path.join(self.change_map_saved_path, image_name), binary_change_map.astype(np.uint8))

                    # 评价
                    acc_1, _ = accuracy(pred_1, lab_1)
                    acc_2, _ = accuracy(pred_2, lab_2)
                    acc_3, _ = accuracy(pred_3, lab_3)
                    acc_4, _ = accuracy(pred_4, lab_4)
                    acc_5, _ = accuracy(pred_5, lab_5)
                    acc_6, _ = accuracy(pred_6, lab_6)

                    preds_all.extend([pred_1, pred_2, pred_3, pred_4, pred_5, pred_6])
                    labels_all.extend([lab_1, lab_2, lab_3, lab_4, lab_5, lab_6])

                    acc = (acc_1 + acc_2 + acc_3 + acc_4 + acc_5 + acc_6) / 6.0
                    acc_meter.update(acc)

        # 类别数就是 7，不再 +1
        kappa_n0, Fscd, IoU_mean, Sek = SCDD_eval_all(
            preds_all, labels_all, num_class=self.args.n_class
        )

        print('Kappa: %.2f F1: %.2f OA: %.2f mIoU: %.2f SeK: %.2f' % (
            kappa_n0 * 100,
            Fscd * 100,
            acc_meter.average() * 100,
            IoU_mean * 100,
            Sek * 100
        ))
        print('Inference stage is done!')


def main():
    parser = argparse.ArgumentParser(description="Inference on 6-temporal dataset")
    parser.add_argument('--cfg', type=str,default='/root/VMambaMCD/changedetection/configs/vssm1/vssm_small_224.yaml')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs.",
        default=None,
        nargs='+',
    )
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--pretrained_weight_path', type=str,default='/root/VMambaMCD/pretrained_weight/vssm_small_0229_ckpt_epoch_222.pth')
    parser.add_argument('--dataset', type=str, default='DynamicEarthNet')
    parser.add_argument('--type', type=str, default='test')
    parser.add_argument('--train_dataset_path', type=str,default='/root/shared-nvme/DynamicEarthNet/train')
    parser.add_argument('--test_dataset_path', type=str,default='/root/shared-nvme/DynamicEarthNet/test')
    parser.add_argument('--test_data_list_path', type=str,default='/root/shared-nvme/DynamicEarthNet/test/test_list.txt')
    parser.add_argument('--shuffle', type=bool, default=False)
    parser.add_argument('--test_data_name_list', type=list)
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('--model_type', type=str, default='Mamba_base')
    parser.add_argument('--result_saved_path', type=str, default='/root/VMambaMCD/results_Dynamic_val')

    # 真实语义类别：0~6
    parser.add_argument('--n_class', default=7, type=int, help='number of semantic classes')
    parser.add_argument('--crop_size', type=int, default=512)

    # parser.add_argument('--resume', type=str,default='/root/VMambaMCD/changedetection/saved_models/DynamicEarthNet/MambaMCD_Small_1773658456.4613295/19_model.pth')
    parser.add_argument('--resume', type=str,default='/root/VMambaMCD/changedetection/saved_models/DynamicEarthNet/MambaMCD_Small_1773820254.7790008/8_model.pth')
    args = parser.parse_args()

    with open(args.test_data_list_path, "r") as f:
        test_data_name_list = [data_name.strip() for data_name in f]
    args.test_data_name_list = test_data_name_list

    infer = Inference(args)
    infer.infer()


if __name__ == "__main__":
    main()