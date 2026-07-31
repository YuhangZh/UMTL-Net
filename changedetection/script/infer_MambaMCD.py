import sys
sys.path.append('/home/user10/disk/VMambaMCD')

import argparse
import os
import time

import numpy as np

from changedetection.configs.config import get_config

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from changedetection.datasets.make_data_loader_mcd import MSCDataset
from changedetection.utils_func.metrics import Evaluator
from changedetection.models.STMambaMCD import STMambaSCD

import changedetection.utils_func.lovasz_loss as L
from changedetection.utils_func.mcd_utils import accuracy, SCDD_eval_all, AverageMeter
from sklearn.metrics import confusion_matrix
import seaborn as sns
from tqdm import tqdm
import imageio
import os
import matplotlib.pyplot as plt

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ori_label_value_dict = {
    'unchanged': (255, 255, 255),
    'unlabeled': (220, 220, 220),
    'water': (0, 153, 255),
    'grass': (202, 255, 122),
    'building': (230, 0, 0),
    'green house': (230, 0, 255),
    'road': (255, 230, 0),
    'bridge': (255, 181, 197),
    'others': (0, 255, 230),
    'bare land': (175, 122, 255),
    'woodland': (26, 255, 0)
}

target_label_value_dict = {
    'unchanged': 0,
    'unlabeled': 1,
    'water': 2,
    'grass': 3,
    'building': 4,
    'green house': 5,
    'road': 6,
    'bridge': 7,
    'others': 8,
    'bare land': 9,
    'woodland': 10
}

ori_label_value_dict_WUSU = {
    'unchanged': (255, 255, 255),
    'unclassified': (220, 220, 220),
    'Road': (0, 0, 0),
    'Low building': (255, 211, 127),
    'High building': (255, 0, 0),
    'Arable land': (255, 235, 175),
    'Woodland': (38, 155, 0),
    'Grassland': (177, 255, 0),
    'River': (0, 197, 255),
    'Lake': (0, 92, 230),
    'Structure': (0, 255, 197),
    'Excavation': (197, 0, 255),
    'Bare surface 1': (178, 178, 178),
    'Bare surface 2': (178, 178, 178)
}

target_label_value_dict_WUSU = {
    'unchanged': 0,
    'unclassified': 1,
    'Road': 2,
    'Low building': 3,
    'High building': 4,
    'Arable land': 5,
    'Woodland': 7,
    'Grassland': 8,
    'River': 9,
    'Lake': 10,
    'Structure': 11,
    'Excavation': 12,
    'Bare surface 1': 6,
    'Bare surface 2': 13
}

def map_labels_to_colors(labels, ori_label_value_dict, target_label_value_dict):
    # Reverse the target_label_value_dict to get a mapping from target labels to original labels
    target_to_ori = {v: k for k, v in target_label_value_dict.items()}
    
    # Initialize an empty 3D array for the color-mapped labels
    H, W = labels.shape
    color_mapped_labels = np.zeros((H, W, 3), dtype=np.uint8)
    
    for target_label, ori_label in target_to_ori.items():
        # Find where the label matches the current target label
        mask = labels == target_label
        
        # Map these locations to the corresponding color value
        color_mapped_labels[mask] = ori_label_value_dict[ori_label]
    
    return color_mapped_labels


class Inference(object):
    def __init__(self, args):
        self.args = args
        config = get_config(args)

        self.deep_model = STMambaSCD(
            output_cd = 1, 
            output_clf = args.n_class,
            pretrained=args.pretrained_weight_path,
            patch_size=config.MODEL.VSSM.PATCH_SIZE, 
            in_chans=config.MODEL.VSSM.IN_CHANS, 
            num_classes=config.MODEL.NUM_CLASSES, 
            depths=config.MODEL.VSSM.DEPTHS, 
            dims=config.MODEL.VSSM.EMBED_DIM, 
            # ===================
            ssm_d_state=config.MODEL.VSSM.SSM_D_STATE,
            ssm_ratio=config.MODEL.VSSM.SSM_RATIO,
            ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
            ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK == "auto" else int(config.MODEL.VSSM.SSM_DT_RANK)),
            ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER,
            ssm_conv=config.MODEL.VSSM.SSM_CONV,
            ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
            ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE,
            ssm_init=config.MODEL.VSSM.SSM_INIT,
            forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
            # ===================
            mlp_ratio=config.MODEL.VSSM.MLP_RATIO,
            mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER,
            mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
            # ===================
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            patch_norm=config.MODEL.VSSM.PATCH_NORM,
            norm_layer=config.MODEL.VSSM.NORM_LAYER,
            downsample_version=config.MODEL.VSSM.DOWNSAMPLE,
            patchembed_version=config.MODEL.VSSM.PATCHEMBED,
            gmlp=config.MODEL.VSSM.GMLP,
            use_checkpoint=config.TRAIN.USE_CHECKPOINT,
            ) 
        self.deep_model = self.deep_model.cuda()

        self.change_map_T1_saved_path = os.path.join(args.result_saved_path, args.dataset, args.model_type,
                                                     'change_map_T1')
        self.change_map_T2_saved_path = os.path.join(args.result_saved_path, args.dataset, args.model_type,
                                                     'change_map_T2')
        self.change_map_T3_saved_path = os.path.join(args.result_saved_path, args.dataset, args.model_type,
                                                     'change_map_T3')
        self.change_map_saved_path = os.path.join(args.result_saved_path, args.dataset, args.model_type, 'change_map')


        if not os.path.exists(self.change_map_T1_saved_path):
            os.makedirs(self.change_map_T1_saved_path)
        if not os.path.exists(self.change_map_T2_saved_path):
            os.makedirs(self.change_map_T2_saved_path)
        if not os.path.exists(self.change_map_T3_saved_path):
            os.makedirs(self.change_map_T3_saved_path)
        if not os.path.exists(self.change_map_saved_path):
            os.makedirs(self.change_map_saved_path)


        if args.resume is not None:
            if not os.path.isfile(args.resume):
                raise RuntimeError("=> no checkpoint found at '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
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
        dataset = MSCDataset(self.args.test_dataset_path, self.args.test_data_name_list, 256, self.args.dataset, 'test')
        val_data_loader = DataLoader(dataset, batch_size=1, num_workers=4, drop_last=False)
        torch.cuda.empty_cache()
        acc_meter = AverageMeter()

        preds_all = []
        labels_all = []

        # vbar = tqdm(val_data_loader, ncols=50)
        with torch.no_grad():
            for itera, data in enumerate(val_data_loader):
                
                t1_imgs, t2_imgs, t3_imgs, cd_label, t1_label, t2_label, t3_label, names = data

                t1_img = t1_imgs.to(device)
                t2_img = t2_imgs.to(device)
                t3_img = t3_imgs.to(device)
                label_cd = cd_label.to(device).long()
                label_clf_t1 = t1_label.to(device).long()
                label_clf_t2 = t2_label.to(device).long()
                label_clf_t3 = t3_label.to(device).long()

                output_1, output_semantic_t1, output_semantic_t2, output_semantic_t3 = self.deep_model(t1_img, t2_img,
                                                                                                       t3_img)

                labels_cd = label_cd.cpu().numpy()
                labels_A = label_clf_t1.cpu().numpy()
                labels_B = label_clf_t2.cpu().numpy()
                labels_C = label_clf_t3.cpu().numpy()

                labels_A = (labels_A + 1) * labels_cd
                labels_B = (labels_B + 1) * labels_cd
                labels_C = (labels_C + 1) * labels_cd

                outputs_A = output_semantic_t1.cpu().detach()
                outputs_B = output_semantic_t2.cpu().detach()
                outputs_C = output_semantic_t3.cpu().detach()

                change_mask = F.sigmoid(output_1).cpu().detach() > 0.5
                preds_A = torch.argmax(outputs_A, dim=1)
                preds_B = torch.argmax(outputs_B, dim=1)
                preds_C = torch.argmax(outputs_C, dim=1)

                preds_A = ((preds_A + 1) * change_mask.squeeze().long()).numpy()
                preds_B = ((preds_B + 1) * change_mask.squeeze().long()).numpy()
                preds_C = ((preds_C + 1) * change_mask.squeeze().long()).numpy()

                change_map_T1 = map_labels_to_colors(np.squeeze(preds_A), ori_label_value_dict=ori_label_value_dict,
                                                     target_label_value_dict=target_label_value_dict)
                change_map_T2 = map_labels_to_colors(np.squeeze(preds_B), ori_label_value_dict=ori_label_value_dict,
                                                     target_label_value_dict=target_label_value_dict)
                change_map_T3 = map_labels_to_colors(np.squeeze(preds_C), ori_label_value_dict=ori_label_value_dict,
                                                     target_label_value_dict=target_label_value_dict)
                change_map = (change_mask.squeeze().long()).numpy()*255


                image_name = names[0][0:-4] + f'.png'

                imageio.imwrite(os.path.join(self.change_map_T1_saved_path, image_name), change_map_T1.astype(np.uint8))
                imageio.imwrite(os.path.join(self.change_map_T2_saved_path, image_name), change_map_T2.astype(np.uint8))
                imageio.imwrite(os.path.join(self.change_map_T3_saved_path, image_name), change_map_T3.astype(np.uint8))
                imageio.imwrite(os.path.join(self.change_map_saved_path, image_name), change_map.astype(np.uint8))

                for (pred_A, pred_B, pred_C, label_A, label_B, label_C) in zip(preds_A, preds_B, preds_C,
                                                                               labels_A, labels_B, labels_C):
                    acc_A, valid_sum_A = accuracy(pred_A, label_A)
                    acc_B, valid_sum_B = accuracy(pred_B, label_B)
                    acc_C, valid_sum_C = accuracy(pred_C, label_C)

                    preds_all.append(pred_A)
                    preds_all.append(pred_B)
                    preds_all.append(pred_C)

                    labels_all.append(label_A)
                    labels_all.append(label_B)
                    labels_all.append(label_C)

                    acc = (acc_A + acc_B + acc_C) * (1/3)
                    acc_meter.update(acc)

    

        kappa_n0, Fscd, IoU_mean, Sek = SCDD_eval_all(preds_all, labels_all, num_class=self.args.n_class+1)
        
        print('Kappa: %.2f F1: %.2f OA: %.2f mIou: %.2f SeK: %.2f' % (kappa_n0 * 100, Fscd * 100,
                                                            acc_meter.average()*100, IoU_mean * 100, Sek * 100))
        print(f'Inference stage is done!')


def main():
    parser = argparse.ArgumentParser(description="Inference on SECOND dataset")
    parser.add_argument('--cfg', type=str)
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
    parser.add_argument('--pretrained_weight_path', type=str)
    parser.add_argument('--dataset', type=str, default='SECOND')
    parser.add_argument('--type', type=str, default='train')
    parser.add_argument('--test_dataset_path', type=str, default='/home/songjian/project/datasets/SECOND/test')
    parser.add_argument('--test_data_list_path', type=str, default='/home/songjian/project/datasets/SECOND/test_list.txt')
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--test_data_name_list', type=list)
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('--model_type', type=str, default='MambaSCD_Tiny')
    parser.add_argument('--result_saved_path', type=str, default='../results')
    parser.add_argument('--n_class', default=10, type=int, help='number of class')

    parser.add_argument('--resume', type=str)

    args = parser.parse_args()

    with open(args.test_data_list_path, "r") as f:
        # data_name_list = f.read()
        test_data_name_list = [data_name.strip() for data_name in f]
    args.test_data_name_list = test_data_name_list

    infer = Inference(args)
    infer.infer()


if __name__ == "__main__":
    main()
