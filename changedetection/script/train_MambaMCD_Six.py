###############################################################################################
import sys
sys.path.append('/root/VMambaMCD')

import argparse
import os
import time
from changedetection.configs.config import get_config

os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'

import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from changedetection.datasets.six_dataset.make_data_loader_mcd import make_test_data_loader
from changedetection.datasets.six_dataset.make_data_loader_mcd import make_data_loader
from changedetection.utils_func.lovasz_loss import weighted_BCE_logits, ChangeSimilarity
from changedetection.six_models.STMambaMCD import STMambaSCD
import changedetection.utils_func.lovasz_loss as L
from torch.optim.lr_scheduler import StepLR
from changedetection.utils_func.mcd_utils import accuracy, SCDD_eval_all, AverageMeter


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer(object):
    def __init__(self, args):
        self.args = args
        config = get_config(args)

        self.train_data_loader = make_data_loader(args)

        self.deep_model = STMambaSCD(
            output_cd=1,
            output_clf=args.n_class,   # 现在 n_class = 7, 对应真实语义类别 0~6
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

        if torch.cuda.device_count() > 1:
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            self.deep_model = torch.nn.DataParallel(
                self.deep_model,
                device_ids=range(torch.cuda.device_count())
            )

        self.model_save_path = os.path.join(
            args.model_param_path,
            args.dataset,
            args.model_type + '_' + str(time.time())
        )
        self.lr = args.learning_rate

        if not os.path.exists(self.model_save_path):
            os.makedirs(self.model_save_path)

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

        self.optim = optim.AdamW(
            self.deep_model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )

        self.scheduler = StepLR(self.optim, step_size=10000, gamma=0.5)

    def training(self):
        best_kc = 0.0
        criterion = ChangeSimilarity().to(device)
        torch.cuda.empty_cache()

        for epoch in range(1, self.args.epochs + 1):
            train_bar = tqdm(self.train_data_loader)
            running_results = {
                'batch_sizes': 0,
                'CD_loss': 0,
                'SS_loss': 0,
                'SIM_loss': 0
            }

            self.deep_model.train()

            for im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6, data_idx in train_bar:
                im1 = im1.to(device)
                im2 = im2.to(device)
                im3 = im3.to(device)
                im4 = im4.to(device)
                im5 = im5.to(device)
                im6 = im6.to(device)

                label_cd = cd_label.to(device).float()

                # 0~6 都是真实语义类，不再做 -1 映射
                label1_raw = label1.to(device).long()
                label2_raw = label2.to(device).long()
                label3_raw = label3.to(device).long()
                label4_raw = label4.to(device).long()
                label5_raw = label5.to(device).long()
                label6_raw = label6.to(device).long()

                label1_train = label1_raw
                label2_train = label2_raw
                label3_train = label3_raw
                label4_train = label4_raw
                label5_train = label5_raw
                label6_train = label6_raw

                outputs = self.deep_model(im1, im2, im3, im4, im5, im6)
                output_bcd = outputs[0]
                semantic_outputs = outputs[1:]  # 共 6 个

                self.optim.zero_grad()

                # 1) Change detection loss
                ce_loss_cd = weighted_BCE_logits(output_bcd, label_cd)

                # 2) Semantic segmentation loss
                train_labels = [
                    label1_train, label2_train, label3_train,
                    label4_train, label5_train, label6_train
                ]

                ce_losses = []
                lovasz_losses = []

                for out_sem, gt_sem in zip(semantic_outputs, train_labels):
                    # 现在 0~6 都是合法类别，直接正常做 CE
                    ce_loss = F.cross_entropy(out_sem, gt_sem)
                    ce_losses.append(ce_loss)

                    lovasz_loss = L.lovasz_softmax(
                        F.softmax(out_sem, dim=1),
                        gt_sem,
                        ignore=None
                    )
                    lovasz_losses.append(lovasz_loss)

                ce_loss_clf = sum(ce_losses) / 6.0
                lovasz_loss_clf = sum(lovasz_losses) / 6.0

                # 3) Similarity / dissimilarity loss
                raw_labels = [label1_raw, label2_raw, label3_raw, label4_raw, label5_raw, label6_raw]

                similarity_loss_list = []
                dissimilarity_loss_list = []

                for i in range(5):
                    label_eq = torch.eq(raw_labels[i], raw_labels[i + 1]).float()
                    similarity_mask = label_eq.unsqueeze(1).expand_as(semantic_outputs[i])

                    sim_loss = F.mse_loss(
                        F.softmax(semantic_outputs[i], dim=1) * similarity_mask,
                        F.softmax(semantic_outputs[i + 1], dim=1) * similarity_mask,
                        reduction='mean'
                    )

                    dissim_loss = criterion(
                        semantic_outputs[i],
                        semantic_outputs[i + 1],
                        label_eq
                    )

                    similarity_loss_list.append(sim_loss)
                    dissimilarity_loss_list.append(dissim_loss)

                similarity_loss = (
                    sum(similarity_loss_list) / len(similarity_loss_list) +
                    sum(dissimilarity_loss_list) / len(dissimilarity_loss_list)
                )

                final_loss = ce_loss_cd + ce_loss_clf + lovasz_loss_clf + similarity_loss
                final_loss.backward()
                self.optim.step()
                self.scheduler.step()

                running_results['batch_sizes'] += self.args.batch_size
                running_results['CD_loss'] += ce_loss_cd.item() * self.args.batch_size
                running_results['SS_loss'] += (
                    ce_loss_clf.item() + lovasz_loss_clf.item()
                ) * self.args.batch_size
                running_results['SIM_loss'] += similarity_loss.item() * self.args.batch_size

                train_bar.set_description(
                    desc='[%d/%d] CD_loss %.4f, SS_loss %.4f, SIM_loss %.4f' % (
                        epoch, self.args.epochs,
                        running_results['CD_loss'] / running_results['batch_sizes'],
                        running_results['SS_loss'] / running_results['batch_sizes'],
                        running_results['SIM_loss'] / running_results['batch_sizes']
                    )
                )

            self.deep_model.eval()
            kappa_n0, Fscd, IoU_mean, Sek, oa = self.validation()

            if Sek > best_kc:
                torch.save(
                    self.deep_model.state_dict(),
                    os.path.join(self.model_save_path, f'{epoch}_model.pth')
                )
                best_kc = Sek
                best_round = [kappa_n0, Fscd, oa, IoU_mean, Sek]

                print('[The accuracy of the best round] Kappa: %.2f F1: %.2f OA: %.2f mIoU: %.2f SeK: %.2f' % (
                    best_round[0] * 100,
                    best_round[1] * 100,
                    best_round[2] * 100,
                    best_round[3] * 100,
                    best_round[4] * 100
                ))

                log_message = '[epoch %d] Kappa: %.2f F1: %.2f OA: %.2f mIoU: %.2f SeK: %.2f' % (
                    epoch,
                    best_round[0] * 100,
                    best_round[1] * 100,
                    best_round[2] * 100,
                    best_round[3] * 100,
                    best_round[4] * 100
                )

                file_path = os.path.join(self.model_save_path, 'accuracy.txt')
                with open(file_path, 'a') as file:
                    file.write(log_message + '\n')

            self.deep_model.train()

    def validation(self):
        print('---------starting evaluation-----------')

        val_data_loader = make_test_data_loader(self.args)

        torch.cuda.empty_cache()
        acc_meter = AverageMeter()

        preds_all = []
        labels_all = []

        with torch.no_grad():
            for im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6, data_idx in val_data_loader:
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
                semantic_outputs = outputs[1:]

                gt_labels_list = [
                    label1.cpu().detach().numpy(),
                    label2.cpu().detach().numpy(),
                    label3.cpu().detach().numpy(),
                    label4.cpu().detach().numpy(),
                    label5.cpu().detach().numpy(),
                    label6.cpu().detach().numpy()
                ]

                sem_outs_cpu = [out.cpu().detach() for out in semantic_outputs]

                preds_list = []
                for out_sem in sem_outs_cpu:
                    pred = torch.argmax(out_sem, dim=1).numpy()   # 不再 +1，不再乘 change_mask
                    preds_list.append(pred)

                batch_size = preds_list[0].shape[0]

                for b in range(batch_size):
                    acc_list = []

                    for t in range(6):
                        pred_t = preds_list[t][b]
                        label_t = gt_labels_list[t][b]

                        acc_t, valid_sum_t = accuracy(pred_t, label_t)
                        acc_list.append(acc_t)

                        preds_all.append(pred_t)
                        labels_all.append(label_t)

                    acc = sum(acc_list) / 6.0
                    acc_meter.update(acc)

            # 现在真实类别就是 0~6 共 7 类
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

        return kappa_n0, Fscd, IoU_mean, Sek, acc_meter.avg




def main():
    parser = argparse.ArgumentParser(description="Training on SECOND dataset")
    parser.add_argument('--cfg', type=str, default='/classification/configs/vssm1/vssm_base_224.yaml')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs.",
        default=None,
        nargs='+',
    )
    parser.add_argument('--pretrained_weight_path', type=str)

    parser.add_argument('--dataset', type=str, default='SECOND')
    parser.add_argument('--type', type=str, default='train')
    parser.add_argument('--train_dataset_path', type=str, default='/data/ggeoinfo/datasets/xBD/train')
    parser.add_argument('--train_data_list_path', type=str, default='/data/ggeoinfo/datasets/xBD/xBD_list/train_all.txt')
    parser.add_argument('--test_dataset_path', type=str, default='/data/ggeoinfo/datasets/xBD/test')
    parser.add_argument('--test_data_list_path', type=str, default='/data/ggeoinfo/datasets/xBD/xBD_list/val_all.txt')
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--crop_size', type=int, default=512)
    parser.add_argument('--epochs', default=50, type=int, help='train epoch number')
    parser.add_argument('--train_data_name_list', type=list)
    parser.add_argument('--test_data_name_list', type=list)
    parser.add_argument('--start_iter', type=int, default=0)
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('--model_type', type=str, default='MambaMCD')
    parser.add_argument('--model_param_path', type=str, default='../saved_models')

    parser.add_argument('--resume', type=str)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-4)

    # 如果原始标签是 0=nochange, 1...K=变化类别
    # n_class 只写变化类别数，不包含 nochange
    parser.add_argument('--n_class', default=10, type=int, help='number of changed semantic classes')

    args = parser.parse_args()

    with open(args.train_data_list_path, "r") as f:
        data_name_list = [data_name.strip() for data_name in f]
    args.train_data_name_list = data_name_list

    with open(args.test_data_list_path, "r") as f:
        test_data_name_list = [data_name.strip() for data_name in f]
    args.test_data_name_list = test_data_name_list

    trainer = Trainer(args)
    trainer.training()


if __name__ == "__main__":
    main()
