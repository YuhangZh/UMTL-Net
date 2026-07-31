import sys
sys.path.append('/home/user10/disk/VMambaMCD')

import argparse
import os
import time
from changedetection.configs.config import get_config

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from changedetection.datasets.make_data_loader_mcd import make_data_loader, MSCDataset
from changedetection.utils_func.lovasz_loss import weighted_BCE_logits, ChangeSimilarity
from changedetection.models.STMambaMCD import STMambaSCD
import changedetection.utils_func.lovasz_loss as L
from torch.optim.lr_scheduler import StepLR
from changedetection.utils_func.mcd_utils import accuracy, SCDD_eval_all, AverageMeter

os.environ["CUDA_VISIBLE_DEVICES"] = '1'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Trainer(object):
    def __init__(self, args):
        self.args = args
        config = get_config(args)

        self.train_data_loader = make_data_loader(args)

        self.deep_model = STMambaSCD(
            output_cd=1,
            output_clf=args.n_class,
            # ===================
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

        self.deep_model = self.deep_model.to(device)
        
        if torch.cuda.device_count() > 1:
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            self.deep_model = torch.nn.DataParallel(self.deep_model, device_ids=range(torch.cuda.device_count()))

        self.model_save_path = os.path.join(args.model_param_path, args.dataset,
                                            args.model_type + '_' + str(time.time()))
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

        self.optim = optim.AdamW(self.deep_model.parameters(),
                                 lr=args.learning_rate,
                                 weight_decay=args.weight_decay)

        self.scheduler = StepLR(self.optim, step_size=10000, gamma=0.5)

    def training(self):
        best_kc = 0.0
        criterion = ChangeSimilarity().to(device)
        torch.cuda.empty_cache()
        for epoch in range(1, self.args.epochs + 1):
            train_bar = tqdm(self.train_data_loader)
            running_results = {'batch_sizes': 0, 'CD_loss': 0, 'SS_loss': 0, 'SIM_loss': 0}
            for t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label, data_idx in train_bar:
                t1_img = t1_img.to(device)
                t2_img = t2_img.to(device)
                t3_img = t3_img.to(device)
                label_cd = cd_label.to(device).float()
                label_clf_t1 = t1_label.to(device).long()
                label_clf_t2 = t2_label.to(device).long()
                label_clf_t3 = t3_label.to(device).long()

                output_1, output_semantic_t1, output_semantic_t2, output_semantic_t3 = self.deep_model(t1_img, t2_img,
                                                                                                       t3_img)

                self.optim.zero_grad()

                ce_loss_cd = weighted_BCE_logits(output_1, label_cd)

                ce_loss_clf_t1 = F.cross_entropy(output_semantic_t1, label_clf_t1)
                lovasz_loss_clf_t1 = L.lovasz_softmax(F.softmax(output_semantic_t1, dim=1), label_clf_t1)

                ce_loss_clf_t2 = F.cross_entropy(output_semantic_t2, label_clf_t2)
                lovasz_loss_clf_t2 = L.lovasz_softmax(F.softmax(output_semantic_t2, dim=1), label_clf_t2)

                ce_loss_clf_t3 = F.cross_entropy(output_semantic_t3, label_clf_t3)
                lovasz_loss_clf_t3 = L.lovasz_softmax(F.softmax(output_semantic_t3, dim=1), label_clf_t3)

                # Similarity loss calculation (e.g., MSE)
                # label_uncd = (~label_cd.bool()).float()
                # similarity_mask = label_uncd.unsqueeze(1).expand_as(output_semantic_t1)
                label_12cd = torch.eq(label_clf_t1, label_clf_t2).float()
                label_23cd = torch.eq(label_clf_t2, label_clf_t3).float()

                similarity_mask_1 = label_12cd.unsqueeze(1).expand_as(output_semantic_t1)
                similarity_mask_2 = label_23cd.unsqueeze(1).expand_as(output_semantic_t1)

                similarity_loss_1 = F.mse_loss(F.softmax(output_semantic_t1, dim=1) * similarity_mask_1,
                                               F.softmax(output_semantic_t2, dim=1) * similarity_mask_1, 
                                               reduction='mean')

                similarity_loss_2 = F.mse_loss(F.softmax(output_semantic_t2, dim=1) * similarity_mask_2,
                                               F.softmax(output_semantic_t3, dim=1) * similarity_mask_2, 
                                               reduction='mean')

                # dissimilarity loss calculation
                # label_12cd = torch.eq(label_clf_t1, label_clf_t2).float()
                # label_23cd = torch.eq(label_clf_t2, label_clf_t3).float()

                dissimilarity_loss_1 = criterion(output_semantic_t1, output_semantic_t2, label_12cd)
                dissimilarity_loss_2 = criterion(output_semantic_t2, output_semantic_t3, label_23cd)

                similarity_loss = (similarity_loss_1 + similarity_loss_2) * 0.5 + \
                                  (dissimilarity_loss_1 + dissimilarity_loss_2) * 0.5
                
                ce_loss_clf = (ce_loss_clf_t1 + ce_loss_clf_t2 + ce_loss_clf_t3) / 3
                lovasz_loss_clf = (lovasz_loss_clf_t1 + lovasz_loss_clf_t2 + lovasz_loss_clf_t3) / 3

                main_loss = ce_loss_cd + ce_loss_clf + lovasz_loss_clf + similarity_loss
                # print(ce_loss_cd, ce_loss_clf, lovasz_loss_clf, similarity_loss)

                final_loss = main_loss
                final_loss.backward()

                self.optim.step()
                self.scheduler.step()

                running_results['batch_sizes'] += self.args.batch_size
                running_results['CD_loss'] += ce_loss_cd.item() * self.args.batch_size
                running_results['SS_loss'] += (ce_loss_clf.item() + lovasz_loss_clf.item()) * self.args.batch_size
                running_results['SIM_loss'] += similarity_loss.item() * self.args.batch_size

                train_bar.set_description(
                    desc='[%d/%d]CD_loss %.4f, SS_loss %.4f, SIM_loss %.4f' % (
                        epoch, self.args.epochs, running_results['CD_loss'] / running_results['batch_sizes'],
                        running_results['SS_loss'] / running_results['batch_sizes'],
                        running_results['SIM_loss'] / running_results['batch_sizes']))

            self.deep_model.eval()
            kappa_n0, Fscd, IoU_mean, Sek, oa = self.validation()
            if Sek > best_kc:
                torch.save(self.deep_model.state_dict(), os.path.join(self.model_save_path, f'{epoch}_model.pth'))
                best_kc = Sek
                best_round = [kappa_n0, Fscd, oa, IoU_mean, Sek]
                print('[The accuracy of the best round] Kappa: %.2f F1: %.2f OA: %.2f mIou: %.2f SeK: %.2f' %
                      (best_round[0] * 100, best_round[1] * 100, best_round[2] * 100, best_round[3] * 100,
                       best_round[4] * 100))
                # 构建文本内容
                log_message = '[epoch %d] Kappa: %.2f F1: %.2f OA: %.2f mIou: %.2f SeK: %.2f' % (
                    epoch, best_round[0] * 100, best_round[1] * 100, best_round[2] * 100, best_round[3] * 100,
                    best_round[4] * 100)
                file_path = os.path.join(self.model_save_path, 'accuracy.txt')
                # 将日志内容写入到txt文件
                with open(file_path, 'a') as file:  # 'a'表示以追加模式打开文件
                    file.write(log_message + '\n')  # 每次写入后加个换行符

            self.deep_model.train()

    def validation(self):
        print('---------starting evaluation-----------')
        dataset = MSCDataset(self.args.test_dataset_path, self.args.test_data_name_list, 256, self.args.dataset, 'test')
        val_data_loader = DataLoader(dataset, batch_size=self.args.batch_size, num_workers=4, drop_last=False)
        torch.cuda.empty_cache()
        acc_meter = AverageMeter()

        preds_all = []
        labels_all = []
        with torch.no_grad():
            for t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label, data_idx in val_data_loader:
                t1_img = t1_img.to(device)
                t2_img = t2_img.to(device)
                t3_img = t3_img.to(device)
                label_cd = cd_label.to(device).long()
                label_clf_t1 = t1_label.to(device).long()
                label_clf_t2 = t2_label.to(device).long()
                label_clf_t3 = t3_label.to(device).long()

                output_1, output_semantic_t1, output_semantic_t2, output_semantic_t3 = self.deep_model(
                    t1_img, t2_img, t3_img)

                labels_cd = label_cd.cpu().detach().numpy()
                labels_A = label_clf_t1.cpu().detach().numpy()
                labels_B = label_clf_t2.cpu().detach().numpy()
                labels_C = label_clf_t3.cpu().detach().numpy()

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

        return kappa_n0, Fscd, IoU_mean, Sek, acc_meter.avg


def main():
    parser = argparse.ArgumentParser(description="Training on SECOND dataset")
    parser.add_argument('--cfg', type=str, default='/classification/configs/vssm1/vssm_base_224.yaml')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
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
    parser.add_argument('--n_class', default=10, type=int, help='number of class')

    args = parser.parse_args()
    with open(args.train_data_list_path, "r") as f:
        # data_name_list = f.read()
        data_name_list = [data_name.strip() for data_name in f]
    args.train_data_name_list = data_name_list

    with open(args.test_data_list_path, "r") as f:
        # data_name_list = f.read()
        test_data_name_list = [data_name.strip() for data_name in f]
    args.test_data_name_list = test_data_name_list

    trainer = Trainer(args)
    trainer.training()


if __name__ == "__main__":
    main()
