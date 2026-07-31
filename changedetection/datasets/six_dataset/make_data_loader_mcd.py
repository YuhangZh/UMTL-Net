import os
import imageio
import numpy as np
from torch.utils.data import DataLoader, Dataset

import changedetection.datasets.six_dataset.imutils_mcd as imutils


def img_loader(path):
    img = np.array(imageio.imread(path), np.float32)
    return img


class MSCDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        data_list,
        crop_size,
        dataset='DynamicEarthNet',
        type='train',
        data_loader=img_loader,
        stats=None
    ):
        self.dataset_path = dataset_path
        self.data_list = data_list
        self.loader = data_loader
        self.type = type
        self.data_pro_type = self.type
        self.dataset = dataset
        self.crop_size = crop_size
        self.stats = stats

        if self.stats is None:
            raise ValueError("stats must be provided. Please compute/load mean and std first.")

    def __transforms(
        self,
        aug,
        im1, im2, im3, im4, im5, im6,
        cd_label,
        label1, label2, label3, label4, label5, label6
    ):
        if aug:
            # 如需随机裁剪可取消注释
            # im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6 = \
            #     imutils.random_crop_mcd_6(
            #         im1, im2, im3, im4, im5, im6,
            #         cd_label,
            #         label1, label2, label3, label4, label5, label6,
            #         self.crop_size
            #     )

            im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6 = \
                imutils.random_fliplr_mcd_6(
                    im1, im2, im3, im4, im5, im6,
                    cd_label,
                    label1, label2, label3, label4, label5, label6
                )

            im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6 = \
                imutils.random_flipud_mcd_6(
                    im1, im2, im3, im4, im5, im6,
                    cd_label,
                    label1, label2, label3, label4, label5, label6
                )

            im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6 = \
                imutils.random_rot_mcd_6(
                    im1, im2, im3, im4, im5, im6,
                    cd_label,
                    label1, label2, label3, label4, label5, label6
                )

        # 图像归一化 + HWC -> CHW
        im1 = np.transpose(imutils.normalize_img(im1, self.stats['im1']['mean'], self.stats['im1']['std']), (2, 0, 1))
        im2 = np.transpose(imutils.normalize_img(im2, self.stats['im2']['mean'], self.stats['im2']['std']), (2, 0, 1))
        im3 = np.transpose(imutils.normalize_img(im3, self.stats['im3']['mean'], self.stats['im3']['std']), (2, 0, 1))
        im4 = np.transpose(imutils.normalize_img(im4, self.stats['im4']['mean'], self.stats['im4']['std']), (2, 0, 1))
        im5 = np.transpose(imutils.normalize_img(im5, self.stats['im5']['mean'], self.stats['im5']['std']), (2, 0, 1))
        im6 = np.transpose(imutils.normalize_img(im6, self.stats['im6']['mean'], self.stats['im6']['std']), (2, 0, 1))

        return im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6

    def __getitem__(self, index):
        if 'DynamicEarthNet' in self.dataset:
            name = self.data_list[index]
            stem = os.path.splitext(name)[0]

            im1_path = os.path.join(self.dataset_path, 'im1', name)
            im2_path = os.path.join(self.dataset_path, 'im2', name)
            im3_path = os.path.join(self.dataset_path, 'im3', name)
            im4_path = os.path.join(self.dataset_path, 'im4', name)
            im5_path = os.path.join(self.dataset_path, 'im5', name)
            im6_path = os.path.join(self.dataset_path, 'im6', name)

            label1_path = os.path.join(self.dataset_path, 'mask_im1', stem + '.png')
            label2_path = os.path.join(self.dataset_path, 'mask_im2', stem + '.png')
            label3_path = os.path.join(self.dataset_path, 'mask_im3', stem + '.png')
            label4_path = os.path.join(self.dataset_path, 'mask_im4', stem + '.png')
            label5_path = os.path.join(self.dataset_path, 'mask_im5', stem + '.png')
            label6_path = os.path.join(self.dataset_path, 'mask_im6', stem + '.png')

            cd_label_path = os.path.join(self.dataset_path, 'mask_BCD', stem + '.png')
        else:
            raise NotImplementedError("Only DynamicEarthNet is supported in this version.")

        # 读取图像
        im1 = self.loader(im1_path)
        im2 = self.loader(im2_path)
        im3 = self.loader(im3_path)
        im4 = self.loader(im4_path)
        im5 = self.loader(im5_path)
        im6 = self.loader(im6_path)

        # 读取语义标签
        label1 = self.loader(label1_path)
        label2 = self.loader(label2_path)
        label3 = self.loader(label3_path)
        label4 = self.loader(label4_path)
        label5 = self.loader(label5_path)
        label6 = self.loader(label6_path)

        # 读取变化标签
        cd_label = self.loader(cd_label_path)
        cd_label = cd_label / 255.0

        # 如果标签图是3通道，转单通道
        if label1.ndim == 3:
            label1 = label1[:, :, 0]
        if label2.ndim == 3:
            label2 = label2[:, :, 0]
        if label3.ndim == 3:
            label3 = label3[:, :, 0]
        if label4.ndim == 3:
            label4 = label4[:, :, 0]
        if label5.ndim == 3:
            label5 = label5[:, :, 0]
        if label6.ndim == 3:
            label6 = label6[:, :, 0]
        if cd_label.ndim == 3:
            cd_label = cd_label[:, :, 0]

        if 'train' in self.data_pro_type:
            im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6 = \
                self.__transforms(
                    True,
                    im1, im2, im3, im4, im5, im6,
                    cd_label,
                    label1, label2, label3, label4, label5, label6
                )
        else:
            im1, im2, im3, im4, im5, im6, cd_label, label1, label2, label3, label4, label5, label6 = \
                self.__transforms(
                    False,
                    im1, im2, im3, im4, im5, im6,
                    cd_label,
                    label1, label2, label3, label4, label5, label6
                )

            cd_label = np.asarray(cd_label)
            label1 = np.asarray(label1)
            label2 = np.asarray(label2)
            label3 = np.asarray(label3)
            label4 = np.asarray(label4)
            label5 = np.asarray(label5)
            label6 = np.asarray(label6)

        data_idx = self.data_list[index]

        return (
            im1, im2, im3, im4, im5, im6,
            cd_label,
            label1, label2, label3, label4, label5, label6,
            data_idx
        )

    def __len__(self):
        return len(self.data_list)


def make_data_loader(args, **kwargs):
    """
    只用训练集 data_list 统计 im1~im6 的均值和方差
    然后 train loader 使用这些统计值
    """
    stats_save_path = os.path.join(args.train_dataset_path, 'dynamicearthnet_train_stats.npz')

    stats = imutils.compute_dataset_stats(
        dataset_path=args.train_dataset_path,
        data_list=args.train_data_name_list,
        save_path=stats_save_path,
        img_loader=img_loader,
        force_recompute=False
    )

    dataset = MSCDataset(
        args.train_dataset_path,
        args.train_data_name_list,
        args.crop_size,
        args.dataset,
        args.type,
        stats=stats
    )

    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=16,
        drop_last=False,
        **kwargs
    )
    return data_loader


def make_test_data_loader(args, **kwargs):
    """
    验证/测试时复用 train 集统计出来的均值和方差
    """
    stats_save_path = os.path.join(args.train_dataset_path, 'dynamicearthnet_train_stats.npz')

    if not os.path.exists(stats_save_path):
        raise FileNotFoundError(
            f"Stats file not found: {stats_save_path}. "
            f"Please run training loader once or compute stats first."
        )

    stats = imutils.load_stats(stats_save_path)

    dataset = MSCDataset(
        args.test_dataset_path,
        args.test_data_name_list,
        args.crop_size,
        args.dataset,
        'test',
        stats=stats
    )

    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=16,
        drop_last=False,
        **kwargs
    )
    return data_loader
