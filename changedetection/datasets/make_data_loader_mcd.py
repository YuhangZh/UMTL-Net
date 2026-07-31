import argparse
import os

import imageio
import numpy as np
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

import changedetection.datasets.imutils_mcd as imutils


def img_loader(path):
    img = np.array(imageio.imread(path), np.float32)
    return img


class MSCDataset(Dataset):
    def __init__(self, dataset_path, data_list, crop_size, dataset='HiUCD', type='train', data_loader=img_loader):
        self.dataset_path = dataset_path
        self.data_list = data_list
        self.loader = data_loader
        self.type = type
        self.data_pro_type = self.type
        self.dataset = dataset

        self.crop_size = crop_size

    def __transforms(self, aug, t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label):
        if aug:
            # t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label = imutils.random_crop_mcd(t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label, self.crop_size)
            t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label = imutils.random_fliplr_mcd(t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label)
            t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label = imutils.random_flipud_mcd(t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label)
            t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label = imutils.random_rot_mcd(t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label)

        t1_img = imutils.normalize_img(t1_img)  # imagenet normalization
        t1_img = np.transpose(t1_img, (2, 0, 1))

        t2_img = imutils.normalize_img(t2_img)  # imagenet normalization
        t2_img = np.transpose(t2_img, (2, 0, 1))

        t3_img = imutils.normalize_img(t3_img)  # imagenet normalization
        t3_img = np.transpose(t3_img, (2, 0, 1))

        return t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label

    def __getitem__(self, index):
        if 'HiUCD' in self.dataset:
            t1_path = os.path.join(self.dataset_path, '2017', self.data_list[index])
            t2_path = os.path.join(self.dataset_path, '2018', self.data_list[index])
            t3_path = os.path.join(self.dataset_path, '2019', self.data_list[index])
            T1_label_path = os.path.join(self.dataset_path, 'mask_2017', self.data_list[index])
            T2_label_path = os.path.join(self.dataset_path, 'mask_2018', self.data_list[index])
            T3_label_path = os.path.join(self.dataset_path, 'mask_2019', self.data_list[index])
            cd_label_path = os.path.join(self.dataset_path, 'mask_BCD', self.data_list[index])
        elif 'WUSU' in self.dataset:
            t1_path = os.path.join(self.dataset_path, 'Rgb_15', self.data_list[index])
            t2_path = os.path.join(self.dataset_path, 'Rgb_16', self.data_list[index])
            t3_path = os.path.join(self.dataset_path, 'Rgb_18', self.data_list[index])
            T1_label_path = os.path.join(self.dataset_path, 'mask_15', self.data_list[index])
            T2_label_path = os.path.join(self.dataset_path, 'mask_16', self.data_list[index])
            T3_label_path = os.path.join(self.dataset_path, 'mask_18', self.data_list[index])
            cd_label_path = os.path.join(self.dataset_path, 'mask_BCD', self.data_list[index])
        else:
            raise NotImplementedError

        t1_img = self.loader(t1_path)
        t2_img = self.loader(t2_path)
        t3_img = self.loader(t3_path)

        t1_label = self.loader(T1_label_path)
        t2_label = self.loader(T2_label_path)
        t3_label = self.loader(T3_label_path)
        cd_label = self.loader(cd_label_path)
        cd_label = cd_label / 255

        if 'train' in self.data_pro_type:
            t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label = self.__transforms(True, t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label)
        else:
            t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label = self.__transforms(False, t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label)
            cd_label = np.asarray(cd_label)
            t1_label = np.asarray(t1_label)
            t2_label = np.asarray(t2_label)
            t3_label = np.asarray(t3_label)

        data_idx = self.data_list[index]
        return t1_img, t2_img, t3_img, cd_label, t1_label, t2_label, t3_label, data_idx

    def __len__(self):
        return len(self.data_list)


def make_data_loader(args, **kwargs):  # **kwargs could be omitted
    dataset = MSCDataset(args.train_dataset_path, args.train_data_name_list, args.crop_size, args.dataset, args.type)
    # train_sampler = DistributedSampler(dataset, shuffle=True)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=args.shuffle, **kwargs, num_workers=16,
                             drop_last=False)
    return data_loader


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="SECOND DataLoader Test")
    parser.add_argument('--dataset', type=str, default='HiUCD')
    parser.add_argument('--type', type=str, default='train')
    parser.add_argument('--dataset_path', type=str, default='D:/Workspace/Python/STCD/data/ST-WHU-BCD')
    parser.add_argument('--data_list_path', type=str, default='./ST-WHU-BCD/train_list.txt')
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--data_name_list', type=list)

    args = parser.parse_args()

    with open(args.data_list_path, "r") as f:
        # data_name_list = f.read()
        data_name_list = [data_name.strip() for data_name in f]
    args.data_name_list = data_name_list
    train_data_loader = make_data_loader(args)
    for i, data in enumerate(train_data_loader):
        pre_img, post_img, labels, _ = data
        pre_data, post_data = Variable(pre_img), Variable(post_img)
        labels = Variable(labels)
        print(i, "个inputs", pre_data.data.size(), "labels", labels.data.size())
