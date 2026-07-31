import os
import random
import numpy as np
import imageio

# =========================
# 统计均值方差相关函数
# =========================

VALID_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')


def compute_mean_std_from_list(file_list, img_loader=None):
    """
    从文件列表统计均值和方差
    输入:
        file_list: 图像路径列表
        img_loader: 图像读取函数, 默认 imageio.imread
    输出:
        mean: shape [C]
        std:  shape [C]
    """
    if img_loader is None:
        img_loader = lambda p: np.array(imageio.imread(p), np.float32)

    channel_sum = None
    channel_sum_sq = None
    pixel_count = 0

    for idx, path in enumerate(file_list):
        img = img_loader(path).astype(np.float64)

        if img.ndim != 3:
            raise ValueError(f"Expect image shape [H, W, C], but got {img.shape}, file: {path}")

        h, w, c = img.shape
        img_reshaped = img.reshape(-1, c)   # [H*W, C]

        if channel_sum is None:
            channel_sum = np.zeros(c, dtype=np.float64)
            channel_sum_sq = np.zeros(c, dtype=np.float64)

        channel_sum += img_reshaped.sum(axis=0)
        channel_sum_sq += (img_reshaped ** 2).sum(axis=0)
        pixel_count += img_reshaped.shape[0]

        if (idx + 1) % 200 == 0:
            print(f"  processed {idx + 1}/{len(file_list)} images")

    mean = channel_sum / pixel_count
    std = np.sqrt(channel_sum_sq / pixel_count - mean ** 2)

    return mean.astype(np.float32), std.astype(np.float32)


def save_stats(stats_dict, save_path):
    """
    保存统计结果
    stats_dict:
        {
            'im1': {'mean':..., 'std':...},
            ...
            'im6': {'mean':..., 'std':...}
        }
    """
    save_data = {}
    for key, value in stats_dict.items():
        save_data[f'{key}_mean'] = value['mean']
        save_data[f'{key}_std'] = value['std']
    np.savez(save_path, **save_data)
    print(f"Stats saved to: {save_path}")


def load_stats(save_path):
    """
    读取统计结果
    """
    data = np.load(save_path)
    stats_dict = {}
    for i in range(1, 7):
        key = f'im{i}'
        stats_dict[key] = {
            'mean': data[f'{key}_mean'].astype(np.float32),
            'std': data[f'{key}_std'].astype(np.float32)
        }
    print(f"Stats loaded from: {save_path}")
    return stats_dict


def compute_dataset_stats(dataset_path, data_list, save_path, img_loader=None, force_recompute=False):
    """
    对 DynamicEarthNet 的 im1~im6 统计均值和方差
    只建议对 train 集调用
    """
    if os.path.exists(save_path) and not force_recompute:
        return load_stats(save_path)

    if img_loader is None:
        img_loader = lambda p: np.array(imageio.imread(p), np.float32)

    stats_dict = {}

    for t in range(1, 7):
        img_dir_name = f'im{t}'
        file_list = []

        for name in data_list:
            img_path = os.path.join(dataset_path, img_dir_name, name)
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image not found: {img_path}")
            file_list.append(img_path)

        print(f"\nComputing mean/std for {img_dir_name} ...")
        mean, std = compute_mean_std_from_list(file_list, img_loader=img_loader)

        stats_dict[img_dir_name] = {
            'mean': mean,
            'std': std
        }

        print(f"{img_dir_name} mean = {mean}")
        print(f"{img_dir_name} std  = {std}")

    save_stats(stats_dict, save_path)
    return stats_dict


# =========================
# 归一化
# =========================

def normalize_img(img, mean, std):
    img = np.asarray(img).astype(np.float32)

    if img.ndim != 3:
        raise ValueError(f"Expect image shape [H, W, C], but got {img.shape}")

    if img.shape[2] != len(mean):
        raise ValueError(
            f"Channel mismatch: image has {img.shape[2]} channels, "
            f"but mean/std have {len(mean)} values"
        )

    img = (img - mean.reshape(1, 1, -1)) / (std.reshape(1, 1, -1) + 1e-8)
    return img


# =========================
# 数据增强
# =========================

def random_fliplr_mcd_6(
    im1, im2, im3, im4, im5, im6,
    label_cd,
    label1, label2, label3, label4, label5, label6
):
    if random.random() > 0.5:
        im1 = np.fliplr(im1)
        im2 = np.fliplr(im2)
        im3 = np.fliplr(im3)
        im4 = np.fliplr(im4)
        im5 = np.fliplr(im5)
        im6 = np.fliplr(im6)

        label_cd = np.fliplr(label_cd)
        label1 = np.fliplr(label1)
        label2 = np.fliplr(label2)
        label3 = np.fliplr(label3)
        label4 = np.fliplr(label4)
        label5 = np.fliplr(label5)
        label6 = np.fliplr(label6)

    return im1, im2, im3, im4, im5, im6, label_cd, label1, label2, label3, label4, label5, label6


def random_flipud_mcd_6(
    im1, im2, im3, im4, im5, im6,
    label_cd,
    label1, label2, label3, label4, label5, label6
):
    if random.random() > 0.5:
        im1 = np.flipud(im1)
        im2 = np.flipud(im2)
        im3 = np.flipud(im3)
        im4 = np.flipud(im4)
        im5 = np.flipud(im5)
        im6 = np.flipud(im6)

        label_cd = np.flipud(label_cd)
        label1 = np.flipud(label1)
        label2 = np.flipud(label2)
        label3 = np.flipud(label3)
        label4 = np.flipud(label4)
        label5 = np.flipud(label5)
        label6 = np.flipud(label6)

    return im1, im2, im3, im4, im5, im6, label_cd, label1, label2, label3, label4, label5, label6


def random_rot_mcd_6(
    im1, im2, im3, im4, im5, im6,
    label_cd,
    label1, label2, label3, label4, label5, label6
):
    # 这里保留你的原逻辑：每次都旋转 90/180/270
    k = random.randrange(3) + 1

    im1 = np.rot90(im1, k).copy()
    im2 = np.rot90(im2, k).copy()
    im3 = np.rot90(im3, k).copy()
    im4 = np.rot90(im4, k).copy()
    im5 = np.rot90(im5, k).copy()
    im6 = np.rot90(im6, k).copy()

    label_cd = np.rot90(label_cd, k).copy()
    label1 = np.rot90(label1, k).copy()
    label2 = np.rot90(label2, k).copy()
    label3 = np.rot90(label3, k).copy()
    label4 = np.rot90(label4, k).copy()
    label5 = np.rot90(label5, k).copy()
    label6 = np.rot90(label6, k).copy()

    return im1, im2, im3, im4, im5, im6, label_cd, label1, label2, label3, label4, label5, label6


def random_crop_mcd_6(
    im1, im2, im3, im4, im5, im6,
    label_cd,
    label1, label2, label3, label4, label5, label6,
    crop_size,
    mean_rgb=[0, 0, 0],
    ignore_index=255
):
    h, w = label1.shape

    H = max(crop_size, h)
    W = max(crop_size, w)

    c = im1.shape[2]

    pad_im1 = np.zeros((H, W, c), dtype=np.float32)
    pad_im2 = np.zeros((H, W, c), dtype=np.float32)
    pad_im3 = np.zeros((H, W, c), dtype=np.float32)
    pad_im4 = np.zeros((H, W, c), dtype=np.float32)
    pad_im5 = np.zeros((H, W, c), dtype=np.float32)
    pad_im6 = np.zeros((H, W, c), dtype=np.float32)

    pad_label_cd = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label1 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label2 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label3 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label4 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label5 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label6 = np.ones((H, W), dtype=np.float32) * ignore_index

    for ch in range(c):
        fill_val = mean_rgb[ch] if ch < len(mean_rgb) else 0
        pad_im1[:, :, ch] = fill_val
        pad_im2[:, :, ch] = fill_val
        pad_im3[:, :, ch] = fill_val
        pad_im4[:, :, ch] = fill_val
        pad_im5[:, :, ch] = fill_val
        pad_im6[:, :, ch] = fill_val

    H_pad = int(np.random.randint(H - h + 1))
    W_pad = int(np.random.randint(W - w + 1))

    pad_im1[H_pad:H_pad + h, W_pad:W_pad + w, :] = im1
    pad_im2[H_pad:H_pad + h, W_pad:W_pad + w, :] = im2
    pad_im3[H_pad:H_pad + h, W_pad:W_pad + w, :] = im3
    pad_im4[H_pad:H_pad + h, W_pad:W_pad + w, :] = im4
    pad_im5[H_pad:H_pad + h, W_pad:W_pad + w, :] = im5
    pad_im6[H_pad:H_pad + h, W_pad:W_pad + w, :] = im6

    pad_label_cd[H_pad:H_pad + h, W_pad:W_pad + w] = label_cd
    pad_label1[H_pad:H_pad + h, W_pad:W_pad + w] = label1
    pad_label2[H_pad:H_pad + h, W_pad:W_pad + w] = label2
    pad_label3[H_pad:H_pad + h, W_pad:W_pad + w] = label3
    pad_label4[H_pad:H_pad + h, W_pad:W_pad + w] = label4
    pad_label5[H_pad:H_pad + h, W_pad:W_pad + w] = label5
    pad_label6[H_pad:H_pad + h, W_pad:W_pad + w] = label6

    def get_random_cropbox(cat_max_ratio=0.75):
        for _ in range(10):
            H_start = random.randrange(0, H - crop_size + 1, 1)
            H_end = H_start + crop_size
            W_start = random.randrange(0, W - crop_size + 1, 1)
            W_end = W_start + crop_size

            temp_label = pad_label1[H_start:H_end, W_start:W_end]
            index, cnt = np.unique(temp_label, return_counts=True)
            cnt = cnt[index != ignore_index]

            if len(cnt) > 1 and np.max(cnt) / np.sum(cnt) < cat_max_ratio:
                break

        return H_start, H_end, W_start, W_end

    H_start, H_end, W_start, W_end = get_random_cropbox()

    im1 = pad_im1[H_start:H_end, W_start:W_end, :]
    im2 = pad_im2[H_start:H_end, W_start:W_end, :]
    im3 = pad_im3[H_start:H_end, W_start:W_end, :]
    im4 = pad_im4[H_start:H_end, W_start:W_end, :]
    im5 = pad_im5[H_start:H_end, W_start:W_end, :]
    im6 = pad_im6[H_start:H_end, W_start:W_end, :]

    label_cd = pad_label_cd[H_start:H_end, W_start:W_end]
    label1 = pad_label1[H_start:H_end, W_start:W_end]
    label2 = pad_label2[H_start:H_end, W_start:W_end]
    label3 = pad_label3[H_start:H_end, W_start:W_end]
    label4 = pad_label4[H_start:H_end, W_start:W_end]
    label5 = pad_label5[H_start:H_end, W_start:W_end]
    label6 = pad_label6[H_start:H_end, W_start:W_end]

    return im1, im2, im3, im4, im5, im6, label_cd, label1, label2, label3, label4, label5, label6

