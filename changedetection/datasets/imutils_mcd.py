import random
import numpy as np


def normalize_img(img):
    """Normalize image by subtracting mean and dividing by std."""
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    img_array = np.asarray(img)
    normalized_img = np.empty_like(img_array, np.float32)

    for i in range(3):  # Loop over color channels
        normalized_img[..., i] = (img_array[..., i] - mean[i]) / std[i]
    
    return normalized_img


def random_fliplr_mcd(t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3):
    if random.random() > 0.5:
        label_cd = np.fliplr(label_cd)
        label_1 = np.fliplr(label_1)
        label_2 = np.fliplr(label_2)
        label_3 = np.fliplr(label_3)
        t1_img = np.fliplr(t1_img)
        t2_img = np.fliplr(t2_img)
        t3_img = np.fliplr(t3_img)

    return t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3


def random_flipud_mcd(t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3):
    if random.random() > 0.5:
        label_cd = np.flipud(label_cd)
        label_1 = np.flipud(label_1)
        label_2 = np.flipud(label_2)
        label_3 = np.flipud(label_3)

        t1_img = np.flipud(t1_img)
        t2_img = np.flipud(t2_img)
        t3_img = np.flipud(t3_img)

    return t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3


def random_rot_mcd(t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3):
    k = random.randrange(3) + 1
    
    t1_img = np.rot90(t1_img, k).copy()
    t2_img = np.rot90(t2_img, k).copy()
    t3_img = np.rot90(t3_img, k).copy()

    label_1 = np.rot90(label_1, k).copy()
    label_2 = np.rot90(label_2, k).copy()
    label_3 = np.rot90(label_3, k).copy()
    label_cd = np.rot90(label_cd, k).copy()

    return t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3


def random_crop_mcd(t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3, crop_size, mean_rgb=[0, 0, 0], ignore_index=255):
    h, w = label_1.shape

    H = max(crop_size, h)
    W = max(crop_size, w)

    pad_1_image = np.zeros((H, W, 3), dtype=np.float32)
    pad_2_image = np.zeros((H, W, 3), dtype=np.float32)
    pad_3_image = np.zeros((H, W, 3), dtype=np.float32)

    pad_label_cd = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label_1 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label_2 = np.ones((H, W), dtype=np.float32) * ignore_index
    pad_label_3 = np.ones((H, W), dtype=np.float32) * ignore_index

    # pad_pre_image[:, :] = mean_rgb[0]
    pad_1_image[:, :, 0] = mean_rgb[0]
    pad_1_image[:, :, 1] = mean_rgb[1]
    pad_1_image[:, :, 2] = mean_rgb[2]

    pad_2_image[:, :, 0] = mean_rgb[0]
    pad_2_image[:, :, 1] = mean_rgb[1]
    pad_2_image[:, :, 2] = mean_rgb[2]

    pad_3_image[:, :, 0] = mean_rgb[0]
    pad_3_image[:, :, 1] = mean_rgb[1]
    pad_3_image[:, :, 2] = mean_rgb[2]

    H_pad = int(np.random.randint(H - h + 1))
    W_pad = int(np.random.randint(W - w + 1))

    pad_1_image[H_pad:(H_pad + h), W_pad:(W_pad + w), :] = t1_img
    pad_2_image[H_pad:(H_pad + h), W_pad:(W_pad + w), :] = t2_img
    pad_3_image[H_pad:(H_pad + h), W_pad:(W_pad + w), :] = t3_img

    pad_label_cd[H_pad:(H_pad + h), W_pad:(W_pad + w)] = label_cd
    pad_label_1[H_pad:(H_pad + h), W_pad:(W_pad + w)] = label_1
    pad_label_2[H_pad:(H_pad + h), W_pad:(W_pad + w)] = label_2
    pad_label_3[H_pad:(H_pad + h), W_pad:(W_pad + w)] = label_3

    def get_random_cropbox(cat_max_ratio=0.75):

        for i in range(10):

            H_start = random.randrange(0, H - crop_size + 1, 1)
            H_end = H_start + crop_size
            W_start = random.randrange(0, W - crop_size + 1, 1)
            W_end = W_start + crop_size

            temp_label = pad_label_1[H_start:H_end, W_start:W_end]
            index, cnt = np.unique(temp_label, return_counts=True)
            cnt = cnt[index != ignore_index]
            if len(cnt > 1) and np.max(cnt) / np.sum(cnt) < cat_max_ratio:
                break

        return H_start, H_end, W_start, W_end,

    H_start, H_end, W_start, W_end = get_random_cropbox()
    # print(W_start)
    t1_img = pad_1_image[H_start:H_end, W_start:W_end, :]
    t2_img = pad_2_image[H_start:H_end, W_start:W_end, :]
    t3_img = pad_3_image[H_start:H_end, W_start:W_end, :]
    label_cd = pad_label_cd[H_start:H_end, W_start:W_end]
    label_1 = pad_label_1[H_start:H_end, W_start:W_end]
    label_2 = pad_label_2[H_start:H_end, W_start:W_end]
    label_3 = pad_label_3[H_start:H_end, W_start:W_end]

    return t1_img, t2_img, t3_img, label_cd, label_1, label_2, label_3
