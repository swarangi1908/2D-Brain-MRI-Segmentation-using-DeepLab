import os
from glob import glob
from pathlib import Path
import random

import numpy as np
import cv2
import tensorflow as tf
import albumentations as A


def list_images_masks(images_dir, masks_dir, exts=("png", "jpg", "jpeg")):
    """Returns sorted image paths and matching mask paths."""
    imgs = []
    for e in exts:
        imgs.extend(glob(os.path.join(images_dir, f"**/*.{e}"), recursive=True))
    imgs = sorted(imgs)

    masks = []
    for img_path in imgs:
        fname = Path(img_path).name
        mask_path = os.path.join(masks_dir, fname)

        # If mask name differs, attempt fallback (_mask)
        if not os.path.exists(mask_path):
            alt = os.path.join(masks_dir, fname.replace(".", "_mask."))
            if os.path.exists(alt):
                mask_path = alt
            else:
                raise FileNotFoundError(f"Mask not found for: {img_path}")

        masks.append(mask_path)

    return imgs, masks


def get_train_aug(size):
    return A.Compose([
        A.Resize(size, size),
        A.ShiftScaleRotate(
            shift_limit=0.12,
            scale_limit=0.10,
            rotate_limit=60,
            p=0.9,
            border_mode=cv2.BORDER_CONSTANT
        ),
        A.Affine(
            shear={'x': (-20, 20), 'y': (-20, 20)},
            p=0.5
        ),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)),
    ])


def get_val_aug(size):
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)),
    ])


def read_image_mask(img_path, mask_path):
    """Reads raw image + mask using OpenCV (called inside numpy_function)."""
    img_path = img_path.decode("utf-8")
    mask_path = mask_path.decode("utf-8")

    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Couldn't read image: {img_path}")

    # convert grayscale or RGBA → RGB
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[:, :, :3]

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Couldn't read mask: {mask_path}")

    # binarize mask
    mask = (mask > 127).astype("uint8")

    return img, mask

def _apply_train_aug(img_path, mask_path, aug):
    img, mask = read_image_mask(img_path, mask_path)
    aug_res = aug(image=img, mask=mask)

    img = aug_res["image"].astype("float32") / 255.0
    mask = aug_res["mask"].astype("float32")

    # per-image z-score normalization
    mean = img.reshape(-1, 3).mean(axis=0)
    std = img.reshape(-1, 3).std(axis=0)
    std[std == 0] = 1.0
    img = (img - mean) / std

    return img, mask


def _apply_val_aug(img_path, mask_path, aug):
    img, mask = read_image_mask(img_path, mask_path)
    aug_res = aug(image=img, mask=mask)

    img = aug_res["image"].astype("float32") / 255.0
    mask = aug_res["mask"].astype("float32")

    mean = img.reshape(-1, 3).mean(axis=0)
    std = img.reshape(-1, 3).std(axis=0)
    std[std == 0] = 1.0
    img = (img - mean) / std

    return img, mask


def _tf_map_wrapper(fn, img_path, mask_path):
    """Wrap a Python augmentation function inside tf.numpy_function."""
    img, mask = tf.numpy_function(
        fn=fn,
        inp=[img_path, mask_path],
        Tout=[tf.float32, tf.float32]
    )

    img.set_shape([None, None, 3])
    mask.set_shape([None, None])

    # add channel axis to mask
    mask = tf.expand_dims(mask, axis=-1)

    return img, mask


def make_tf_dataset(image_paths, mask_paths, size, batch_size=8, training=True, seed=42):
    """Creates a fully augmented tf.data pipeline."""
    assert len(image_paths) == len(mask_paths)

    train_aug = get_train_aug(size)
    val_aug = get_val_aug(size)

    def _train_map(img_p, mask_p):
        return _tf_map_wrapper(
            lambda i, m: _apply_train_aug(i, m, train_aug),
            img_p, mask_p
        )

    def _val_map(img_p, mask_p):
        return _tf_map_wrapper(
            lambda i, m: _apply_val_aug(i, m, val_aug),
            img_p, mask_p
        )

    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))

    if training:
        ds = ds.shuffle(buffer_size=len(image_paths), seed=seed)
        ds = ds.map(_train_map, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(_val_map, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def create_split(images, masks, val_ratio=0.1, test_ratio=0.1, seed=42):
    """Splits dataset indices into train/val/test lists."""
    N = len(images)
    idx = list(range(N))
    random.Random(seed).shuffle(idx)

    n_val = int(val_ratio * N)
    n_test = int(test_ratio * N)

    val_idx = idx[:n_val]
    test_idx = idx[n_val:n_val + n_test]
    train_idx = idx[n_val + n_test:]

    def _sel(idxs):
        return [images[i] for i in idxs], [masks[i] for i in idxs]

    return _sel(train_idx), _sel(val_idx), _sel(test_idx)

def show_sample(img, mask):
    """Quick helper to visualize a processed sample."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow((img - img.min()) / (img.max() - img.min()))
    ax[0].set_title("Image")
    ax[1].imshow(mask.squeeze(), cmap="gray")
    ax[1].set_title("Mask")
    plt.show()
