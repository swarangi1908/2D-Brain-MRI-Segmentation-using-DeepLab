\
\"\"\"
Training script for DeepLabV3+ (TensorFlow)
File: training/train_deeplab_tf.py

Usage: set DATA_DIR variable or provide environment variables. This script:
- builds tf.data pipelines using albumentations for augmentation (via tf.numpy_function)
- constructs DeepLabV3+ model using models.tensorflow.deeplabv3plus_tf
- trains with Model.fit, uses EarlyStopping and ModelCheckpoint
- evaluates on test set and saves sample predictions
\"\"\"

import os
import random
from glob import glob
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras

# local import (relative)
from models.tensorflow.deeplabv3plus_tf import build_deeplabv3plus, compile_model

import albumentations as A

# ------------------ Config ------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = os.environ.get('DATA_DIR', '/kaggle/working/tcga_lgg')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
MASKS_DIR = os.path.join(DATA_DIR, 'masks')

IMG_SIZE = 256
BATCH_SIZE = 8
LR = 1e-4
EPOCHS = 80
PATIENCE = 12
MODEL_DIR = 'experiments/saved_models'
os.makedirs(MODEL_DIR, exist_ok=True)

VAL_SPLIT = 0.09
TEST_SPLIT = 0.10

# ------------------ Helpers ------------------
def list_images_masks(images_dir, masks_dir, exts=('png','jpg','jpeg')):
    imgs = []
    for e in exts:
        imgs += glob(os.path.join(images_dir, f'**/*.{e}'), recursive=True)
    imgs = sorted(imgs)
    masks = []
    for p in imgs:
        name = Path(p).name
        m = os.path.join(masks_dir, name)
        if not os.path.exists(m):
            alt = os.path.join(masks_dir, name.replace('.', '_mask.'))
            if os.path.exists(alt):
                m = alt
            else:
                raise FileNotFoundError(f\"Mask for {p} not found at {m}\")
        masks.append(m)
    return imgs, masks

# Albumentations
def get_train_aug(size):
    return A.Compose([
        A.Resize(size, size),
        A.ShiftScaleRotate(shift_limit=0.12, scale_limit=0.1, rotate_limit=60, p=0.9, border_mode=cv2.BORDER_CONSTANT),
        A.Affine(shear={'x':(-20,20),'y':(-20,20)}, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
    ])

def get_val_aug(size):
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
    ])

_train_aug = get_train_aug(IMG_SIZE)
_val_aug = get_val_aug(IMG_SIZE)

def read_image_mask_pair(img_path, mask_path):
    img_path = img_path.decode('utf-8')
    mask_path = mask_path.decode('utf-8')
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError('Failed to read image: ' + img_path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[..., :3]
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError('Failed to read mask: ' + mask_path)
    mask = (mask > 127).astype('uint8') * 255
    return img, mask

def augment_train(img_path, mask_path):
    img, mask = read_image_mask_pair(img_path, mask_path)
    augmented = _train_aug(image=img, mask=mask)
    img = augmented['image']
    mask = augmented['mask']
    mask = (mask > 127).astype('float32')
    img = img.astype('float32') / 255.0
    # per-image z-score
    mean = img.reshape(-1,3).mean(axis=0)
    std = img.reshape(-1,3).std(axis=0)
    std[std==0] = 1.0
    img = (img - mean) / std
    return img.astype('float32'), mask.astype('float32')

def augment_valid(img_path, mask_path):
    img, mask = read_image_mask_pair(img_path, mask_path)
    augmented = _val_aug(image=img, mask=mask)
    img = augmented['image']
    mask = augmented['mask']
    mask = (mask > 127).astype('float32')
    img = img.astype('float32') / 255.0
    mean = img.reshape(-1,3).mean(axis=0)
    std = img.reshape(-1,3).std(axis=0)
    std[std==0] = 1.0
    img = (img - mean) / std
    return img.astype('float32'), mask.astype('float32')

def tf_augment_train(img_path, mask_path):
    img, mask = tf.numpy_function(func=augment_train, inp=[img_path, mask_path], Tout=[tf.float32, tf.float32])
    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    mask.set_shape([IMG_SIZE, IMG_SIZE])
    mask = tf.expand_dims(mask, axis=-1)
    return img, mask

def tf_augment_valid(img_path, mask_path):
    img, mask = tf.numpy_function(func=augment_valid, inp=[img_path, mask_path], Tout=[tf.float32, tf.float32])
    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    mask.set_shape([IMG_SIZE, IMG_SIZE])
    mask = tf.expand_dims(mask, axis=-1)
    return img, mask

def make_dataset(image_paths, mask_paths, training=True):
    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    if training:
        ds = ds.shuffle(buffer_size=len(image_paths), seed=SEED)
        ds = ds.map(tf_augment_train, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    else:
        ds = ds.map(tf_augment_valid, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

def save_prediction_grid(img, mask, pred, out_path):
    # img: H,W,3 (float - normalized), mask: H,W,1, pred: H,W,1 (binary)
    img_vis = img - img.min()
    img_vis = img_vis / (img_vis.max() + 1e-8)
    img_vis = (img_vis * 255).astype('uint8')
    mask = (mask.squeeze() * 255).astype('uint8')
    pred = (pred.squeeze() * 255).astype('uint8')
    # create 3 plots side by side
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3, figsize=(12,4))
    axes[0].imshow(img_vis); axes[0].set_title('Image'); axes[0].axis('off')
    axes[1].imshow(mask, cmap='gray'); axes[1].set_title('GT'); axes[1].axis('off')
    axes[2].imshow(img_vis); axes[2].imshow(pred, cmap='jet', alpha=0.5); axes[2].set_title('Pred overlay'); axes[2].axis('off')
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)

# ------------------ Main training flow ------------------
def main():
    all_images, all_masks = list_images_masks(IMAGES_DIR, MASKS_DIR)
    N = len(all_images)
    print('Total images found:', N)
    indices = list(range(N))
    random.shuffle(indices)
    n_val = int(VAL_SPLIT * N)
    n_test = int(TEST_SPLIT * N)
    val_idx = indices[:n_val]
    test_idx = indices[n_val:n_val + n_test]
    train_idx = indices[n_val + n_test:]
    train_imgs = [all_images[i] for i in train_idx]
    train_masks = [all_masks[i] for i in train_idx]
    val_imgs = [all_images[i] for i in val_idx]
    val_masks = [all_masks[i] for i in val_idx]
    test_imgs = [all_images[i] for i in test_idx]
    test_masks = [all_masks[i] for i in test_idx]
    print(f'Train: {len(train_imgs)} | Val: {len(val_imgs)} | Test: {len(test_imgs)}')

    train_ds = make_dataset(train_imgs, train_masks, training=True)
    val_ds = make_dataset(val_imgs, val_masks, training=False)
    test_ds = make_dataset(test_imgs, test_masks, training=False)

    # build model
    model = build_deeplabv3plus(input_shape=(IMG_SIZE,IMG_SIZE,3), backbone='resnet101', weights='imagenet', classes=1)
    model = compile_model(model, lr=LR)
    model.summary()

    # callbacks
    best_ckpt = os.path.join(MODEL_DIR, 'deeplab_resnet101_best.h5')
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(best_ckpt, monitor='val_loss', save_best_only=True, verbose=1)
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    # load best and evaluate
    if os.path.exists(best_ckpt):
        model.load_weights(best_ckpt)
    print('Evaluating on test set:')
    results = model.evaluate(test_ds)
    print('Test results:', results)

    # save some predictions
    out_dir = 'experiments/predictions/deeplab_resnet101'
    os.makedirs(out_dir, exist_ok=True)
    i = 0
    for (img, mask) in test_ds.unbatch().take(16):
        img_np = img.numpy()
        mask_np = mask.numpy()
        pred = model.predict(img[None,...])[0]
        pred_bin = (pred >= 0.5).astype('float32')
        save_prediction_grid((img_np*1.0), mask_np, pred_bin, os.path.join(out_dir, f'pred_{i}.png'))
        i += 1

    # save final model
    model.save(os.path.join(MODEL_DIR, 'deeplab_resnet101_final.h5'))
    print('Training complete. Models and predictions saved under experiments/')

if __name__ == '__main__':
    main()
