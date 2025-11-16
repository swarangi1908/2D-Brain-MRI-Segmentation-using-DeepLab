\
\"\"\"
DeepLabV3+ implementation (TensorFlow / Keras)
File: models/tensorflow/deeplabv3plus_tf.py

This module provides:
- build_deeplabv3plus(): constructs a DeepLabV3+ model with a ResNet backbone (ResNet50 or ResNet101)
- losses and metrics: bce_dice_loss, dice_coefficient, pixel_accuracy
- utility function to load/save weights
- example usage in __main__ to create the model and print summary
\"\"\"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def ASPP(x, out_channels=256):
    \"\"\"Atrous Spatial Pyramid Pooling\"\"\"
    # 1x1 conv
    conv1 = layers.Conv2D(out_channels, 1, padding=\"same\", use_bias=False)(x)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.Activation(\"relu\")(conv1)
    # 3x3 conv rate=6
    conv6 = layers.Conv2D(out_channels, 3, dilation_rate=6, padding=\"same\", use_bias=False)(x)
    conv6 = layers.BatchNormalization()(conv6)
    conv6 = layers.Activation(\"relu\")(conv6)
    # 3x3 conv rate=12
    conv12 = layers.Conv2D(out_channels, 3, dilation_rate=12, padding=\"same\", use_bias=False)(x)
    conv12 = layers.BatchNormalization()(conv12)
    conv12 = layers.Activation(\"relu\")(conv12)
    # 3x3 conv rate=18
    conv18 = layers.Conv2D(out_channels, 3, dilation_rate=18, padding=\"same\", use_bias=False)(x)
    conv18 = layers.BatchNormalization()(conv18)
    conv18 = layers.Activation(\"relu\")(conv18)
    # image-level pooling
    img_pool = layers.GlobalAveragePooling2D()(x)
    img_pool = layers.Reshape((1,1,tf.shape(img_pool)[-1]))(img_pool)
    img_pool = layers.Conv2D(out_channels, 1, padding=\"same\", use_bias=False)(img_pool)
    img_pool = layers.BatchNormalization()(img_pool)
    img_pool = layers.Activation(\"relu\")(img_pool)
    # resize pooled to match spatial dims of x
    def resize_to_x(inputs):
        img_pool_tensor, x_tensor = inputs
        return tf.image.resize(img_pool_tensor, tf.shape(x_tensor)[1:3], method=\"bilinear\")
    img_pool = layers.Lambda(resize_to_x)([img_pool, x])

    x = layers.Concatenate()([conv1, conv6, conv12, conv18, img_pool])
    x = layers.Conv2D(out_channels, 1, padding=\"same\", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation(\"relu\")(x)
    return x

def build_deeplabv3plus(input_shape=(256,256,3), backbone='resnet101', weights='imagenet', classes=1):
    \"\"\"Builds DeepLabV3+ model with ResNet50 or ResNet101 backbone.\"\"\"
    if backbone not in ['resnet50','resnet101']:
        raise ValueError(\"backbone must be 'resnet50' or 'resnet101'\")
    if backbone == 'resnet50':
        base = keras.applications.ResNet50(weights=weights, include_top=False, input_shape=input_shape)
        low_level_name = 'conv2_block3_out'  # low-level feature name in ResNet50
        high_level_name = 'conv4_block6_out'  # we'll use conv4 output as encoder output (1/16)
    else:
        base = keras.applications.ResNet101(weights=weights, include_top=False, input_shape=input_shape)
        low_level_name = 'conv2_block3_out'
        high_level_name = 'conv5_block3_out'  # final features at 1/32

    inputs = base.input
    # get low-level and high-level features
    try:
        low_level_feat = base.get_layer(low_level_name).output
    except Exception:
        # fallback: take an early layer
        low_level_feat = base.layers[4].output
    try:
        encoder_output = base.get_layer(high_level_name).output
    except Exception:
        encoder_output = base.output

    # ASPP on encoder output
    aspp = ASPP(encoder_output, out_channels=256)
    # upsample ASPP to same spatial size as low-level features
    aspp = layers.Lambda(lambda xx: tf.image.resize(xx, tf.shape(low_level_feat)[1:3], method='bilinear'))(aspp)

    # project low-level features
    low_proj = layers.Conv2D(48, 1, padding='same', use_bias=False)(low_level_feat)
    low_proj = layers.BatchNormalization()(low_proj)
    low_proj = layers.Activation('relu')(low_proj)

    x = layers.Concatenate()([aspp, low_proj])
    x = layers.Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    # upsample to input size
    x = layers.Lambda(lambda xx: tf.image.resize(xx, tf.shape(inputs)[1:3], method='bilinear'))(x)
    outputs = layers.Conv2D(classes, 1, padding='same', activation='sigmoid' if classes==1 else 'softmax')(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f'DeepLabV3Plus_{backbone}')
    return model

# ------------------ Losses and metrics ------------------
def dice_coefficient(y_true, y_pred, smooth=1e-7):
    y_true_f = tf.reshape(y_true, (tf.shape(y_true)[0], -1))
    y_pred_f = tf.reshape(y_pred, (tf.shape(y_pred)[0], -1))
    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=1)
    denom = tf.reduce_sum(y_true_f, axis=1) + tf.reduce_sum(y_pred_f, axis=1)
    dice = tf.reduce_mean((2. * intersection + smooth) / (denom + smooth))
    return dice

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)

def bce_dice_loss(y_true, y_pred, bce_weight=0.5):
    bce = keras.losses.BinaryCrossentropy()(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)
    return bce_weight * bce + (1.0 - bce_weight) * d_loss

def pixel_accuracy(y_true, y_pred):
    y_pred_bin = tf.cast(y_pred >= 0.5, tf.float32)
    correct = tf.reduce_sum(tf.cast(tf.equal(y_pred_bin, y_true), tf.float32))
    total = tf.cast(tf.size(y_true), tf.float32)
    return correct / total

# ------------------ Utility functions ------------------
def compile_model(model, lr=1e-4):
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=optimizer, loss=bce_dice_loss, metrics=[dice_coefficient, pixel_accuracy])
    return model

if __name__ == '__main__':
    # quick sanity check: build model and print summary
    m = build_deeplabv3plus(input_shape=(256,256,3), backbone='resnet101', weights='imagenet', classes=1)
    m = compile_model(m)
    m.summary()
