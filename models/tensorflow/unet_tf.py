def aspp_v3(inputs, atrous_rates):
    aspp_layers = []
    for rate in atrous_rates:
        aspp_layer = Conv2D(1, 3, activation='relu', padding='same', dilation_rate=rate)(inputs)
        aspp_layers.append(aspp_layer)

    # Add Image-Level features
    img_level = GlobalAveragePooling2D()(inputs)
    img_level = Reshape((1, 1, -1))(img_level)
    img_level = Conv2D(1, 1, activation='relu', padding='same')(img_level)
    img_level = UpSampling2D(size=tf.keras.backend.int_shape(inputs)[1:3], interpolation='bilinear')(img_level)

    # Add Multiple ASPP layers
    aspp_layers.append(inputs)
    for rate in atrous_rates:
        aspp_layer = Conv2D(1, 3, activation='relu', padding='same', dilation_rate=rate)(inputs)
        aspp_layers.append(aspp_layer)

    concat = Concatenate(axis=-1)(aspp_layers)
    return concat

def build_unet_model():
    atrous_rates = [6, 12, 18, 24]
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    # Encoder
    conv1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    conv1 = Conv2D(32, (3, 3), activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D((2, 2))(conv1)

    conv2 = Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
    conv2 = Conv2D(64, (3, 3), activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D((2, 2))(conv2)

    conv3 = Conv2D(128, (3, 3), activation='relu', padding='same')(pool2)
    conv3 = Conv2D(128, (3, 3), activation='relu', padding='same')(conv3)
    pool3 = MaxPooling2D((2, 2))(conv3)

    conv4 = Conv2D(256, (3, 3), activation='relu', padding='same')(pool3)
    conv4 = Conv2D(256, (3, 3), activation='relu', padding='same')(conv4)
    pool4 = MaxPooling2D(pool_size=(2, 2))(conv4)

    conv5 = Conv2D(512, (3, 3), activation='relu', padding='same')(pool4)
    conv5 = Conv2D(512, (3, 3), activation='relu', padding='same')(conv5)

    # Atrous Spatial Pyramid Pooling (ASPP)
    aspp_output = aspp_v3(conv5, atrous_rates)

    # Decoder
    upsample = Conv2DTranspose(1, kernel_size=16, strides=16, padding='same')(aspp_output)
    outputs = Conv2D(1, 1, activation='sigmoid')(upsample)

    model = Model(inputs=inputs, outputs=outputs)
    
    display(tf.keras.utils.plot_model(model, to_file='u-net.png', show_shapes=True))
    
    return model

unet_model = build_unet_model()

# Model Compiling
unet_model.compile(
    optimizer=tf.keras.optimizers.Adam(), 
    loss=bce_dice_loss, 
    metrics=[dice_coef, pixel_accuracy]
)

# Callback
model_checkpoint = ModelCheckpoint(
    "best_unet_model.h5", 
    monitor="val_loss", 
    mode="min", 
    verbose=1,
    patience=12,
    save_best_only=True
)

callbacks = [early_stopping, model_checkpoint]

# Training
start_time = time.time()
unet_history = unet_model.fit(
    X_train, 
    Y_train, 
    batch_size=BATCH_SIZE, 
    epochs=EPOCHS, 
    validation_split=1/9,
    callbacks=callbacks
)
end_time = time.time()
unet_time = end_time-start_time
