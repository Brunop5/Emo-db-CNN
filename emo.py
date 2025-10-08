import os
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from keras.models import Model
from keras.layers import Input, Dense, Conv2D, GlobalAveragePooling2D, Conv1D, GlobalAveragePooling1D, Reshape, Concatenate, Dropout
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

g0 = tf.config.list_physical_devices('GPU')[0]
tf.config.set_visible_devices(g0, 'GPU')
tf.config.experimental.set_memory_growth(g0, True)
keras.mixed_precision.set_global_policy("mixed_float16")

CLASSES = ["anger", "boredom", "disgust", 
           "fear", "happy", "neutral", "sadness"]

BASE_DIR = "EMO-DB-data-new"
OUT_DIR = "./"

NPZ_KEYS = ["MFCC", "MEDC"]
SPEC_KEYS = {"MFCC", "MEDC"}

NUM_EPOCHS = 1000
BATCH_SIZE = 1


le = LabelEncoder()
encoded_labels = le.fit_transform(CLASSES)


class DataGenerator:
    def __init__(self, data, keys, spectrogram_keys=None):
        self.data = data
        self.keys = keys
        self.spectrogram_keys = spectrogram_keys if spectrogram_keys else set()

    def __len__(self):
        return len(self.data)

    def min_max_normalization(self, x):
        min_val = x.min()
        max_val = x.max()
        if max_val == min_val:
            return np.zeros_like(x)
        return (x - min_val) / (max_val - min_val)
    
    def __iter__(self):
        for x, y in self.data:
            np_data = np.load(x)
            
            # Load all three features
            logmel = np_data["LOG_MEL_IMAGE"].astype(np.float32).T
            medc = np_data["MEDC"].astype(np.float32).T  
            mfcc = np_data["MFCC"].astype(np.float32).T
            
            # Normalize each
            logmel = self.min_max_normalization(logmel)
            medc = self.min_max_normalization(medc)
            mfcc = self.min_max_normalization(mfcc)
            
            # Concatenate along feature dimension
            arr = np.concatenate([logmel, medc, mfcc], axis=1)  # (time, total_features)
            
            yield arr, int(y)


def load_npz(base_dir, emotions=CLASSES):
    if emotions is None:
        emotions = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])

    X = []
    y = []

    for emo in emotions:
        emotion_path = os.path.join(base_dir, emo)
        if not os.path.isdir(emotion_path):
            print(f"Skipping missing word folder: {emotion_path}")
            continue

        label = encoded_labels[CLASSES.index(emo)]

        for fname in os.listdir(emotion_path):
            if fname.endswith(".npz"):
                fpath = os.path.join(emotion_path, fname)
                X.append(fpath)
                y.append(label)

    return X, y


def train_val_test_split(data, split_ratio=(0.7, 0.15, 0.15), seed=42):
    assert sum(split_ratio) == 1, "Split ratios must sum to 1."
    train_data, val_test_data = train_test_split(data, test_size=1 - split_ratio[0], random_state=seed)
    val_data, test_data = train_test_split(val_test_data, test_size=0.5, random_state=seed)
    return train_data, val_data, test_data


def create_dataset(generator_instance, batch_size=BATCH_SIZE):
    output_signature = (
        tf.TensorSpec(shape=(None, None), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32)
    )

    dataset = tf.data.Dataset.from_generator(
        lambda: generator_instance,
        output_signature=output_signature
    )
    
    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes=([None, None], []),
        padding_values=(tf.constant(0.0, dtype=tf.float32), tf.constant(0, dtype=tf.int32))
    )
    
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, len(generator_instance)


def add_channel_dim(audio, label):
    return tf.expand_dims(audio, -1), label


def load_data():
    file_paths, labels= load_npz(BASE_DIR)
    print("Loaded samples:", len(file_paths))

    train_data, val_data, test_data = train_val_test_split(list(zip(file_paths, labels)), split_ratio=(0.7, 0.15, 0.15), seed=42)
    print("Train samples:", len(train_data), "Val samples:", len(val_data), "Test samples:", len(test_data))

    train_generator = DataGenerator(train_data, NPZ_KEYS, SPEC_KEYS)
    val_generator = DataGenerator(val_data, NPZ_KEYS, SPEC_KEYS)
    test_generator = DataGenerator(test_data, NPZ_KEYS, SPEC_KEYS)

    train_ds, train_size = create_dataset(train_generator)
    val_ds, val_size = create_dataset(val_generator)
    test_ds, test_size = create_dataset(test_generator)

    # Get the number of mel bins from a single sample to set the input shape
    first_spectrogram_shape = next(iter(train_ds))[0][0].shape
    n_mels = first_spectrogram_shape[1]

    # The CNN model expects an extra channel dimension, so we'll add it in the dataset.
    train_ds = train_ds.map(add_channel_dim)
    val_ds = val_ds.map(add_channel_dim)
    test_ds = test_ds.map(add_channel_dim)

    # Makes the datasets endless
    train_ds = train_ds.repeat()
    val_ds = val_ds.repeat()

    return (train_ds, train_size), (val_ds, val_size), (test_ds, test_size), n_mels, train_data


def build_nn(n_mels, num_classes=len(CLASSES)):
    inp = Input(shape=(None, n_mels, 1), name="inp")

    conv2d = Conv2D(filters=16, kernel_size=(3,3), padding="same")(inp)
    conv2d = Conv2D(filters=32, kernel_size=(3,3), padding="same")(conv2d)
    conv2d = Dropout(0.2)(conv2d)
    conv2d = GlobalAveragePooling2D()(conv2d)

    conv1d = Reshape((-1, n_mels))(inp)
    conv1d = Conv1D(filters=16, kernel_size=3, padding="same")(conv1d)
    conv1d = Conv1D(filters=32, kernel_size=3, padding="same")(conv1d)
    conv1d = Dropout(0.2)(conv1d)
    conv1d = GlobalAveragePooling1D()(conv1d)


    both_branches = Concatenate()([conv2d, conv1d])

    x = Dense(512, activation="relu")(both_branches)
    x = Dense(256, activation="relu")(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inp, outputs=out)
    #optimizer = tf.keras.optimizers.Adam(learning_rate=0.003)

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit_model(model, val_size, train_size):
    train_labels = [y for _, y in train_data]
    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels),
        y=train_labels
    )

    class_weights = dict(enumerate(class_weights_array))
    print("Class weights:", class_weights)

    callbacks = [
        #EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
        ModelCheckpoint(f"{OUT_DIR}/complex_cnn_model.keras", save_best_only=True, monitor="val_loss"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.75, patience=15, min_delta=0.005)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=NUM_EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,
        steps_per_epoch=train_size // BATCH_SIZE,
        validation_steps=val_size // BATCH_SIZE
    )

    return history


def plot_accuracy(history):
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history.get('val_accuracy', []), label='val')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(OUT_DIR, 'accuracy.png')
    plt.savefig(out_path)
    plt.close()


if __name__ == "__main__":
    train, val, test, n_mels, train_data = load_data()

    model = build_nn(n_mels)
    #model = load_model("emo-db/cnn_bigger_model.keras")
    model.summary()

    train_ds, train_size = train
    val_ds, val_size = val
    test_ds, test_size = test

    history = fit_model(model, val_size, train_size)

    # Evaluate
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test loss: {test_loss:.4f}  Test acc: {test_acc:.4f}")

    y_true = np.concatenate([y.numpy().reshape(-1) for _, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("Classification report:")
    cr = classification_report(y_true, y_pred, target_names=CLASSES)
    print(cr)

    print("Confusion matrix:")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    print(cm)

    plot_accuracy(history)
