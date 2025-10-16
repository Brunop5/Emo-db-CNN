import os
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from keras.losses import SparseCategoricalCrossentropy
from keras.models import Model, load_model
from keras.layers import Input, Dense, Conv2D, GlobalAveragePooling2D, \
    Conv1D, GlobalAveragePooling1D,Reshape, Concatenate, Dropout, Lambda, TimeDistributed
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

"""g0 = tf.config.list_physical_devices('GPU')[0]
tf.config.set_visible_devices(g0, 'GPU')
tf.config.experimental.set_memory_growth(g0, True)
keras.mixed_precision.set_global_policy("mixed_float16")"""

CLASSES = ["anger", "boredom", "disgust", 
           "fear", "happy", "neutral", "sadness"]

BASE_DIR = "emo-db/data-speakers"
OUT_DIR = "emo-db"

NPZ_KEYS = ["LOG_MEL_IMAGE", "MFCC", "MEDC"]
SPEC_KEYS = {"LOG_MEL_IMAGE", "MFCC", "MEDC"}

NUM_EPOCHS = 200
BATCH_SIZE = 4


le = LabelEncoder()
encoded_labels = le.fit_transform(CLASSES)


SPEAKERS_GND_AGE = {
    "03" : {"age": 31, "gnd":"m"},
    "08" : {"age": 34, "gnd":"f"},
    "09" : {"age": 21, "gnd":"f"},
    "10" : {"age": 32, "gnd":"m"},
    "11" : {"age": 26, "gnd":"m"},
    "12" : {"age": 30, "gnd":"m"},
    "13" : {"age": 32, "gnd":"f"},
    "14" : {"age": 35, "gnd":"f"},
    "15" : {"age": 25, "gnd":"m"},
    "16" : {"age": 31, "gnd":"f"}
}

TEST_SPEAKERS = {"15", "16"}
VAL_SPEAKERS = {"11", "13"}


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
            
            # logmel, mfcc, medc
            features = [self.min_max_normalization(np_data[key].astype(np.float32).T) for key in self.keys]
            features[1] = np.pad(features[1], ((0,0), (0, 128 - features[1].shape[1])), mode="constant")

            arr = np.stack(features, axis=2)  # (T, 128, 3)
            
            yield arr, int(y)


def load_npz(base_dir, emotions=CLASSES):
    if emotions is None:
        emotions = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    speakers = [f"EMO-DB-{spk}" for spk in SPEAKERS_GND_AGE.keys()]


    X = []
    y = []
    spk = []

    for emo in emotions:
        emotion_path = os.path.join(base_dir, emo)
        if not os.path.isdir(emotion_path):
            print(f"Skipping missing word folder: {emotion_path}")
            continue
        
        label = encoded_labels[CLASSES.index(emo)]
        for speaker in speakers:
            speaker_path = os.path.join(emotion_path, speaker)
            
            if not os.path.isdir(speaker_path):
                print(f"Skipping missing word folder: {speaker_path}")
                continue
            for fname in os.listdir(speaker_path):
                fpath = os.path.join(speaker_path, fname)
                X.append(fpath)
                y.append(label)
                spk.append(speaker)

    return X, y, spk


def train_val_test_split(data, split_ratio=(0.7, 0.15, 0.15), seed=42):
    assert sum(split_ratio) == 1, "Split ratios must sum to 1."
    train_data, val_test_data = train_test_split(data, test_size=1 - split_ratio[0], random_state=seed)
    val_data, test_data = train_test_split(val_test_data, test_size=0.5, random_state=seed)
    return train_data, val_data, test_data

def split_by_speakers(data):
    train, val, test = [], [], []

    label_counts_train = dict(zip(CLASSES, [0 for _ in range(len(CLASSES))]))
    label_counts_val = dict(zip(CLASSES, [0 for _ in range(len(CLASSES))]))
    label_counts_test = dict(zip(CLASSES, [0 for _ in range(len(CLASSES))]))


    for p, l, s in data:
        if s[7:] in TEST_SPEAKERS:
            label_counts_test[CLASSES[l]] += 1
            test.append((p,l))
        elif s[7:] in VAL_SPEAKERS:
            label_counts_val[CLASSES[l]] += 1
            val.append((p,l))
        else:
            label_counts_train[CLASSES[l]] += 1
            train.append((p,l))

    print(label_counts_train, label_counts_val, label_counts_test)
    return train, val, test


def create_dataset(generator_instance, batch_size=BATCH_SIZE):
    output_signature = (
        tf.TensorSpec(shape=(None, None, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32)
    )

    dataset = tf.data.Dataset.from_generator(
        lambda: generator_instance,
        output_signature=output_signature
    )
    
    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes=([None, None, 3], []),
        padding_values=(tf.constant(0.0, dtype=tf.float32), tf.constant(0, dtype=tf.int32))
    )
    
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, len(generator_instance)


def add_channel_dim(audio, label):
    return tf.expand_dims(audio, -1), label


def load_data():
    file_paths, labels, speakers = load_npz(BASE_DIR)
    print("Loaded samples:", len(file_paths))

    #train_data, val_data, test_data = train_val_test_split(list(zip(file_paths, labels)), split_ratio=(0.7, 0.15, 0.15), seed=42)
    train_data, val_data, test_data = split_by_speakers(list(zip(file_paths, labels, speakers)))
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

    # Makes the datasets endless
    train_ds = train_ds.shuffle(2048, reshuffle_each_iteration=False)

    return (train_ds, train_size), (val_ds, val_size), (test_ds, test_size), n_mels, train_data


def build_nn(n_mels, num_classes=len(CLASSES)):
    inp = Input(shape=(None, 128, 3))
    
    # 2D branch (time × freq as image)
    b2d = Conv2D(16, (3,3), padding="same")(inp)
    b2d = Conv2D(32, (3,3), padding="same")(b2d)
    b2d = Dropout(0.3)(b2d)
    b2d = GlobalAveragePooling2D()(b2d)  # -> (batch, 32)

    # 1D branch (along time)
    b1d_in = Reshape((-1, n_mels))(inp)  # (batch, time, n_mels)
    b1d = Conv1D(16, 3, padding="same")(b1d_in)
    b1d = Conv1D(32, 3, padding="same")(b1d)
    b1d = Dropout(0.3)(b1d)
    b1d = GlobalAveragePooling1D()(b1d)  # -> (batch, 32)

    # Merge
    x = Concatenate()([b2d, b1d])        # (batch, 64)
    x = Dense(256, activation="relu")(x)
    x = Dense(128, activation="relu")(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inp, outputs=out)
    #optimizer = tf.keras.optimizers.Adam(learning_rate=0.003)

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit_model(model, train_ds, train_size, val_ds):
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
        ModelCheckpoint(f"{OUT_DIR}/cnn_model_speakers.keras", save_best_only=True, monitor="val_loss"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.75, patience=3, min_delta=0.005)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=NUM_EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    return history


def plot_accuracy(history):
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history.get('val_loss', []), label='val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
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

    history = fit_model(model, train_ds, train_size, val_ds)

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
