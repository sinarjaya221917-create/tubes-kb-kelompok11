import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# Hyperparameter default (dipakai Baseline W12 dan GA+NN W13)
DEFAULT_HPARAMS = {
    "filters_1": 32,
    "filters_2": 64,
    "kernel_size": 3,
    "dense_units": 64,
    "dropout_rate": 0.3,
    "learning_rate": 1e-3,
    "batch_size": 32,
}


def build_1d_cnn(
    input_shape: tuple,
    num_classes: int = 4,
    filters_1: int = 32,
    filters_2: int = 64,
    kernel_size: int = 3,
    dense_units: int = 64,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    seed: int = 42
):
    tf.keras.utils.set_random_seed(seed)
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(filters=filters_1, kernel_size=kernel_size, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=filters_2, kernel_size=kernel_size, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),

        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def evaluate_split(model, X_s, y_s):
    probs = model.predict(X_s, verbose=0)
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_s, preds)),
        "precision_macro": float(precision_score(y_s, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_s, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_s, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_s, preds, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_s, preds, labels=[0, 1, 2, 3]).tolist()
    }


def train_and_evaluate_cnn(
    X_train, y_train, X_val, y_val, X_test, y_test,
    epochs: int = 40, batch_size: int = None, seed: int = 42, verbose: int = 0,
    hparams: dict = None, patience: int = 7
):
    """
    Training 1D-CNN dengan EarlyStopping (val_loss) lalu evaluasi val & test.
    hparams=None -> konfigurasi default (Baseline). batch_size eksplisit meng-override hparams.
    """
    hp = dict(DEFAULT_HPARAMS)
    if hparams:
        hp.update(hparams)
    if batch_size is not None:
        hp["batch_size"] = batch_size

    start_time = time.time()
    model = build_1d_cnn(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        filters_1=int(hp["filters_1"]), filters_2=int(hp["filters_2"]),
        kernel_size=int(hp["kernel_size"]), dense_units=int(hp["dense_units"]),
        dropout_rate=float(hp["dropout_rate"]), learning_rate=float(hp["learning_rate"]),
        seed=seed
    )
    es = callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=int(hp["batch_size"]),
        callbacks=[es],
        verbose=verbose
    )
    train_time = time.time() - start_time

    metrics = {
        "val": evaluate_split(model, X_val, y_val),
        "test": evaluate_split(model, X_test, y_test),
        "train_time_sec": round(train_time, 3),
        "n_channels": int(X_train.shape[2]),
        "epochs_run": len(history.history["loss"]),
        "n_params": int(model.count_params()),
        "hparams": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in hp.items()},
    }
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    return model, hist, metrics
