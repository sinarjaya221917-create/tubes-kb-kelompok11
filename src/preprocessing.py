import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def split_and_scale(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """
    Stratified split 70% Train / 15% Validation / 15% Test tanpa data leakage.
    Scaler (per channel) di-fit HANYA pada data train.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    n_train, t_steps, n_channels = X_train.shape
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(
        X_train.reshape(-1, n_channels)
    ).reshape(n_train, t_steps, n_channels)
    X_val_scaled = scaler.transform(
        X_val.reshape(-1, n_channels)
    ).reshape(X_val.shape[0], t_steps, n_channels)
    X_test_scaled = scaler.transform(
        X_test.reshape(-1, n_channels)
    ).reshape(X_test.shape[0], t_steps, n_channels)

    return (X_train_scaled, y_train), (X_val_scaled, y_val), (X_test_scaled, y_test), scaler
