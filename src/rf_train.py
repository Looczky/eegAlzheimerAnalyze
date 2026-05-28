import argparse
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

from models.base import EEGLazyDataset
from utils import unique_sorted_string

PROJECT_ROOT = Path(__file__).parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Train Random Forest on EEG")

    parser.add_argument('-g', '--groups', type=unique_sorted_string)
    parser.add_argument('-f', '--fold', type=int, default=0)

    return parser.parse_args()


def load_data(groups: str, fold_id: int):

    data_path = PROJECT_ROOT / f'preprocessed_data_derived_{groups}'
    fold_dir = data_path / f"fold_{fold_id}"

    train_dataset = EEGLazyDataset(
        fold_dir / "train_X.npy",
        fold_dir / "train_y.npy"
    )

    val_dataset = EEGLazyDataset(
        fold_dir / "val_X.npy",
        fold_dir / "val_y.npy"
    )

    test_dataset = EEGLazyDataset(
        fold_dir / "test_X.npy",
        fold_dir / "test_y.npy"
    )

    return train_dataset, val_dataset, test_dataset


def dataset_to_numpy(dataset):

    X = []
    y = []

    for sample, label in dataset:

        # Convert tensor -> numpy if needed
        if hasattr(sample, "numpy"):
            sample = sample.numpy()

        # FLATTEN EEG
        sample = sample.flatten()

        X.append(sample)
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    return X, y


def main():

    args = parse_args()

    train_data, val_data, test_data = load_data(
        groups=args.groups,
        fold_id=args.fold
    )

    X_train, y_train = dataset_to_numpy(train_data)
    X_val, y_val = dataset_to_numpy(val_data)
    X_test, y_test = dataset_to_numpy(test_data)

    print("Train shape:", X_train.shape)
    print("Val shape:", X_val.shape)
    print("Test shape:", X_test.shape)

    # Optional balanced weighting
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )

    class_weight_dict = {
        cls: w for cls, w in zip(classes, weights)
    }

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight_dict
    )

    print("Training Random Forest...")

    model.fit(X_train, y_train)

    # Validation
    val_preds = model.predict(X_val)

    val_acc = accuracy_score(y_val, val_preds)

    print(f"\nValidation Accuracy: {val_acc:.4f}")

    # Test
    test_preds = model.predict(X_test)

    test_acc = accuracy_score(y_test, test_preds)

    print(f"\nTest Accuracy: {test_acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, test_preds))


if __name__ == "__main__":
    main()