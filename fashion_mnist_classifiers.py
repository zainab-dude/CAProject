import argparse
import time
from typing import Dict, Tuple, List

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier


CLASS_NAMES: List[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    size: int,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a stratified subsample of given size."""
    if size is None or size >= len(X):
        return X, y

    splitter = StratifiedShuffleSplit(
        n_splits=1, train_size=size, random_state=random_state
    )
    idx = next(splitter.split(X, y))[0]
    return X[idx], y[idx]


def load_fashion_mnist(
    subset_train: int = None,
    subset_test: int = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Fashion-MNIST (60k train + 10k test) from OpenML.

    Returns X_train, y_train, X_test, y_test.
    """
    print("Loading data.....")
    dataset = fetch_openml(
        name="Fashion-MNIST", version=1, as_frame=False, parser="auto"
    )
    X = dataset["data"]
    y = dataset["target"]

    # Targets sometimes come as strings; convert to ints for metrics
    if y.dtype.kind in {"U", "S", "O"}:
        y = y.astype(int)

    if X.shape[0] == 70000:
        # Official split order: first 60k train, last 10k test
        X_train, y_train = X[:60000], y[:60000]
        X_test, y_test = X[60000:], y[60000:]
    else:
        # Fallback: stratified 85.7/14.3 split to approximate 60k/10k
        approx_train = int(round(X.shape[0] * (60000 / 70000)))
        X_train, y_train = stratified_subsample(X, y, approx_train, random_state)
        mask = np.ones(X.shape[0], dtype=bool)
        # build an index of selected
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=approx_train, random_state=random_state
        )
        train_idx = next(splitter.split(X, y))[0]
        mask[train_idx] = False
        X_test, y_test = X[mask], y[mask]

    if subset_train is not None:
        X_train, y_train = stratified_subsample(
            X_train, y_train, subset_train, random_state
        )
    if subset_test is not None:
        X_test, y_test = stratified_subsample(
            X_test, y_test, subset_test, random_state
        )

    return X_train, y_train, X_test, y_test


def build_models(
    random_state: int = 42,
    svm_kernel: str = "linear",
) -> Dict[str, Pipeline]:
    """Construct pipelines for four classifiers with scaling."""
    scaler = MinMaxScaler()

    models: Dict[str, Pipeline] = {
        "Decision Tree": Pipeline(
            steps=[
                ("scale", scaler),
                ("clf", DecisionTreeClassifier(random_state=random_state)),
            ]
        ),
        "Artificial Neural Network": Pipeline(
            steps=[
                ("scale", scaler),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(256,),
                        activation="relu",
                        learning_rate="adaptive",
                        batch_size=256,
                        alpha=1e-4,
                        max_iter=20,
                        random_state=random_state,
                        verbose=False,
                        early_stopping=True,
                        n_iter_no_change=5,
                    ),
                ),
            ]
        ),
        "k-Nearest Neighbour": Pipeline(
            steps=[
                ("scale", scaler),
                ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
            ]
        ),
    }

    if svm_kernel == "rbf":
        svm_clf = SVC(kernel="rbf", C=5.0, gamma="scale", random_state=random_state)
    else:
        # Default to faster linear SVM for quick experimentation
        svm_clf = LinearSVC(C=1.0, max_iter=5000, random_state=random_state)

    models["Support Vector Machine (SVM)"] = Pipeline(
        steps=[("scale", scaler), ("clf", svm_clf)]
    )

    return models


def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[float, float, float, float, np.ndarray]:
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f_measure = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return accuracy, precision, recall, f_measure, cm


def run_one(
    name: str,
    model: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    print("----------------------------------")
    print(f"Learning <{name}>")
    print("----------------------------------")
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    print("Classifying test data......")
    start_time = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - start_time

    accuracy, precision, recall, f_measure, cm = evaluate(y_test, y_pred)

    print("Evaluating results.....")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F-measure: {f_measure:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(
        f"Times - train: {train_time:.2f}s, inference: {infer_time:.2f}s\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate multiple classifiers on Fashion-MNIST",
    )
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", "dt", "ann", "svm", "knn"],
        help="Which model to run (default: all)",
    )
    parser.add_argument(
        "--svm-kernel",
        default="linear",
        choices=["linear", "rbf"],
        help="SVM kernel to use (default: linear)",
    )
    parser.add_argument(
        "--subset-train",
        type=int,
        default=5000,
        help=(
            "Optional stratified train subset size for quick runs. "
            "Use 60000 for full train."
        ),
    )
    parser.add_argument(
        "--subset-test",
        type=int,
        default=2000,
        help=(
            "Optional stratified test subset size for quick runs. "
            "Use 10000 for full test."
        ),
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed"
    )

    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_fashion_mnist(
        subset_train=args.subset_train,
        subset_test=args.subset_test,
        random_state=args.random_state,
    )

    models = build_models(random_state=args.random_state, svm_kernel=args.svm_kernel)

    selected: List[Tuple[str, Pipeline]]
    if args.model == "all":
        # Fix iteration order for consistent reporting
        ordered_names = [
            "Decision Tree",
            "Artificial Neural Network",
            "Support Vector Machine (SVM)",
            "k-Nearest Neighbour",
        ]
        selected = [(name, models[name]) for name in ordered_names]
    else:
        name_map = {
            "dt": "Decision Tree",
            "ann": "Artificial Neural Network",
            "svm": "Support Vector Machine (SVM)",
            "knn": "k-Nearest Neighbour",
        }
        selected = [(name_map[args.model], models[name_map[args.model]])]

    for name, model in selected:
        run_one(name, model, X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
