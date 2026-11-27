"""Train and evaluate padded, patient-level neural sequences."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.utils.config import SEED

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 4
SMOTE_WINDOW = 6
SMOTE_MAX_POSITIVES = 5000
NEURAL_BALANCING = ("No Balancing", "Weighted Loss", "Patient Oversampling")


def device_for_run(name=None, *, allow_mps=False):
    """Resolve the requested PyTorch device or select a default.

    Args:
        name (str | None): Explicit PyTorch device string, or None for automatic
            selection.
        allow_mps (bool): Whether automatic selection may use Apple MPS when CUDA is
            unavailable.

    Returns:
        torch.device: PyTorch device chosen from the override or the available backends.
    """
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cpu_state(model):
    """Prepare a model's state for portable checkpoint storage.

    Args:
        model (torch.nn.Module): PyTorch model whose parameters and buffers are
            exported.

    Returns:
        dict[str, torch.Tensor]: Mapping from state keys to detached CPU tensors.
    """
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def fit_preprocessor(patients):
    """Fit median imputation and standardization on training patient-hours.

    Args:
        patients (Sequence[tuple[np.ndarray, np.ndarray]]): Training sequences
            represented as (feature array, label array) pairs.

    Returns:
        Pipeline: Fitted preprocessing pipeline for subsequent split transformations.
    """
    pipeline = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    return pipeline.fit(np.concatenate([x for x, _ in patients]))


def transform_sequences(patients, preprocessor, *, stacked=False):
    """Transform patient inputs and convert each stay to float32 tensors.

    Args:
        patients (Sequence[tuple[np.ndarray, np.ndarray]]): Ordered (feature array,
            label array) pairs.
        preprocessor (Pipeline): Transformer already fitted on training patients.
        stacked (bool): Whether to transform concatenated features and split them back
            into stays.

    Returns:
        list[tuple[torch.Tensor, torch.Tensor]]: List of aligned (feature tensor, label
            tensor) pairs in patient order.
    """
    if stacked:
        offsets = np.cumsum([len(y) for _, y in patients])[:-1]
        inputs = np.split(preprocessor.transform(np.concatenate([x for x, _ in patients])), offsets)
    else:
        inputs = (preprocessor.transform(x) for x, _ in patients)
    return [
        (torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32))
        for x, (_, y) in zip(inputs, patients)
    ]


def positive_weight(patients):
    """Compute the negative-to-positive hour ratio for weighted loss.

    Args:
        patients (Sequence[tuple[torch.Tensor, torch.Tensor]]): Training stays
            represented as (feature tensor, label tensor) pairs.

    Returns:
        float: Ratio of negative hours to positive hours, with a minimum denominator of
            one.
    """
    labels = torch.cat([y for _, y in patients])
    return ((labels == 0).sum() / max((labels == 1).sum().item(), 1)).item()


def collate_batch(batch):
    """Pad variable-length patient sequences to a common batch length.

    Args:
        batch (Sequence[tuple[torch.Tensor, torch.Tensor]]): Sequence of (feature
            tensor, label tensor) pairs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Tuple of batch-first feature and label
            tensors, padded with zero features and -1 labels.
    """
    X, y = zip(*batch)
    X = pad_sequence(X, batch_first=True)
    y = pad_sequence(y, batch_first=True, padding_value=-1)
    return X, y


def make_smote_samples(patients, features, preprocessor, seed=SEED):
    """Generate synthetic positive training windows with SMOTE.

    Restore binary features to valid standardized values. Only the final hour of each
    synthetic window contributes a label to training.

    Args:
        patients (Sequence[tuple[torch.Tensor, torch.Tensor]]): Transformed training
            stays represented as CPU tensor pairs.
        features (list[str]): Ordered feature names used to locate binary columns.
        preprocessor (Pipeline): Fitted transformer containing the standard scaler.
        seed (int): Random seed for sampling observed windows and generating synthetic
            windows.

    Returns:
        list[tuple[torch.Tensor, torch.Tensor]]: List of synthetic (feature tensor,
            label tensor) windows.

    Raises:
        ValueError: If training has fewer than two positive hours or four negative
            hours.
    """
    rng = np.random.default_rng(seed)
    lengths = np.array([len(y) for X, y in patients])
    offsets = np.r_[0, np.cumsum(lengths)]
    labels = torch.cat([y for X, y in patients]).numpy()

    positive_hours = np.flatnonzero(labels == 1)
    negative_hours = np.flatnonzero(labels == 0)
    n_pos = min(len(positive_hours), SMOTE_MAX_POSITIVES, len(negative_hours) // 2)
    if n_pos < 2:
        raise ValueError("SMOTE requires at least 2 positive training hours and 4 negative hours.")

    selected = np.r_[
        rng.choice(positive_hours, size=n_pos, replace=False),
        rng.choice(negative_hours, size=2 * n_pos, replace=False),
    ]

    windows = []
    for hour in selected:
        patient_id = np.searchsorted(offsets[1:], hour, side="right")
        patient_hour = hour - offsets[patient_id]
        X = patients[patient_id][0]
        window = X[max(0, patient_hour - SMOTE_WINDOW + 1) : patient_hour + 1]
        if len(window) < SMOTE_WINDOW:
            padding = window[:1].repeat(SMOTE_WINDOW - len(window), 1)
            window = torch.cat([padding, window])
        windows.append(window.numpy())

    windows = np.array(windows, dtype=np.float32)
    window_labels = np.r_[np.ones(n_pos), np.zeros(2 * n_pos)]
    smote = SMOTE(random_state=seed, k_neighbors=min(5, n_pos - 1))
    balanced, _ = smote.fit_resample(windows.reshape(len(windows), -1), window_labels)
    synthetic = balanced[len(windows) :].reshape(-1, SMOTE_WINDOW, len(features))

    # SMOTE interpolates numeric values. Restore valid 0/1 observation flags
    # and binary demographics after interpolation in standardized space.
    scaler = preprocessor.named_steps["standardscaler"]
    binary_features = [
        i
        for i, col in enumerate(features)
        if col.endswith("_observed") or col in ("Gender", "Unit1", "Unit2")
    ]
    for i in binary_features:
        zero = (0 - scaler.mean_[i]) / scaler.scale_[i]
        one = (1 - scaler.mean_[i]) / scaler.scale_[i]
        synthetic[:, :, i] = np.where(
            abs(synthetic[:, :, i] - zero) <= abs(synthetic[:, :, i] - one), zero, one
        )

    samples = []
    for window in synthetic:
        labels = torch.full((SMOTE_WINDOW,), -1.0)
        labels[-1] = 1.0
        samples.append((torch.tensor(window, dtype=torch.float32), labels))
    return samples


@torch.no_grad()
def predict(model, loader, run_device):
    """Run neural inference and collect risks at labelled hours.

    Args:
        model (torch.nn.Module): Trained PyTorch model, switched to evaluation mode.
        loader (DataLoader): DataLoader that yields padded input and label tensors.
        run_device (torch.device): PyTorch device holding the model and used for
            inference.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of concatenated labels and
            sigmoid-transformed probabilities, excluding entries with label -1.
    """
    model.eval()

    probabilities = []
    labels = []

    for X, y in loader:

        X = X.to(run_device)
        y = y.to(run_device)

        logits = model(X)

        mask = y != -1

        probabilities.append(torch.sigmoid(logits[mask]).cpu().numpy())

        labels.append(y[mask].cpu().numpy())

    return np.concatenate(labels), np.concatenate(probabilities)


def sequence_loader(patients, *, shuffle=False, sampler=None):
    """Build a patient sequence loader with the project batch size and padding.

    Args:
        patients (Sequence[tuple[torch.Tensor, torch.Tensor]]): Collection of patient
            feature and label tensors.
        shuffle (bool): Whether to randomly permute patients when no sampler is
            supplied.
        sampler (Sampler | None): Optional PyTorch sampler controlling patient
            selection.

    Returns:
        DataLoader: DataLoader configured to batch and pad whole patient sequences.
    """
    return DataLoader(
        patients, batch_size=BATCH_SIZE, shuffle=shuffle, sampler=sampler, collate_fn=collate_batch
    )


def training_loader(patients, balancing, synthetic=()):
    """Build a training loader using the requested sampling strategy.

    Args:
        patients (list[tuple[torch.Tensor, torch.Tensor]]): List of transformed training
            patient sequences.
        balancing (str): Balancing label controlling patient oversampling, SMOTE
            augmentation, or ordinary shuffling.
        synthetic (Sequence[tuple[torch.Tensor, torch.Tensor]]): Synthetic sequence
            pairs to append in SMOTE mode.

    Returns:
        DataLoader: DataLoader over the selected training sequences.
    """
    if balancing == "Patient Oversampling":
        septic = np.array([int(y.max() > 0) for _, y in patients])
        counts = np.bincount(septic, minlength=2)
        weights = 1 / counts[septic]
        sampler = WeightedRandomSampler(weights, num_samples=len(patients), replacement=True)
        return sequence_loader(patients, sampler=sampler)
    if balancing == "SMOTE":
        patients = patients + list(synthetic)
    return sequence_loader(patients, shuffle=True)


def train_model(factory, patients, validation, balancing, seed, device, *, label, synthetic=()):
    """Train a sequence model and restore its best validation AUPRC checkpoint.

    Only labelled hours contribute to loss. Early stopping uses the configured patience
    and retains the first epoch attaining the highest AUPRC.

    Args:
        factory (Callable): Zero-argument callable returning an untrained PyTorch model.
        patients (list[tuple[torch.Tensor, torch.Tensor]]): List of transformed training
            patient sequences.
        validation (DataLoader): Validation DataLoader for scoring each epoch.
        balancing (str): Training strategy controlling weighted loss or sampling.
        seed (int): PyTorch seed applied before model initialization.
        device (torch.device): PyTorch device for training and inference.
        label (str): Run label included in epoch logs.
        synthetic (Sequence[tuple[torch.Tensor, torch.Tensor]]): Optional synthetic
            windows for SMOTE augmentation.

    Returns:
        tuple[torch.nn.Module, pd.DataFrame]: Tuple of the restored model and a
            DataFrame of per-epoch loss and validation AUPRC.
    """
    torch.manual_seed(seed)
    model = factory().to(device)
    loader = training_loader(patients, balancing, synthetic)
    weight = positive_weight(patients) if balancing == "Weighted Loss" else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_ap = -1
    best_state = None
    stalled = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        hours = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            mask = y != -1
            optimizer.zero_grad()
            loss = criterion(model(x)[mask], y[mask])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            valid_hours = mask.sum().item()
            total_loss += loss.item() * valid_hours
            hours += valid_hours

        labels, probabilities = predict(model, validation, device)
        ap = average_precision_score(labels, probabilities)
        loss = total_loss / hours
        history.append({"Epoch": epoch, "Train Loss": loss, "Validation AUPRC": ap})
        print(
            f"{label} | Epoch {epoch:02d} | Loss {loss:.4f} | Validation AUPRC {ap:.4f}", flush=True
        )
        if ap > best_ap:
            best_ap = ap
            best_state = deepcopy(model.state_dict())
            stalled = 0
        else:
            stalled += 1
            if stalled >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)
