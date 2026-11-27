from pathlib import Path

import joblib
import pandas as pd


def save_ml_model(model, file_path):
    """Save a fitted machine learning model with joblib.

    Args:
        model (object): Fitted estimator or pipeline to serialize.
        file_path (str | Path): Model destination. Parent directories are created as
            needed.
    """
    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the trained model.
    joblib.dump(model, file_path)


def load_ml_model(file_path):
    """Load a previously saved joblib model.

    Args:
        file_path (str | Path): Path to the saved estimator or pipeline.

    Returns:
        object: Deserialized machine learning model.
    """
    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Load and return the saved model.
    model = joblib.load(file_path)

    return model


def save_torch_model(model, file_path):
    """Save a PyTorch model's parameter and buffer state.

    Args:
        model (torch.nn.Module): PyTorch model whose state dictionary is saved.
        file_path (str | Path): Checkpoint destination. Parent directories are created
            as needed.
    """
    import torch

    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the model's learned parameters.
    torch.save(model.state_dict(), file_path)


def load_torch_model(model, file_path):
    """Load saved weights into an initialized model and enable evaluation mode.

    Args:
        model (torch.nn.Module): PyTorch model with the architecture expected by the
            checkpoint.
        file_path (str | Path): Path to the saved PyTorch state dictionary.

    Returns:
        torch.nn.Module: The supplied model with its saved weights loaded in place.

    Raises:
        RuntimeError: If the checkpoint keys or tensor shapes do not match the model.
    """
    import torch

    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Load the saved parameters onto the CPU.
    state_dict = torch.load(
        file_path,
        map_location="cpu",
        weights_only=True
    )

    # Apply the saved parameters to the model.
    model.load_state_dict(state_dict)

    # Set the model to evaluation mode.
    model.eval()

    return model


def save_results(results, file_path):
    """Write an experiment result table to CSV.

    Args:
        results (pd.DataFrame): DataFrame to save without its index.
        file_path (str | Path): CSV destination. Parent directories are created as
            needed.
    """
    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the results without the DataFrame index.
    results.to_csv(file_path, index=False)