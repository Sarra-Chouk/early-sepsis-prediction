from pathlib import Path

import joblib
import pandas as pd


def save_ml_model(model, file_path):
    """
    Save a trained machine learning model.

    Args:
        model (object): The trained machine learning model to save.
        file_path (str or Path): Destination path for the model file.

    Returns:
        None
    """

    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the trained model.
    joblib.dump(model, file_path)


def load_ml_model(file_path):
    """
    Load a previously saved machine learning model.

    Args:
        file_path (str or Path): Path to the saved model file.

    Returns:
        object: The loaded machine learning model.
    """

    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Load and return the saved model.
    model = joblib.load(file_path)

    return model


def save_torch_model(model, file_path):
    """
    Save the learned parameters of a PyTorch model.

    Args:
        model (torch.nn.Module): The trained PyTorch model.
        file_path (str or Path): Destination path for the model parameters.

    Returns:
        None
    """

    import torch

    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the model's learned parameters.
    torch.save(model.state_dict(), file_path)


def load_torch_model(model, file_path):
    """
    Load saved parameters into an existing PyTorch model.

    Args:
        model (torch.nn.Module): An initialized model with the same architecture.
        file_path (str or Path): Path to the saved model parameters.

    Returns:
        torch.nn.Module: The model with its saved parameters loaded.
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
    """
    Save experiment results to a CSV file.

    Args:
        results (pandas.DataFrame): DataFrame containing experiment results.
        file_path (str or Path): Destination path for the CSV file.

    Returns:
        None
    """

    # Convert the provided path into a Path object.
    file_path = Path(file_path)

    # Create the destination directory if it does not exist.
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the results without the DataFrame index.
    results.to_csv(file_path, index=False)