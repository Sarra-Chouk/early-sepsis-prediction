"""Single-layer GRU and LSTM baselines from notebook 04."""

from torch import nn


class SepsisModel(nn.Module):

    def __init__(self, model_type, input_size, hidden_size=64):
        """Initialize a single-layer recurrent sepsis predictor.

        Args:
            model_type (str): "GRU" for a GRU, or "LSTM" for an LSTM.
            input_size (int): Number of input features per hour.
            hidden_size (int): Number of recurrent hidden units.
        """
        super().__init__()

        recurrent = nn.GRU if model_type == "GRU" else nn.LSTM

        self.rnn = recurrent(
            input_size=input_size, hidden_size=hidden_size, num_layers=1, batch_first=True
        )

        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, X):
        """Predict a sepsis logit for every input hour.

        Args:
            X (torch.Tensor): Tensor shaped (batch size, hours, input features).

        Returns:
            torch.Tensor: Logit tensor shaped (batch size, hours).
        """
        output, _ = self.rnn(X)

        return self.classifier(output).squeeze(-1)
