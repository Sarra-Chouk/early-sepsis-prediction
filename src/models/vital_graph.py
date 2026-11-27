"""Shared vital-sign graph architecture from notebooks 05 and 06."""

import torch
from torch import nn
from torch.nn import functional as F

from src.features.model_inputs import VITAL_SIGNS

HIDDEN_SIZE = 32
HEADS = 4
N_VITALS = len(VITAL_SIGNS)


class GraphAttention(nn.Module):

    def __init__(self, adjacency):
        """Initialize masked multi-head attention for a vital-sign graph.

        Args:
            adjacency (torch.Tensor): Square Boolean mask in vital-node order indicating
                allowed attention pairs.
        """
        super().__init__()

        self.head_dim = HIDDEN_SIZE // HEADS

        self.projection = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)

        self.att_source = nn.Parameter(torch.empty(HEADS, self.head_dim))

        self.att_target = nn.Parameter(torch.empty(HEADS, self.head_dim))

        nn.init.xavier_uniform_(self.att_source)
        nn.init.xavier_uniform_(self.att_target)

        self.register_buffer("adjacency", adjacency.clone())

    def forward(self, h):
        """Aggregate neighboring vital representations with masked attention.

        Args:
            h (torch.Tensor): Tensor shaped (batch size, hours, vital nodes, hidden
                size).

        Returns:
            torch.Tensor: Tensor of the same shape containing the residual attention
                update.
        """
        z = self.projection(h).reshape(*h.shape[:-1], HEADS, self.head_dim)

        source = (z * self.att_source).sum(-1)
        target = (z * self.att_target).sum(-1)

        source = source.permute(0, 1, 3, 2)
        target = target.permute(0, 1, 3, 2)

        # Attention between pairs of vital signs
        scores = F.leaky_relu(source.unsqueeze(-1) + target.unsqueeze(-2), negative_slope=0.2)

        # Only allow connections present in the graph
        scores = scores.masked_fill(~self.adjacency, float("-inf"))

        attention = scores.softmax(dim=-1)

        # Aggregate neighbouring node features
        output = torch.einsum("bthij,btjhd->btihd", attention, z)

        return h + F.elu(output.flatten(-2))


class VitalGraphModel(nn.Module):

    def __init__(
        self, vital_indices, other_indices, adjacency=None, use_other=False, use_history=True
    ):
        """Initialize a vital-sign predictor with optional graph and context layers.

        Args:
            vital_indices (list[list[int]]): Input feature column indices grouped by
                vital node.
            other_indices (list[int]): Input feature column indices for the patient
                context branch.
            adjacency (torch.Tensor | None): Boolean graph mask, or None to bypass graph
                attention.
            use_other (bool): Whether to encode and concatenate the context sequence.
            use_history (bool): Whether to encode vital history with an LSTM or project
                each hour independently.
        """
        super().__init__()

        self.use_other = use_other
        self.use_history = use_history
        self.node_input_size = len(vital_indices[0])

        self.register_buffer("vital_idx", torch.tensor(vital_indices))

        self.register_buffer("other_idx", torch.tensor(other_indices))

        # Temporal encoder (V1–V4) or current-hour encoder (V5)
        if use_history:
            self.vital_lstm = nn.LSTM(
                input_size=self.node_input_size, hidden_size=HIDDEN_SIZE, batch_first=True
            )
        else:
            self.vital_projection = nn.Linear(self.node_input_size, HIDDEN_SIZE)

        # Distinguish individual vital-sign nodes
        self.node_embedding = nn.Parameter(torch.randn(N_VITALS, HIDDEN_SIZE) * 0.02)

        # Graph layer (removed for V1)
        self.gat = GraphAttention(adjacency) if adjacency is not None else nn.Identity()

        # Combine vital-sign representations
        self.readout = nn.Sequential(nn.Linear(N_VITALS * HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU())

        input_size = HIDDEN_SIZE

        # Additional clinical variables for V4
        if use_other:

            self.other_lstm = nn.LSTM(
                input_size=len(other_indices), hidden_size=HIDDEN_SIZE, batch_first=True
            )

            input_size += HIDDEN_SIZE

        self.classifier = nn.Linear(input_size, 1)

    def forward(self, X):
        """Score each hour from the vital branches and optional patient context.

        Args:
            X (torch.Tensor): Tensor shaped (batch size, hours, input features) in model
                schema order.

        Returns:
            torch.Tensor: Sepsis logit tensor shaped (batch size, hours).
        """
        B, T, _ = X.shape

        # Shape: patients × hours × vital signs × features
        vitals = X[:, :, self.vital_idx]

        if self.use_history:

            # Process each vital sign's temporal history
            vitals = vitals.permute(0, 2, 1, 3).reshape(B * N_VITALS, T, self.node_input_size)

            h, _ = self.vital_lstm(vitals)

            # Restore graph structure at each hour
            h = h.reshape(B, N_VITALS, T, HIDDEN_SIZE).permute(0, 2, 1, 3)

        else:

            # Encode each hour independently (no LSTM)
            h = F.relu(self.vital_projection(vitals))

        h = h + self.node_embedding

        # Learn relationships between vital signs
        h = self.gat(h)

        # Combine all vital-sign nodes
        h = self.readout(h.flatten(-2))

        # Combine graph with other clinical information
        if self.use_other:

            other, _ = self.other_lstm(X[:, :, self.other_idx])

            h = torch.cat([h, other], dim=-1)

        # One prediction per ICU hour
        return self.classifier(h).squeeze(-1)


def load_graph_state(model, state):
    """Validate a graph checkpoint's schema and load its weights.

    Args:
        model (VitalGraphModel): Initialized graph model with the expected feature
            indices and adjacency.
        state (Mapping[str, torch.Tensor]): Checkpoint state dictionary containing
            parameters and schema buffers.

    Returns:
        VitalGraphModel: The supplied model with its weights loaded in place.

    Raises:
        ValueError: If feature index or adjacency buffers are missing or incompatible.
        RuntimeError: If the remaining state keys or parameter shapes are incompatible.
    """
    expected = dict(model.named_buffers())
    schema_keys = {"vital_idx", "other_idx", "gat.adjacency"}
    if schema_keys.intersection(expected) != schema_keys.intersection(state):
        raise ValueError("Graph checkpoint is missing expected input or adjacency buffers.")
    for key in schema_keys.intersection(expected):
        if not torch.equal(expected[key].cpu(), state[key].cpu()):
            raise ValueError(f"Graph checkpoint has incompatible {key}.")
    model.load_state_dict(state, strict=True)
    return model
