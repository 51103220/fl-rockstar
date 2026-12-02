from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.utils.data import DataLoader


class HealClient:
    def __init__(
        self,
        node_id: int,
        model: nn.Module,
        data_loader: DataLoader,
        lr: float = 0.01,
        weight_decay: float = 0.01,
        device: str = "cpu",
    ):
        self.id = node_id
        self.model = model.to(device)
        self.data_loader = data_loader
        self.alive = True
        self.device = device
        self.optimizer = SGD(
            self.model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
        self.criterion = nn.CrossEntropyLoss()

    def get_state(self) -> dict:
        return {k: v.clone() for k, v in self.model.state_dict().items()}

    def train_local(self, epochs: int = 1) -> dict:
        self.model.train()
        for _ in range(epochs):
            for X, y in self.data_loader:
                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(X), y)
                loss.backward()
                self.optimizer.step()
        return self.get_state()

    def receive_global(self, hub_states: List[dict]) -> None:
        if not hub_states:
            return
        avg_sd = {}
        for key in hub_states[0]:
            avg_sd[key] = torch.stack([s[key].float() for s in hub_states]).mean(0)
        self.model.load_state_dict(avg_sd)


class HealHub(HealClient):
    def __init__(self, *args, hub_local_epochs: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._client_models: List[dict] = []
        self.hub_local_epochs = hub_local_epochs

    def receive_from_client(self, state: dict) -> None:
        self._client_models.append(state)

    def aggregate_clients(self) -> dict:
        all_models = list(self._client_models)

        if self.hub_local_epochs > 0:
            hub_state = self.train_local(epochs=self.hub_local_epochs)
            all_models.append(hub_state)

        if not all_models:
            return self.get_state()

        avg_sd = {}
        for key in all_models[0]:
            avg_sd[key] = torch.stack([s[key].float() for s in all_models]).mean(0)
        self.model.load_state_dict(avg_sd)
        self._client_models.clear()
        return self.get_state()

    def aggregate_hubs(self, other_hub_states: List[dict]) -> None:
        all_states = [self.get_state()] + other_hub_states
        avg_sd = {}
        for key in all_states[0]:
            avg_sd[key] = torch.stack([s[key].float() for s in all_states]).mean(0)
        self.model.load_state_dict(avg_sd)
