from __future__ import annotations
from typing import Callable
import numpy as np
import torch.nn as nn
from experiments.common.baselines import build_sota
from experiments.common.train_utils import TrainResult, train_regressor
from configs.common import EPOCHS

def build_kan(seed: int) -> nn.Module:
    return build_sota('KAN', seed)

def train_kan(fn: Callable[[np.ndarray], np.ndarray], seed: int, epochs: int=EPOCHS) -> TrainResult:
    return train_regressor(build_kan(seed), fn, seed, epochs=epochs)
