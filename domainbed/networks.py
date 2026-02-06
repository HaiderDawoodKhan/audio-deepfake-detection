# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

"""Neural network backbones.

This repo has been adapted for audio deepfake / anti-spoofing.
Vision backbones (ResNet/ViT/etc) are intentionally removed.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class Identity(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


def _load_module_from_file(module_name: str, file_path: Path):
    """Load a python module from an arbitrary path (works for folders with hyphens)."""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _as_batch_waveform(x: torch.Tensor) -> torch.Tensor:
    """Normalize audio tensor to shape (B, T)."""
    if x.ndim == 1:
        return x.unsqueeze(0)
    if x.ndim == 2:
        return x
    if x.ndim == 3:
        # (B, 1, T) or (B, T, 1)
        if x.shape[1] == 1:
            return x[:, 0, :]
        if x.shape[2] == 1:
            return x[:, :, 0]
    raise ValueError(f"Expected waveform with shape (B,T) / (B,1,T) / (B,T,1); got {tuple(x.shape)}")


class RawNet2Featurizer(nn.Module):
    """RawNet2 (end-to-end) as a DomainBed featurizer.

    We expose embeddings by capturing the output of fc1_gru with a forward hook.
    """

    def __init__(self, hparams: Dict[str, Any]):
        super().__init__()

        rawnet_model_path = Path(__file__).resolve().parent / "rawnet2-antispoofing" / "model.py"
        rawnet_module = _load_module_from_file("domainbed_rawnet2_model", rawnet_model_path)
        RawNet = rawnet_module.RawNet

        d_args = {
            "first_conv": int(hparams.get("rawnet2_first_conv", 128)),
            "in_channels": int(hparams.get("rawnet2_in_channels", 1)),
            "filts": hparams.get(
                "rawnet2_filts",
                [128, [128, 128], [128, 512], [512, 512]],
            ),
            "gru_node": int(hparams.get("rawnet2_gru_node", 1024)),
            "nb_gru_layer": int(hparams.get("rawnet2_nb_gru_layer", 3)),
            "nb_fc_node": int(hparams.get("rawnet2_nb_fc_node", 1024)),
            "nb_classes": int(hparams.get("rawnet2_nb_classes", 2)),
        }

        # DomainBed will move the module to GPU later; RawNet2 internally uses
        # its own `device` attribute, so we update it dynamically in forward().
        self.rawnet = RawNet(d_args=d_args, device=torch.device("cpu"))
        self.n_outputs = d_args["nb_fc_node"]

        self._last_emb: Optional[torch.Tensor] = None

        def _hook(_module, _inputs, output):
            self._last_emb = output

        self.rawnet.fc1_gru.register_forward_hook(_hook)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_batch_waveform(x).float()

        # Keep RawNet2's internal device fields in sync.
        device = x.device
        if getattr(self.rawnet, "device", None) != device:
            self.rawnet.device = device
            if hasattr(self.rawnet, "Sinc_conv") and hasattr(self.rawnet.Sinc_conv, "device"):
                self.rawnet.Sinc_conv.device = device

        self._last_emb = None
        _ = self.rawnet(x, is_test=False)
        if self._last_emb is None:
            raise RuntimeError("RawNet2 embedding hook did not fire; fc1_gru may be missing.")
        return self._last_emb


class AASISTFeaturizer(nn.Module):
    """AASIST as a DomainBed featurizer.

    The AASIST `Model` returns (embedding, logits). We use the embedding.
    """

    def __init__(self, hparams: Dict[str, Any]):
        super().__init__()

        aasist_model_path = Path(__file__).resolve().parent / "aasist" / "models" / "AASIST.py"
        aasist_module = _load_module_from_file("domainbed_aasist_model", aasist_model_path)
        AASISTModel = aasist_module.Model

        d_args = {
            "nb_samp": int(hparams.get("aasist_nb_samp", 64600)),
            "first_conv": int(hparams.get("aasist_first_conv", 128)),
            "filts": hparams.get(
                "aasist_filts",
                [70, [1, 32], [32, 32], [32, 64], [64, 64]],
            ),
            "gat_dims": hparams.get("aasist_gat_dims", [64, 32]),
            "pool_ratios": hparams.get("aasist_pool_ratios", [0.5, 0.7, 0.5, 0.5]),
            "temperatures": hparams.get("aasist_temperatures", [2.0, 2.0, 100.0, 100.0]),
        }

        self.aasist = AASISTModel(d_args)
        self.n_outputs = 5 * int(d_args["gat_dims"][1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_batch_waveform(x).float()
        emb, _logits = self.aasist(x, Freq_aug=False)
        return emb


class SSLFeaturizer(nn.Module):
    """SSL anti-spoofing model as a DomainBed featurizer.

    The SSL model returns logits only; we capture the embedding by hooking the
    input to `out_layer`.
    """

    def __init__(self, hparams: Dict[str, Any]):
        super().__init__()

        ssl_model_path = Path(__file__).resolve().parent / "SSL_Anti-spoofing" / "model.py"
        try:
            ssl_module = _load_module_from_file("domainbed_ssl_model", ssl_model_path)
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "SSL backbone requires additional dependencies (notably `fairseq`). "
                "Install SSL_Anti-spoofing requirements or choose a different audio_backbone."
            ) from e

        SSLModel = ssl_module.Model
        device = torch.device("cpu")

        # The upstream SSL model expects an `args` object; dict works for our usage.
        args = {"ssl_cp_path": hparams.get("ssl_cp_path", None)}
        self.ssl = SSLModel(args=args, device=device)

        self._last_emb: Optional[torch.Tensor] = None

        def _pre_hook(_module, inputs):
            # inputs is a tuple; first element is last_hidden
            self._last_emb = inputs[0]

        self.ssl.out_layer.register_forward_pre_hook(_pre_hook)
        self.n_outputs = int(self.ssl.out_layer.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_batch_waveform(x).float()
        # SSL code expects (B, T, 1)
        if x.ndim == 2:
            x = x.unsqueeze(-1)

        self._last_emb = None
        _ = self.ssl(x)
        if self._last_emb is None:
            raise RuntimeError("SSL embedding hook did not fire; out_layer may be missing.")
        return self._last_emb


def Featurizer(input_shape, hparams):
    """Select an audio backbone.

    Set `hparams['audio_backbone']` to one of: rawnet2 | aasist | aasist-l | ssl
    """
    backbone = str(hparams.get("audio_backbone", "rawnet2")).lower()
    if backbone in {"rawnet2", "rawnet"}:
        return RawNet2Featurizer(hparams)
    if backbone in {"aasist", "aasist-l", "aasist_l", "aasistl"}:
        return AASISTFeaturizer(hparams)
    if backbone in {"ssl", "wav2vec", "xlsr"}:
        return SSLFeaturizer(hparams)
    raise NotImplementedError(f"Unknown audio_backbone: {backbone}")


def Classifier(in_features, out_features, is_nonlinear=False):
    if is_nonlinear:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, in_features // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 2, in_features // 4),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 4, out_features),
        )
    return torch.nn.Linear(in_features, out_features)


class WholeFish(nn.Module):
    def __init__(self, input_shape, num_classes, hparams, weights=None):
        super(WholeFish, self).__init__()
        featurizer = Featurizer(input_shape, hparams)
        classifier = Classifier(
            featurizer.n_outputs,
            num_classes,
            hparams['nonlinear_classifier'])
        self.net = nn.Sequential(
            featurizer, classifier
        )
        if weights is not None:
            self.load_state_dict(copy.deepcopy(weights))

    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))

    def forward(self, x):
        return self.net(x)
