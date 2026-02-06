# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import os
import torch
from torchvision import transforms
import torchvision.datasets.folder
from torch.utils.data import TensorDataset, Subset, ConcatDataset, Dataset
from torchvision.datasets import MNIST, ImageFolder
from torchvision.transforms.functional import rotate

DATASETS = [
    # Audio deepfake / anti-spoofing (ASVspoof-style)
    "MLAAD",

]

def get_dataset_class(dataset_name):
    """Return the dataset class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


def num_environments(dataset_name):
    return len(get_dataset_class(dataset_name).ENVIRONMENTS)


class MultipleDomainDataset:
    N_STEPS = 5001           # Default, subclasses may override
    CHECKPOINT_FREQ = 100    # Default, subclasses may override
    N_WORKERS = 8            # Default, subclasses may override
    ENVIRONMENTS = None      # Subclasses should override
    INPUT_SHAPE = None       # Subclasses should override

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


# ------------------------------------------------------------
# Audio deepfake / anti-spoofing datasets (ASVspoof-style)
# ------------------------------------------------------------


def _load_module_from_file(module_name, file_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def _as_path(p):
    from pathlib import Path
    return p if isinstance(p, Path) else Path(p)


def _normalize_audio_backbone_name(backbone: str) -> str:
    b = str(backbone).strip().lower()
    if b in {"rawnet", "rawnet2"}:
        return "rawnet2"
    if b in {"aasist", "aasist-l", "aasist_l", "aasistl"}:
        return "aasist-l" if b in {"aasist-l", "aasist_l", "aasistl"} else "aasist"
    if b in {"ssl", "wav2vec", "xlsr"}:
        return "ssl"
    return b


def _pad_or_crop_1d(x: torch.Tensor, num_samples: int, *, random_crop: bool, pad_mode: str) -> torch.Tensor:
    if x.ndim != 1:
        x = x.view(-1)
    n = int(num_samples)
    if x.numel() == n:
        return x
    if x.numel() > n:
        if random_crop:
            start = int(torch.randint(low=0, high=x.numel() - n + 1, size=(1,)).item())
        else:
            start = 0
        return x[start:start + n]

    if pad_mode == "zero":
        out = x.new_zeros((n,))
        out[: x.numel()] = x
        return out

    # repeat pad (default)
    if x.numel() == 0:
        return x.new_zeros((n,))
    reps = int((n + x.numel() - 1) // x.numel())
    out = x.repeat(reps)[:n]
    return out


class _XYAdapter(Dataset):
    """Adapt datasets that return (x,y,...) into (x,y) and enforce dtypes."""

    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            x, y = item[0], item[1]
        else:
            raise ValueError("Dataset item must be a tuple/list with at least (x,y)")

        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if torch.is_tensor(y):
            y = y.long()
        else:
            y = torch.tensor(y, dtype=torch.long)
        return x, y


class _FixedLengthWaveformAdapter(Dataset):
    def __init__(self, base_xy: Dataset, *, num_samples: int, random_crop: bool, pad_mode: str):
        self.base_xy = base_xy
        self.num_samples = int(num_samples)
        self.random_crop = bool(random_crop)
        self.pad_mode = str(pad_mode)

    def __len__(self):
        return len(self.base_xy)

    def __getitem__(self, idx):
        x, y = self.base_xy[idx]
        x = x.float().view(-1)
        x = _pad_or_crop_1d(x, self.num_samples, random_crop=self.random_crop, pad_mode=self.pad_mode)
        return x, y


def _default_asvspoof_paths(env_root, hparams):
    env_root = _as_path(env_root)
    proto_subdir = hparams.get("asvspoof_protocols_subdir", "ASVspoof2019_LA_cm_protocols")
    train_dirname = hparams.get("asvspoof_train_dirname", "ASVspoof2019_LA_train")
    protocol_fname = hparams.get("asvspoof_protocol_filename", "ASVspoof2019.LA.cm.train.trn.txt")
    protocols_dir = env_root / proto_subdir
    protocol_file = protocols_dir / protocol_fname
    train_dir = env_root / train_dirname
    return protocols_dir, protocol_file, train_dir


def _make_asvspoof_env_dataset(env_root, hparams):
    """Create a per-environment dataset from an ASVspoof-style folder.

    Expected layout (defaults; can be overridden via hparams):
      <env_root>/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
      <env_root>/ASVspoof2019_LA_train/flac/<utt>.flac
    """
    backbone = _normalize_audio_backbone_name(hparams.get("audio_backbone", "rawnet2"))
    protocols_dir, protocol_file, train_dir = _default_asvspoof_paths(env_root, hparams)

    num_samples = int(hparams.get("audio_num_samples", 64600))
    random_crop = bool(hparams.get("audio_random_crop", True))
    pad_mode = str(hparams.get("audio_pad_mode", "repeat"))

    if backbone == "rawnet2":
        rawnet_utils_path = _as_path(__file__).resolve().parent / "rawnet2-antispoofing" / "data_utils_LA.py"
        rawnet_utils = _load_module_from_file("rawnet2_data_utils_LA", str(rawnet_utils_path))

        class _PadToLen:
            def __call__(self, x):
                x = torch.as_tensor(x).float().view(-1)
                return _pad_or_crop_1d(x, num_samples, random_crop=random_crop, pad_mode=pad_mode)

        base = rawnet_utils.ASVDataset(
            database_path=str(_as_path(env_root)),
            protocols_path=str(protocols_dir),
            transform=_PadToLen(),
            is_train=True,
            is_logical=True,
            # Avoid cache collisions across environments.
            feature_name=f"Raw_audio_{_as_path(env_root).name}",
        )
        return _XYAdapter(base)

    if backbone == "ssl":
        ssl_utils_path = _as_path(__file__).resolve().parent / "SSL_Anti-spoofing" / "data_utils_SSL.py"
        ssl_utils = _load_module_from_file("ssl_data_utils_SSL", str(ssl_utils_path))

        if not protocol_file.exists():
            raise FileNotFoundError(f"Protocol file not found: {protocol_file}")

        labels, file_list = ssl_utils.genSpoof_list(str(protocol_file), is_train=True, is_eval=False)

        algo = int(hparams.get("ssl_rawboost_algo", 0))
        if algo == 0:
            args = None
        else:
            raise NotImplementedError(
                "RawBoost augmentation for SSL is not wired to DomainBed hparams yet. "
                "Set `ssl_rawboost_algo` to 0 or extend the args mapping."
            )

        base = ssl_utils.Dataset_ASVspoof2019_train(
            args=args,
            list_IDs=file_list,
            labels=labels,
            base_dir=str(_as_path(train_dir)) + "/",
            algo=algo,
        )
        return _FixedLengthWaveformAdapter(_XYAdapter(base), num_samples=num_samples, random_crop=random_crop, pad_mode=pad_mode)

    if backbone in {"aasist", "aasist-l"}:
        aasist_utils_path = _as_path(__file__).resolve().parent / "aasist" / "data_utils.py"
        aasist_utils = _load_module_from_file("aasist_data_utils", str(aasist_utils_path))

        if not protocol_file.exists():
            raise FileNotFoundError(f"Protocol file not found: {protocol_file}")

        labels, file_list = aasist_utils.genSpoof_list(str(protocol_file), is_train=True, is_eval=False)
        base = aasist_utils.Dataset_ASVspoof2019_train(
            list_IDs=file_list,
            labels=labels,
            base_dir=_as_path(train_dir),
        )
        return _FixedLengthWaveformAdapter(_XYAdapter(base), num_samples=num_samples, random_crop=random_crop, pad_mode=pad_mode)

    raise NotImplementedError(f"Unsupported audio_backbone for dataset loading: {backbone}")


class ASVspoofStyleAudio(MultipleDomainDataset):
    """Multiple environment dataset where each environment is a subfolder."""

    N_WORKERS = 8
    ENVIRONMENTS = None
    INPUT_SHAPE = None

    def __init__(self, root, test_envs, hparams, *, env_names=None, dataset_dirname=None):
        super().__init__()
        if dataset_dirname is not None:
            root = os.path.join(root, dataset_dirname)

        if env_names is None:
            env_names = sorted([f.name for f in os.scandir(root) if f.is_dir()])

        self.ENVIRONMENTS = list(env_names)

        self.datasets = []
        for env in self.ENVIRONMENTS:
            env_root = os.path.join(root, env)
            self.datasets.append(_make_asvspoof_env_dataset(env_root, hparams))

        num_samples = int(hparams.get("audio_num_samples", 64600))
        self.input_shape = (1, num_samples)
        self.num_classes = 2


class MLAAD(ASVspoofStyleAudio):
    """MLAAD arranged in ASVspoof-style format with environments = language."""

    ENVIRONMENTS = [
        "English",
        "French",
        "German",
        "Italian",
        "Polish",
        "Russian",
        "Spanish",
        "Ukrainian",
    ]

    def __init__(self, root, test_envs, hparams):
        super().__init__(
            root,
            test_envs,
            hparams,
            env_names=self.ENVIRONMENTS,
            dataset_dirname="MLAAD",
        )