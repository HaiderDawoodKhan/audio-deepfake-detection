# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import numpy as np
from domainbed.lib import misc

import json
from pathlib import Path
from typing import Any, Dict, Optional


def _define_hparam(hparams, hparam_name, default_val, random_val_fn):
    hparams[hparam_name] = (hparams, hparam_name, default_val, random_val_fn)


def _hparams(algorithm, dataset, random_seed):
    """
    Global registry of hyperparams. Each entry is a (default, random) tuple.
    New algorithms / networks / etc. should add entries here.
    """
    SMALL_IMAGES = ['Debug28', 'RotatedMNIST', 'ColoredMNIST']

    hparams = {}

    def _hparam(name, default_val, random_val_fn):
        """Define a hyperparameter. random_val_fn takes a RandomState and
        returns a random hyperparameter value."""
        assert(name not in hparams)
        random_state = np.random.RandomState(
            misc.seed_hash(random_seed, name)
        )
        hparams[name] = (default_val, random_val_fn(random_state))

    # Unconditional hparam definitions.

    _hparam('data_augmentation', True, lambda r: True)
    _hparam('lars', False, lambda r: False)
    _hparam('linear_steps', 500, lambda r: 500)
    _hparam('class_balanced', False, lambda r: False)
    # TODO: nonlinear classifiers disabled
    _hparam('nonlinear_classifier', False,
            lambda r: bool(r.choice([False, False])))

    # Audio (deepfake / anti-spoofing) hparams.
    # These are unconditional so sweeps/tests have a stable key set.
    _hparam('audio_backbone', 'rawnet2', lambda r: str(r.choice(['rawnet2', 'aasist', 'aasist-l', 'ssl'])))
    _hparam('audio_sample_rate', 16000, lambda r: int(r.choice([8000, 16000])))
    _hparam('audio_seconds', 4.0, lambda r: float(r.choice([2.0, 3.0, 4.0, 6.0])))
    _hparam('audio_num_samples', 64000, lambda r: int(r.choice([32000, 48000, 64000, 96000])))
    _hparam('audio_random_crop', True, lambda r: True)
    _hparam('audio_pad_mode', 'repeat', lambda r: str(r.choice(['repeat', 'zero'])))

    # RawNet2 backbone config (domainbed/rawnet2-antispoofing).
    _hparam('rawnet2_first_conv', 128, lambda r: int(r.choice([64, 128, 256])))
    _hparam('rawnet2_in_channels', 1, lambda r: 1)
    _hparam('rawnet2_filts', [128, [128, 128], [128, 512], [512, 512]],
            lambda r: [128, [128, 128], [128, 512], [512, 512]])
    _hparam('rawnet2_gru_node', 1024, lambda r: int(r.choice([512, 1024])))
    _hparam('rawnet2_nb_gru_layer', 3, lambda r: int(r.choice([1, 2, 3])))
    _hparam('rawnet2_nb_fc_node', 1024, lambda r: int(r.choice([256, 512, 1024])))
    _hparam('rawnet2_nb_classes', 2, lambda r: 2)

    # AASIST backbone config (domainbed/aasist).
    _hparam('aasist_nb_samp', 64600, lambda r: int(r.choice([32000, 64000, 64600])))
    _hparam('aasist_first_conv', 128, lambda r: int(r.choice([64, 128, 256])))
    _hparam('aasist_filts', [70, [1, 32], [32, 32], [32, 64], [64, 64]],
            lambda r: [70, [1, 32], [32, 32], [32, 64], [64, 64]])
    _hparam('aasist_gat_dims', [64, 32], lambda r: [64, 32])
    _hparam('aasist_pool_ratios', [0.5, 0.7, 0.5, 0.5], lambda r: [0.5, 0.7, 0.5, 0.5])
    _hparam('aasist_temperatures', [2.0, 2.0, 100.0, 100.0], lambda r: [2.0, 2.0, 100.0, 100.0])

    # SSL backbone config (domainbed/SSL_Anti-spoofing).
    _hparam('ssl_cp_path', 'xlsr2_300m.pt', lambda r: 'xlsr2_300m.pt')

    # Algorithm-specific hparam definitions. Each block of code below
    # corresponds to exactly one algorithm.

    if algorithm in ['DANN', 'CDANN']:
        _hparam('lambda', 1.0, lambda r: 10**r.uniform(-2, 2))
        _hparam('weight_decay_d', 0., lambda r: 10**r.uniform(-6, -2))
        _hparam('d_steps_per_g_step', 1, lambda r: int(2**r.uniform(0, 3)))
        _hparam('grad_penalty', 0., lambda r: 10**r.uniform(-2, 1))
        _hparam('beta1', 0.5, lambda r: r.choice([0., 0.5]))
        _hparam('mlp_width', 256, lambda r: int(2 ** r.uniform(6, 10)))
        _hparam('mlp_depth', 3, lambda r: int(r.choice([3, 4, 5])))
        _hparam('mlp_dropout', 0., lambda r: r.choice([0., 0.1, 0.5]))
    elif algorithm == "SAM":
        _hparam('rho', 0.05, lambda r: r.choice([0.01, 0.05, 0.1]))
        _hparam('adaptive', False, lambda r: r.choice([False, True]))
    elif algorithm == 'Fish':
        _hparam('meta_lr', 0.5, lambda r:r.choice([0.05, 0.1, 0.5]))

    elif algorithm == "RDM": 
        if dataset in ['DomainNet']: 
            _hparam('rdm_lambda', 0.5, lambda r: r.uniform(0.1, 1.0))
        elif dataset in ['PACS', 'TerraIncognita']:
            _hparam('rdm_lambda', 5.0, lambda r: r.uniform(1.0, 10.0))
        else:
            _hparam('rdm_lambda', 5.0, lambda r: r.uniform(0.1, 10.0))
            
        if dataset == 'DomainNet':
            _hparam('rdm_penalty_anneal_iters', 2400, lambda r: int(r.uniform(1500, 3000)))
        else:
            _hparam('rdm_penalty_anneal_iters', 1500, lambda r: int(r.uniform(800, 2700)))
            
        if dataset in ['TerraIncognita', 'OfficeHome', 'DomainNet']:
            _hparam('variance_weight', 0.0, lambda r: r.choice([0.0]))
        else:
            _hparam('variance_weight', 0.004, lambda r: r.uniform(0.001, 0.007))
            
        _hparam('rdm_lr', 1.5e-5, lambda r: r.uniform(8e-6, 2e-5))

    elif algorithm == "RSC":
        _hparam('rsc_f_drop_factor', 1/3, lambda r: r.uniform(0, 0.5))
        _hparam('rsc_b_drop_factor', 1/3, lambda r: r.uniform(0, 0.5))

    elif algorithm == "SagNet":
        _hparam('sag_w_adv', 0.1, lambda r: 10**r.uniform(-2, 1))

    elif algorithm == "IRM":
        _hparam('irm_lambda', 1e2, lambda r: 10**r.uniform(-1, 5))
        _hparam('irm_penalty_anneal_iters', 500,
                lambda r: int(10**r.uniform(0, 4)))

    elif algorithm == "Mixup":
        _hparam('mixup_alpha', 0.2, lambda r: 10**r.uniform(-1, 1))

    elif algorithm == "GroupDRO":
        _hparam('groupdro_eta', 1e-2, lambda r: 10**r.uniform(-3, -1))

    elif algorithm == "MMD" or algorithm == "CORAL" or algorithm == "CausIRL_CORAL" or algorithm == "CausIRL_MMD":
        _hparam('mmd_gamma', 1., lambda r: 10**r.uniform(-1, 1))

    elif algorithm == "MLDG":
        _hparam('mldg_beta', 1., lambda r: 10**r.uniform(-1, 1))
        _hparam('n_meta_test', 2, lambda r:  r.choice([1, 2]))

    elif algorithm == "MTL":
        _hparam('mtl_ema', .99, lambda r: r.choice([0.5, 0.9, 0.99, 1.]))

    elif algorithm == "VREx":
        _hparam('vrex_lambda', 1e1, lambda r: 10**r.uniform(-1, 5))
        _hparam('vrex_penalty_anneal_iters', 500,
                lambda r: int(10**r.uniform(0, 4)))

    elif algorithm == "SD":
        _hparam('sd_reg', 0.1, lambda r: 10**r.uniform(-5, -1))

    elif algorithm == "ANDMask":
        _hparam('tau', 1, lambda r: r.uniform(0.5, 1.))

    elif algorithm == "IGA":
        _hparam('penalty', 1000, lambda r: 10**r.uniform(1, 5))

    elif algorithm == "SANDMask":
        _hparam('tau', 1.0, lambda r: r.uniform(0.0, 1.))
        _hparam('k', 1e+1, lambda r: 10**r.uniform(-3, 5))

    elif algorithm == "Fishr":
        _hparam('lambda', 1000., lambda r: 10**r.uniform(1., 4.))
        _hparam('penalty_anneal_iters', 1500, lambda r: int(r.uniform(0., 5000.)))
        _hparam('ema', 0.95, lambda r: r.uniform(0.90, 0.99))

    elif algorithm == "TRM":
        _hparam('cos_lambda', 1e-4, lambda r: 10 ** r.uniform(-5, 0))
        _hparam('iters', 200, lambda r: int(10 ** r.uniform(0, 4)))
        _hparam('groupdro_eta', 1e-2, lambda r: 10 ** r.uniform(-3, -1))

    elif algorithm == "IB_ERM":
        _hparam('ib_lambda', 1e2, lambda r: 10**r.uniform(-1, 5))
        _hparam('ib_penalty_anneal_iters', 500,
                lambda r: int(10**r.uniform(0, 4)))

    elif algorithm == "IB_IRM":
        _hparam('irm_lambda', 1e2, lambda r: 10**r.uniform(-1, 5))
        _hparam('irm_penalty_anneal_iters', 500,
                lambda r: int(10**r.uniform(0, 4)))
        _hparam('ib_lambda', 1e2, lambda r: 10**r.uniform(-1, 5))
        _hparam('ib_penalty_anneal_iters', 500,
                lambda r: int(10**r.uniform(0, 4)))

    elif algorithm == "CAD" or algorithm == "CondCAD":
        _hparam('lmbda', 1e-1, lambda r: r.choice([1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2]))
        _hparam('temperature', 0.1, lambda r: r.choice([0.05, 0.1]))
        _hparam('is_normalized', False, lambda r: False)
        _hparam('is_project', False, lambda r: False)
        _hparam('is_flipped', True, lambda r: True)

    elif algorithm == "Transfer":
        _hparam('t_lambda', 1.0, lambda r: 10**r.uniform(-2, 1))
        _hparam('delta', 2.0, lambda r: r.uniform(0.1, 3.0))
        _hparam('d_steps_per_g', 10, lambda r: int(r.choice([1, 2, 5])))
        _hparam('weight_decay_d', 0., lambda r: 10**r.uniform(-6, -2))
        _hparam('gda', False, lambda r: True)
        _hparam('beta1', 0.5, lambda r: r.choice([0., 0.5]))
        _hparam('lr_d', 1e-3, lambda r: 10**r.uniform(-4.5, -2.5))

    elif algorithm == 'EQRM':
        _hparam('eqrm_quantile', 0.75, lambda r: r.uniform(0.5, 0.99))
        _hparam('eqrm_burnin_iters', 2500, lambda r: 10 ** r.uniform(2.5, 3.5))
        _hparam('eqrm_lr', 1e-6, lambda r: 10 ** r.uniform(-7, -5))

    elif algorithm == 'ERMPlusPlus':
        _hparam('linear_lr', 5e-5, lambda r: 10**r.uniform(-5, -3.5))

    elif algorithm == 'URM':
        _hparam('urm', 'adversarial', lambda r: str(r.choice(['adversarial']))) # 'adversarial'
        
        _hparam('urm_adv_lambda', 0.1, lambda r: float(r.uniform(0,0.2)))
        _hparam('urm_discriminator_label_smoothing', 0, lambda r: float(r.uniform(0, 0)))
        _hparam('urm_discriminator_optimizer', 'adam', lambda r: str(r.choice(['adam'])))
        _hparam('urm_discriminator_hidden_layers', 1, lambda r: int(r.choice([1,2,3])))
        _hparam('urm_generator_output', 'tanh', lambda r: str(r.choice(['tanh', 'relu'])))
                
        if dataset in SMALL_IMAGES:
            _hparam('urm_discriminator_lr', 1e-3, lambda r: 10**r.uniform(-5.5, -3.5))
        else:
            _hparam('urm_discriminator_lr', 5e-5, lambda r: 10**r.uniform(-6, -4.5))


    if algorithm == "ADRMX":
        _hparam('cnt_lambda', 1.0, lambda r: r.choice([1.0]))
        _hparam('dclf_lambda', 1.0, lambda r: r.choice([1.0]))
        _hparam('disc_lambda', 0.75, lambda r: r.choice([0.75]))
        _hparam('rmxd_lambda', 1.0, lambda r: r.choice([1.0]))
        _hparam('d_steps_per_g_step', 2, lambda r: r.choice([2]))
        _hparam('beta1', 0.5, lambda r: r.choice([0.5]))
        _hparam('mlp_width', 256, lambda r: r.choice([256]))
        _hparam('mlp_depth', 9, lambda r: int(r.choice([8, 9, 10])))
        _hparam('mlp_dropout', 0., lambda r: r.choice([0]))


    # Dataset-and-algorithm-specific hparam definitions. Each block of code
    # below corresponds to exactly one hparam. Avoid nested conditionals.

    if dataset in SMALL_IMAGES:
        if algorithm == "ADRMX":
            _hparam('lr', 3e-3, lambda r: r.choice([5e-4, 1e-3, 2e-3, 3e-3]))
        else:
            _hparam('lr', 1e-3, lambda r: 10**r.uniform(-4.5, -2.5))
    else:
        if algorithm == "ADRMX":
            _hparam('lr', 3e-5, lambda r: r.choice([2e-5, 3e-5, 4e-5, 5e-5]))
        else:
            _hparam('lr', 5e-5, lambda r: 10**r.uniform(-5, -3.5))

    if dataset in SMALL_IMAGES:
        _hparam('weight_decay', 0., lambda r: 0.)
    else:
        _hparam('weight_decay', 0., lambda r: 10**r.uniform(-6, -2))

    if dataset in SMALL_IMAGES:
        _hparam('batch_size', 64, lambda r: int(2**r.uniform(3, 9)))
    elif algorithm == 'ARM':
        _hparam('batch_size', 8, lambda r: 8)
    elif algorithm == 'RDM':
        if dataset in ['DomainNet', 'TerraIncognita']:
            _hparam('batch_size', 40, lambda r: int(r.uniform(30, 60)))
        else:
            _hparam('batch_size', 88, lambda r: int(r.uniform(70, 100)))
    elif dataset == 'DomainNet':
        _hparam('batch_size', 32, lambda r: int(2**r.uniform(3, 5)))
    else:
        _hparam('batch_size', 32, lambda r: int(2**r.uniform(3, 5.5)))

    if algorithm in ['DANN', 'CDANN'] and dataset in SMALL_IMAGES:
        _hparam('lr_g', 1e-3, lambda r: 10**r.uniform(-4.5, -2.5))
    elif algorithm in ['DANN', 'CDANN']:
        _hparam('lr_g', 5e-5, lambda r: 10**r.uniform(-5, -3.5))

    if algorithm in ['DANN', 'CDANN'] and dataset in SMALL_IMAGES:
        _hparam('lr_d', 1e-3, lambda r: 10**r.uniform(-4.5, -2.5))
    elif algorithm in ['DANN', 'CDANN']:
        _hparam('lr_d', 5e-5, lambda r: 10**r.uniform(-5, -3.5))

    if algorithm in ['DANN', 'CDANN'] and dataset in SMALL_IMAGES:
        _hparam('weight_decay_g', 0., lambda r: 0.)
    elif algorithm in ['DANN', 'CDANN']:
        _hparam('weight_decay_g', 0., lambda r: 10**r.uniform(-6, -2))

    return hparams


def default_hparams(algorithm, dataset):
    return {a: b for a, (b, c) in _hparams(algorithm, dataset, 0).items()}


def random_hparams(algorithm, dataset, seed):
    return {a: c for a, (b, c) in _hparams(algorithm, dataset, seed).items()}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _normalize_backbone_name(backbone: str) -> str:
    b = str(backbone).strip().lower()
    if b in {"rawnet", "rawnet2"}:
        return "rawnet2"
    if b in {"aasist", "aasist-l", "aasist_l", "aasistl"}:
        return "aasist-l" if b in {"aasist-l", "aasist_l", "aasistl"} else "aasist"
    if b in {"ssl", "wav2vec", "xlsr"}:
        return "ssl"
    return b


def _maybe_import_yaml():
    try:
        import yaml  # type: ignore

        return yaml
    except Exception:
        return None


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_yaml(path: Path) -> Dict[str, Any]:
    yaml = _maybe_import_yaml()
    if yaml is None:
        raise RuntimeError(
            "PyYAML is required to read RawNet2 YAML defaults. "
            "Install `PyYAML` or set RawNet2 hparams manually."
        )
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Unexpected YAML structure in {path}")
    return obj


def get_audio_backbone_defaults(audio_backbone: str) -> Dict[str, Any]:
    """Return default hparams for the selected audio backbone.

    Sources:
    - AASIST: domainbed/aasist/config/AASIST.conf
    - AASIST-L: domainbed/aasist/config/AASIST-L.conf
    - RawNet2: domainbed/rawnet2-antispoofing/model_config_RawNet2.yaml
    - SSL: defaults taken from SSL_Anti-spoofing main scripts (argparse defaults)
    """
    backbone = _normalize_backbone_name(audio_backbone)
    root = _repo_root()

    if backbone in {"aasist", "aasist-l"}:
        conf_path = root / "aasist" / "config" / ("AASIST-L.conf" if backbone == "aasist-l" else "AASIST.conf")
        conf = _read_json(conf_path)
        model_cfg = conf.get("model_config", {})
        optim_cfg = conf.get("optim_config", {})

        defaults: Dict[str, Any] = {}
        defaults["audio_backbone"] = "aasist-l" if backbone == "aasist-l" else "aasist"

        nb_samp = int(model_cfg.get("nb_samp", 64600))
        defaults["audio_sample_rate"] = 16000
        defaults["audio_num_samples"] = nb_samp
        defaults["audio_seconds"] = float(nb_samp) / float(defaults["audio_sample_rate"])

        defaults["aasist_nb_samp"] = nb_samp
        defaults["aasist_first_conv"] = int(model_cfg.get("first_conv", 128))
        defaults["aasist_filts"] = model_cfg.get("filts")
        defaults["aasist_gat_dims"] = model_cfg.get("gat_dims")
        defaults["aasist_pool_ratios"] = model_cfg.get("pool_ratios")
        defaults["aasist_temperatures"] = model_cfg.get("temperatures")

        defaults["batch_size"] = int(conf.get("batch_size", 24))
        defaults["lr"] = float(optim_cfg.get("base_lr", 1e-4))
        defaults["weight_decay"] = float(optim_cfg.get("weight_decay", 1e-4))
        return defaults

    if backbone == "rawnet2":
        yaml_path = root / "rawnet2-antispoofing" / "model_config_RawNet2.yaml"
        cfg = _read_yaml(yaml_path)
        model = cfg.get("model", {})
        if not isinstance(model, dict):
            model = {}

        defaults = {
            "audio_backbone": "rawnet2",
            "audio_sample_rate": 16000,
            "audio_num_samples": int(model.get("nb_samp", 64000)),
            "audio_seconds": float(int(model.get("nb_samp", 64000))) / 16000.0,
            "rawnet2_first_conv": int(model.get("first_conv", 128)),
            "rawnet2_in_channels": int(model.get("in_channels", 1)),
            "rawnet2_filts": model.get("filts"),
            "rawnet2_gru_node": int(model.get("gru_node", 1024)),
            "rawnet2_nb_gru_layer": int(model.get("nb_gru_layer", 3)),
            "rawnet2_nb_fc_node": int(model.get("nb_fc_node", 1024)),
            "rawnet2_nb_classes": int(model.get("nb_classes", 2)),
            "batch_size": int(cfg.get("batch_size", 32)),
            "lr": float(cfg.get("lr", 1e-4)),
            "weight_decay": float(cfg.get("wd", 1e-4)),
        }
        return defaults

    if backbone == "ssl":
        # From SSL_Anti-spoofing/main_SSL_LA.py and main_SSL_DF.py argparse defaults.
        defaults = {
            "audio_backbone": "ssl",
            "audio_sample_rate": 16000,
            "audio_num_samples": 64600,
            "audio_seconds": 64600.0 / 16000.0,
            "batch_size": 14,
            "lr": 1e-6,
            "weight_decay": 1e-4,
        }
        return defaults

    return {}


def apply_audio_backbone_defaults(
    hparams: Dict[str, Any],
    *,
    cli_hparams: Optional[Dict[str, Any]] = None,
    force: bool = True,
) -> Dict[str, Any]:
    """Apply default hparams for the selected audio backbone.

    This is designed to be called *after* `hparams.update(cli_hparams)`.

    Behavior:
    - Applies both training (lr, weight_decay, batch_size) and architecture defaults.
    - Does NOT override keys explicitly set in `cli_hparams`.
    - If `force=True`, overrides non-CLI values even if they came from random sweeps.
    """
    cli_hparams = cli_hparams or {}
    backbone = _normalize_backbone_name(hparams.get("audio_backbone", ""))
    defaults = get_audio_backbone_defaults(backbone)
    if not defaults:
        return hparams

    for key, value in defaults.items():
        if key in cli_hparams:
            continue
        if force or (key not in hparams):
            if value is not None:
                hparams[key] = value
    return hparams
