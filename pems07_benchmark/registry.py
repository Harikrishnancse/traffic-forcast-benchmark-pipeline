"""Model registry for the benchmark. To add a model, add one entry here (and, for your own model, one file in my_models/).

Each entry is a loader function returning (ModelClass, ConfigClass, default_config_params). Loaders import lazily, so
a model's dependencies are only needed when that model is selected. The runner passes every config class the common
fields it declares (input_len, output_len, num_features, dataset_name); `params` are fallback defaults only: the values actually used are
in the `models` section of config.json, and `--param key=value` overrides both.

BasicTS's built-in models work the same way (see "stid" below): import them from `basicts.models.<Name>`.
"""


def _simplegcn():
    from my_models.simple_gcn import SimpleGCN, SimpleGCNConfig
    return SimpleGCN, SimpleGCNConfig, {"hidden_size": 64, "num_layers": 2, "dropout": 0.1}


def _dcrnn():
    from my_models.dcrnn import DCRNN, DCRNNConfig
    return DCRNN, DCRNNConfig, {"hidden_size": 64, "max_diffusion_step": 2}


def _stgcn():
    from my_models.stgcn import STGCN, STGCNConfig
    return STGCN, STGCNConfig, {"hidden_size": 64, "kernel_size": 3, "cheb_k": 3}


def _mtgnn():
    from my_models.mtgnn import MTGNN, MTGNNConfig
    return MTGNN, MTGNNConfig, {"hidden_size": 32, "layers": 3}


def _agcrn():
    from my_models.agcrn import AGCRN, AGCRNConfig
    return AGCRN, AGCRNConfig, {"hidden_size": 64, "embed_dim": 10, "cheb_k": 2}


def _stid():  # example of a model that ships with BasicTS itself
    from basicts.models.STID import STID, STIDConfig
    return STID, STIDConfig, {"if_time_in_day": True, "if_day_in_week": True, "num_time_in_day": 288}


REGISTRY = {
    "simplegcn": _simplegcn,
    "dcrnn": _dcrnn,
    "stgcn": _stgcn,
    "mtgnn": _mtgnn,
    "agcrn": _agcrn,
    "stid": _stid,
}
