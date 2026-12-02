"""Named construction of the four previously verified architectures."""

from __future__ import annotations

from src.models import NAFNet, NAFNetCA, NAFNetSCA
from src.models.model_config import load_model_config
from src.models.nafnet_sa import NAFNetSA, load_nafnet_sa_config
from src.models.nafnet_ca import load_nafnet_ca_config
from src.models.nafnet_sca import load_nafnet_sca_config


def build_model(name: str):
    constructors={
        "NAFNet":lambda:NAFNet(load_model_config()),
        "NAFNet-SA":lambda:NAFNetSA(load_nafnet_sa_config()),
        "NAFNet-CA":lambda:NAFNetCA(load_nafnet_ca_config()),
        "NAFNet-SCA":lambda:NAFNetSCA(load_nafnet_sca_config()),
    }
    if name not in constructors:
        raise ValueError(f"Unknown model name {name}; choose {tuple(constructors)}")
    return constructors[name]()
