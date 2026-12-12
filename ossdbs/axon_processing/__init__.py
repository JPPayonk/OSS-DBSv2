"""Module to prepare and run pathway action models."""

import importlib

from .axon_models import AxonModels

# NEURON models are imported on first use, so that the axon allocation
# does not load NEURON.
_NEURON_MODEL_ATTRIBUTES = ("MRG2002", "McNeal1976", "NeuronSimulator")


def __getattr__(name):
    if name in _NEURON_MODEL_ATTRIBUTES:
        value = getattr(importlib.import_module(f"{__name__}.neuron_model"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_neuron_model(model_type: str, pathways_dict: dict, pathway_solution_dir: str):
    """Turn a string into a NEURON model."""
    from .neuron_model import MRG2002, McNeal1976

    if "MRG2002" in model_type:
        neuron_model = MRG2002(pathways_dict, pathway_solution_dir)
    elif "McNeal1976" in model_type:
        neuron_model = McNeal1976(pathways_dict, pathway_solution_dir)
    else:
        raise NotImplementedError(f"Model {model_type} not yet implemented.")
    return neuron_model


__all__ = ("MRG2002", "AxonModels", "McNeal1976", "NeuronSimulator")
