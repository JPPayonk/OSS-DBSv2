# Copyright 2023, 2024 Konstantin Butenko, Jan Philipp Payonk, Julius Zimmermann
# SPDX-License-Identifier: GPL-3.0-or-later

"""Open-source software for deep brain stimulation."""

import os

# Suppress thread pools from OpenBLAS (numpy) and MKL
# so that ngsolve.SetNumThreads / TaskManager is the sole thread controller.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import importlib
import logging

# The public API is imported lazily (PEP 562), so that lightweight entry points
# (e.g. the axon allocation) do not load NGSolve and the FEM stack.
_LAZY_ATTRIBUTES = {
    "create_bounding_box": "ossdbs.api",
    "generate_brain_model": "ossdbs.api",
    "generate_electrodes": "ossdbs.api",
    "generate_mesh": "ossdbs.api",
    "generate_model_geometry": "ossdbs.api",
    "generate_point_models": "ossdbs.api",
    "load_images": "ossdbs.api",
    "prepare_dielectric_properties": "ossdbs.api",
    "prepare_solver": "ossdbs.api",
    "prepare_stimulation_signal": "ossdbs.api",
    "prepare_volume_conductor_model": "ossdbs.api",
    "run_volume_conductor_model": "ossdbs.api",
    "set_contact_and_encapsulation_layer_properties": "ossdbs.api",
    "ConductivityCF": "ossdbs.fem",
    "Mesh": "ossdbs.fem",
    "BrainGeometry": "ossdbs.model_geometry",
    "ModelGeometry": "ossdbs.model_geometry",
    "DiffusionTensorImage": "ossdbs.utils.nifti1image",
    "MagneticResonanceImage": "ossdbs.utils.nifti1image",
    "VTAImage": "ossdbs.utils.nifti1image",
}


def __getattr__(name):
    if name in _LAZY_ATTRIBUTES:
        value = getattr(importlib.import_module(_LAZY_ATTRIBUTES[name]), name)
        globals()[name] = value
        return value
    # submodules, e.g. ossdbs.fem after a plain "import ossdbs"
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as err:
        if err.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRIBUTES))


_logger = logging.getLogger(__name__)
_logger.addHandler(logging.NullHandler())


def log_to_file(output_file: str, level=logging.INFO):
    """Write logging output also to file.

    Attached to the root logger (not just the ``ossdbs`` logger) so that
    messages from other libraries in the process, e.g. ngsolve, end up in
    the file too.

    Returns
    -------
    logging.FileHandler
        The handler that was added, so the caller can close and remove it
        (``handler.close(); logging.getLogger().removeHandler(handler)``)
        once done with it, instead of having to search the logger tree by
        handler type.
    """
    # overwrite the previous log
    root_logger = logging.getLogger()

    fh = logging.FileHandler(output_file, mode="w", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(logging.BASIC_FORMAT))

    root_logger.addHandler(fh)
    return fh


def set_logger(level=logging.INFO):
    """Set log level."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    _logger.setLevel(level)

    if level == logging.DEBUG:
        import ngsolve

        ngsolve.ngsglobals.msg_level = 10

    has_stream = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root_logger.handlers
    )

    if not has_stream:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
        ch.setLevel(level)
        root_logger.addHandler(ch)
    else:
        for handler in root_logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(
                handler, logging.FileHandler
            ):
                handler.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
                handler.setLevel(level)


__all__ = (
    "BrainGeometry",
    "ConductivityCF",
    "DiffusionTensorImage",
    "MagneticResonanceImage",
    "Mesh",
    "ModelGeometry",
    "VTAImage",
    "create_bounding_box",
    "generate_brain_model",
    "generate_electrodes",
    "generate_mesh",
    "generate_model_geometry",
    "generate_point_models",
    "load_images",
    "prepare_dielectric_properties",
    "prepare_solver",
    "prepare_stimulation_signal",
    "prepare_volume_conductor_model",
    "run_volume_conductor_model",
    "set_contact_and_encapsulation_layer_properties",
    "set_logger",
)
