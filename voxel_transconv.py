"""兼容入口：体素转置卷积，规范实现见 :mod:`transconv`。"""
from transconv import *  # noqa: F401,F403
from transconv import (  # noqa: F401
    GridGeometry, TransposedConvGeometry, CalibrationTable,
    VoxelBlock, Certificate, VersionedScene, Pairing,
    SparseTransposedDepthHead, build_pairing, sparse_backward,
    plan_query, load_capture,
)

__all__ = [name for name in dir() if not name.startswith("_")]
