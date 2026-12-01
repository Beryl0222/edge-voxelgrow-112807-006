"""兼容入口：``depthconv`` 名称的扁平模块，规范实现见 :mod:`transconv`。"""
from transconv import *  # noqa: F401,F403
from transconv import (  # noqa: F401
    GridGeometry, CalibrationTable, VoxelBlock, Certificate,
    VersionedScene, SceneSnapshot, Pairing, SparseTransposedDepthHead,
    build_pairing, sparse_backward, plan_query, load_capture, golden_check,
)

__all__ = [name for name in dir() if not name.startswith("_")]
