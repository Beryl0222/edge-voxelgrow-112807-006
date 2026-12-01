"""兼容入口：稀疏卷积名称，规范实现见 :mod:`transconv`。"""
from transconv import *  # noqa: F401,F403
from transconv import (  # noqa: F401
    GridGeometry, VoxelBlock, Certificate, VersionedScene,
    Pairing, SparseTransposedDepthHead, SparseTransposedConv,
    build_pairing, sparse_backward, sparse_transposed_conv,
    plan_query, load_capture,
)

__all__ = [name for name in dir() if not name.startswith("_")]
