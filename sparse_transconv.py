"""兼容入口：稀疏转置卷积训练配对接口，规范实现见 :mod:`transconv`。"""
from transconv import *  # noqa: F401,F403
from transconv import (  # noqa: F401
    GridGeometry, CalibrationTable, VoxelBlock, Certificate,
    VersionedScene, SceneSnapshot, Pairing, PairEdge, SparseOutput,
    GradientBundle, SparseTransposedDepthHead, SparseTransposedConv,
    build_pairing, sparse_backward, sparse_transposed_conv,
    plan_query, plan_snapshot, QueryResult, CellReport,
    ImpactReport, diff_snapshots, load_capture, golden_check,
)

__all__ = [name for name in dir() if not name.startswith("_")]
