"""兼容入口：深度头接口的规范实现位于 :mod:`transconv`。

保留本模块是为了让 ``from depth_head import SparseTransposedDepthHead``
之类的接入方式直接可用；所有名字与 ``transconv`` 完全一致。
"""
from transconv import *  # noqa: F401,F403
from transconv import (  # noqa: F401
    CERTIFIED, UNKNOWN, RETRACTED,
    CELL_CERTIFIED, CELL_UNKNOWN, CELL_INCOMPATIBLE,
    VALUE_NONZERO, VALUE_ZERO_ACTIVE, VALUE_CONFIRMED_EMPTY,
    GridGeometry, TransposedConvGeometry, CalibrationTable,
    VoxelBlock, VoxelBrick, Certificate, CoverageCertificate, Revocation,
    VersionedScene, VersionedSceneStore, SceneSnapshot, resolve_overlap_owner,
    PairEdge, Pairing, TrainingPairing, SparseOutput, GradientBundle,
    SparseTransposedDepthHead, SparseTransposedConv,
    sparse_transposed_conv, build_pairing, sparse_backward,
    PathInfo, CellReport, QueryResult,
    plan_query, plan_snapshot, ImpactReport, diff_snapshots,
    SampleScenario, load_capture, scene_from_manifest,
    build_scenario_from_manifest, golden_check, run_demo, main,
)

__all__ = [name for name in dir() if not name.startswith("_")]
