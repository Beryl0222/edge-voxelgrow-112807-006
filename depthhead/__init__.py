"""``depthhead`` 包：可接入深度头的稀疏转置卷积与训练配对接口。

实现全部在 :mod:`transconv`，本包仅做命名空间再导出，
因此 ``import depthhead`` 与 ``from depthhead import GridGeometry``
以及 ``from depthhead.geometry import GridGeometry`` 都可用。
"""
from transconv import *  # noqa: F401,F403
from transconv import (  # noqa: F401
    CERTIFIED, UNKNOWN, RETRACTED,
    CELL_CERTIFIED, CELL_UNKNOWN, CELL_INCOMPATIBLE,
    GridGeometry, TransposedConvGeometry, CalibrationTable,
    VoxelBlock, VoxelBrick, Certificate, CoverageCertificate, Revocation,
    VersionedScene, VersionedSceneStore, SceneSnapshot,
    PairEdge, Pairing, TrainingPairing, SparseOutput, GradientBundle,
    SparseTransposedDepthHead, SparseTransposedConv,
    build_pairing, sparse_backward, sparse_transposed_conv,
    PathInfo, CellReport, QueryResult,
    plan_query, plan_snapshot, ImpactReport, diff_snapshots,
    SampleScenario, load_capture, scene_from_manifest,
    build_scenario_from_manifest, golden_check, run_demo,
)

__version__ = "1.0.0"
__all__ = [name for name in dir() if not name.startswith("_")]
