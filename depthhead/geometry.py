"""深度头几何子模块：与训练/规划共用的唯一坐标映射真源。"""
from transconv import (  # noqa: F401
    GridGeometry,
    GridGeometry as Geometry,
    TransposedConvGeometry,
    CalibrationTable,
    iter_box,
    box_volume,
    global_key,
    sort_keys,
)

__all__ = [
    "GridGeometry", "Geometry", "TransposedConvGeometry",
    "CalibrationTable", "iter_box", "box_volume", "global_key", "sort_keys",
]
