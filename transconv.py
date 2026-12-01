"""活跃体素稀疏转置卷积：共享几何、版本化训练配对、证书可见域与增量更正交接。

协议约定（与 ``samples/capture.json``、``README.md`` 一致）：

* 逻辑坐标顺序为 ``(batch, z, y, x)``，空间轴统一为 ``(z, y, x)``。
* 体素的全局粗坐标 = 砖块 ``origin`` + 局部坐标；``origin`` 允许为负。
  任何全局输出身份都必须经几何映射得到，禁止用局部行下标推导。
* 转置目标坐标（与训练/规划共用同一套几何）::

      q = stride * abs_input - padding + dilation * kernel_offset + output_offset

* ``coverage`` 的 start/end 是粗栅格半开盒；证书状态为
  ``certified`` / ``unknown`` / ``retracted``。
* 砖块重叠归属：只在未撤销的活跃砖块之间，按 ``(revision, source_priority, source)``
  取所有者（大者胜）；已撤销砖块不参与正向、归属与配对。
* 只有存储的稀疏坐标是活跃观察；值全零的行仍带坐标身份。certified 盒内
  缺少的存储坐标表示“已观察空”，是真正的零来源，而不是值抵消的活跃体素。
* 训练配对（:class:`Pairing`）冻结某一版本当时参与的边；
  :meth:`Pairing.backward` 只沿冻结边把 cotangent 路由到对应版本的体素行与权重。

本模块只依赖 NumPy 与标准库，所有状态都是稀疏坐标字典/列表，
不分配全场景稠密体；规划枚举只发生在调用方请求的局部盒内。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

__all__ = [
    # 常量 / 状态
    "CERTIFIED", "UNKNOWN", "RETRACTED",
    "CELL_CERTIFIED", "CELL_UNKNOWN", "CELL_INCOMPATIBLE",
    "VALUE_NONZERO", "VALUE_ZERO_ACTIVE", "VALUE_CONFIRMED_EMPTY",
    "VALUE_ACTIVE", "VALUE_PROVISIONAL",
    # 几何 / 标定
    "Coord", "GlobalCoord", "GridGeometry", "TransposedConvGeometry",
    "CalibrationTable",
    # 记录
    "VoxelBlock", "VoxelBrick", "Certificate", "CoverageCertificate",
    "Revocation", "PathInfo", "CellReport", "QueryResult",
    # 版本化场景
    "VersionedScene", "VersionedSceneStore", "SceneSnapshot",
    "resolve_overlap_owner", "iter_box", "box_volume",
    # 算子 / 配对 / 训练
    "PairEdge", "Pairing", "TrainingPairing", "SparseOutput", "GradientBundle",
    "SparseTransposedDepthHead", "SparseTransposedConv",
    "sparse_transposed_conv", "build_pairing", "sparse_backward",
    # 规划 / 影响
    "plan_query", "plan_snapshot", "ImpactReport", "diff_snapshots",
    # 样本接线
    "SampleScenario", "load_capture", "read_verified_tensor",
    "scene_from_manifest", "build_scenario_from_manifest",
    "run_demo", "golden_check",
    "main",
]

# ---------------------------------------------------------------------------
# 常量与坐标工具
# ---------------------------------------------------------------------------

CERTIFIED = "certified"
UNKNOWN = "unknown"
RETRACTED = "retracted"
CERT_STATUSES = (CERTIFIED, UNKNOWN, RETRACTED)

# 规划单元的三态响应（值的性质另用 value_kind 说明）
CELL_CERTIFIED = "certified"                  # 所有可能来路均已查清
CELL_UNKNOWN = "unknown"                      # 覆盖不足 / 未扫描 / 证书失效
CELL_INCOMPATIBLE = "geometry_incompatible"   # 部件几何换版导致重叠归属不可合并

VALUE_NONZERO = "nonzero"                     # 活跃边求和非零
VALUE_ZERO_ACTIVE = "zero_active"             # 有活跃参与边，但结果为零（含全零行/抵消）
VALUE_CONFIRMED_EMPTY = "confirmed_empty"     # 所有来路均为已查清空单元 -> 真正的零
VALUE_ACTIVE = "active"                       # 已认证且有活跃边，但未提供权重无法判零
VALUE_PROVISIONAL = "provisional_active"     # 覆盖未查清，但存在活跃观测给出的临时值

SPATIAL_AXES = ("z", "y", "x")
Coord = tuple[int, int, int]
GlobalCoord = tuple[int, int, int, int]  # (batch, z, y, x)


def _as_int_tuple(value: Sequence[int], name: str, length: int = 3) -> tuple[int, ...]:
    arr = tuple(int(v) for v in value)
    if len(arr) != length:
        raise ValueError(f"{name} 需要长度 {length} 的序列，得到 {len(arr)}")
    return arr  # type: ignore[return-value]


def iter_box(lo: Sequence[int], hi: Sequence[int]) -> Iterator[Coord]:
    """枚举半开整数盒 ``[lo, hi)`` 内的所有空间坐标（请求级局部枚举）。"""
    lo = tuple(int(v) for v in lo)
    hi = tuple(int(v) for v in hi)
    if any(hi[i] < lo[i] for i in range(3)):
        return
    for z in range(lo[0], hi[0]):
        for y in range(lo[1], hi[1]):
            for x in range(lo[2], hi[2]):
                yield (z, y, x)


def box_volume(lo: Sequence[int], hi: Sequence[int]) -> int:
    lo = tuple(int(v) for v in lo)
    hi = tuple(int(v) for v in hi)
    vol = 1
    for i in range(3):
        if hi[i] <= lo[i]:
            return 0
        vol *= hi[i] - lo[i]
    return vol


def global_key(batch: int, xyz: Sequence[int]) -> GlobalCoord:
    return (int(batch), int(xyz[0]), int(xyz[1]), int(xyz[2]))


def sort_keys(keys: Iterable[GlobalCoord]) -> list[GlobalCoord]:
    """按逻辑坐标 (batch, z, y, x) 排序。"""
    return sorted(keys)


# ---------------------------------------------------------------------------
# 几何：前向映射、逆映射、盒投影——训练与规划共用的唯一真源
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridGeometry:
    """转置卷积的坐标几何契约。

    ``kernel_offsets`` 是显式核偏移表（每一项为 ``(kz, ky, kx)``），
    与样本 ``kernel_offsets`` 一一对应；权重第 0 维按同一顺序排列。
    """

    strides: Coord
    padding: Coord
    dilation: Coord
    kernel_offsets: tuple[Coord, ...]
    output_offset: Coord = (0, 0, 0)
    geometry_id: str = "default"
    version: str = "0"

    def __init__(self, strides: Sequence[int], padding: Sequence[int],
                 dilation: Sequence[int], kernel_offsets: Sequence[Sequence[int]],
                 output_offset: Sequence[int] = (0, 0, 0),
                 geometry_id: str = "default", version: str = "0") -> None:
        object.__setattr__(self, "strides", _as_int_tuple(strides, "strides"))
        object.__setattr__(self, "padding", _as_int_tuple(padding, "padding"))
        object.__setattr__(self, "dilation", _as_int_tuple(dilation, "dilation"))
        offsets = tuple(_as_int_tuple(k, "kernel_offset") for k in kernel_offsets)
        if not offsets:
            raise ValueError("kernel_offsets 不能为空")
        object.__setattr__(self, "kernel_offsets", offsets)
        object.__setattr__(self, "output_offset",
                           _as_int_tuple(output_offset, "output_offset"))
        object.__setattr__(self, "geometry_id", str(geometry_id))
        object.__setattr__(self, "version", str(version))
        if any(s <= 0 for s in self.strides):
            raise ValueError("stride 必须为正整数")
        if any(d <= 0 for d in self.dilation):
            raise ValueError("dilation 必须为正整数")

    # -- 核心映射 ---------------------------------------------------------
    def map_coord(self, abs_coord: Sequence[int], tap: int | Sequence[int]) -> Coord:
        """``q = s*i - p + d*k + offset``；``tap`` 为核表行号或显式偏移。"""
        i = tuple(int(v) for v in abs_coord)
        if isinstance(tap, int):
            if not 0 <= tap < len(self.kernel_offsets):
                raise IndexError(f"核偏移行号 {tap} 越界（共 {len(self.kernel_offsets)} 行）")
            k = self.kernel_offsets[tap]
        else:
            k = _as_int_tuple(tap, "kernel_offset")
        return tuple(
            self.strides[a] * i[a] - self.padding[a]
            + self.dilation[a] * k[a] + self.output_offset[a]
            for a in range(3)
        )  # type: ignore[return-value]

    def map_local(self, origin: Sequence[int], local: Sequence[int],
                  tap: int | Sequence[int]) -> Coord:
        """砖块局部坐标 + 负原点安全的全局粗坐标，再做转置映射。"""
        abs_coord = tuple(int(origin[a]) + int(local[a]) for a in range(3))
        return self.map_coord(abs_coord, tap)

    def inverse_solutions(self, out_coord: Sequence[int], tap: int) -> Coord | None:
        """对固定核行求 ``q -> i`` 的整数解；非整数则该 tap 无对应粗坐标。"""
        q = tuple(int(v) for v in out_coord)
        k = self.kernel_offsets[tap]
        i: list[int] = []
        for a in range(3):
            numerator = (q[a] + self.padding[a] - self.dilation[a] * k[a]
                         - self.output_offset[a])
            stride = self.strides[a]
            if numerator % stride != 0:
                return None
            i.append(numerator // stride)
        return tuple(i)  # type: ignore[return-value]

    def inverse_paths(self, out_coord: Sequence[int]) -> list[tuple[Coord, int]]:
        """输出坐标在所有核行下的可能来路 ``(粗坐标 i, tap)``。"""
        paths: list[tuple[Coord, int]] = []
        for tap in range(len(self.kernel_offsets)):
            i = self.inverse_solutions(out_coord, tap)
            if i is not None:
                paths.append((i, tap))
        return paths

    def iter_projected(self, coarse_lo: Sequence[int], coarse_hi: Sequence[int],
                       ) -> Iterator[tuple[Coord, int, Coord]]:
        """把粗半开盒逐格 × 核行前向投影，产出 ``(q, tap, abs_i)``。"""
        for i in iter_box(coarse_lo, coarse_hi):
            for tap in range(len(self.kernel_offsets)):
                yield self.map_coord(i, tap), tap, i

    def projected_set(self, coarse_lo: Sequence[int], coarse_hi: Sequence[int]) -> set[Coord]:
        return {q for q, _t, _i in self.iter_projected(coarse_lo, coarse_hi)}

    # -- 版本兼容 ---------------------------------------------------------
    def mapping_key(self) -> tuple:
        """决定重叠归属能否合并的完整映射参数指纹。"""
        return (self.strides, self.padding, self.dilation,
                self.kernel_offsets, self.output_offset)

    def same_mapping(self, other: "GridGeometry") -> bool:
        return self.mapping_key() == other.mapping_key()

    def compatible_with(self, other: "GridGeometry | None") -> bool:
        if other is None:
            return True
        return self.same_mapping(other)

    @classmethod
    def from_manifest(cls, manifest: dict[str, Any],
                      geometry_id: str = "capture", version: str = "1") -> "GridGeometry":
        return cls(
            strides=manifest["strides"],
            padding=manifest["padding"],
            dilation=manifest["dilation"],
            kernel_offsets=manifest["kernel_offsets"],
            output_offset=manifest.get("output_offset", (0, 0, 0)),
            geometry_id=geometry_id,
            version=str(manifest.get("geometry_version", version)),
        )


# 便于按任务措辞导入
TransposedConvGeometry = GridGeometry


class CalibrationTable:
    """标定表：按 ``calib_id`` 持有几何版本，支持重叠时的几何相容性判定。"""

    def __init__(self, geometries: dict[str, GridGeometry] | None = None,
                 default_id: str = "default") -> None:
        self.geometries: dict[str, GridGeometry] = dict(geometries or {})
        self.default_id = default_id
        if default_id not in self.geometries:
            self.geometries[default_id] = GridGeometry(
                strides=(1, 1, 1), padding=(0, 0, 0), dilation=(1, 1, 1),
                kernel_offsets=[(0, 0, 0)], geometry_id=default_id)

    def add(self, geometry: GridGeometry) -> "CalibrationTable":
        self.geometries[geometry.geometry_id] = geometry
        return self

    def get(self, calib_id: str | None = None) -> GridGeometry:
        cid = calib_id or self.default_id
        if cid not in self.geometries:
            raise KeyError(f"标定表中没有几何版本 {cid!r}")
        return self.geometries[cid]

    def is_compatible(self, id_a: str | None, id_b: str | None) -> bool:
        return self.get(id_a).compatible_with(self.get(id_b))

    def incompatible_pairs(self, calib_ids: Iterable[str | None]) -> list[tuple[str, str]]:
        ids = [c or self.default_id for c in calib_ids]
        out: list[tuple[str, str]] = []
        uniq = list(dict.fromkeys(ids))
        for a in range(len(uniq)):
            for b in range(a + 1, len(uniq)):
                if not self.geometries[uniq[a]].compatible_with(self.geometries[uniq[b]]):
                    out.append((uniq[a], uniq[b]))
        return out


# ---------------------------------------------------------------------------
# 输入记录：体素块、覆盖证书、撤销
# ---------------------------------------------------------------------------

@dataclass
class VoxelBlock:
    """一个带批次与局部坐标的稀疏体素砖块。

    ``coords`` 形状 ``(N, 3)``，列为局部 ``(z, y, x)``；
    ``values`` 形状 ``(N, C_in)``，与 coords 行一一对应。
    值全零的行仍是活跃观察（带坐标身份），不会被丢弃。
    """

    source: str
    revision: int
    batch: int
    origin: Coord
    coords: np.ndarray
    values: np.ndarray
    priority: int = 0
    calib_id: str | None = None   # None = 使用场景默认标定（共享几何契约）
    box_hi: Coord | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.revision = int(self.revision)
        self.batch = int(self.batch)
        self.origin = _as_int_tuple(self.origin, "origin")
        self.coords = np.asarray(self.coords, dtype=np.int64)
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.coords.ndim != 2 or self.coords.shape[1] != 3:
            raise ValueError(f"block {self.source!r} coords 必须是 (N,3)，"
                             f"得到 {self.coords.shape}")
        if self.values.ndim != 2 or self.values.shape[0] != self.coords.shape[0]:
            raise ValueError(f"block {self.source!r} values 必须是 (N,C) 且行数与 coords 一致")
        if self.box_hi is not None:
            self.box_hi = _as_int_tuple(self.box_hi, "box_hi")
        elif self.coords.shape[0]:
            # 默认粗栅格盒：原点 + 局部坐标包围盒右端（+1，半开）
            self.box_hi = tuple(
                int(self.origin[a]) + int(self.coords[:, a].max()) + 1
                for a in range(3)
            )  # type: ignore[assignment]
        else:
            self.box_hi = self.origin

    @property
    def n(self) -> int:
        return int(self.coords.shape[0])

    @property
    def cin(self) -> int:
        return int(self.values.shape[1])

    @property
    def coarse_lo(self) -> Coord:
        return self.origin

    @property
    def coarse_hi(self) -> Coord:
        assert self.box_hi is not None
        return self.box_hi

    def global_coords(self) -> np.ndarray:
        """``(N,3)`` 全局粗坐标 = origin + local（负原点安全）。"""
        return self.coords + np.asarray(self.origin, dtype=np.int64)

    def contains_cell(self, cell: Sequence[int]) -> bool:
        cell = tuple(int(v) for v in cell)
        return all(self.coarse_lo[a] <= cell[a] < self.coarse_hi[a] for a in range(3))

    def identity(self) -> tuple[str, int]:
        """版本身份：同名 source 的不同 revision 是不同版本，禁止混用。"""
        return (self.source, self.revision)


VoxelBrick = VoxelBlock


@dataclass(frozen=True)
class Certificate:
    """一块粗栅格半开覆盖证书在某修订版本上的状态。"""

    source: str
    revision: int
    lo: Coord
    hi: Coord
    status: str
    batch: int | None = None
    calib_id: str | None = None
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "revision", int(self.revision))
        object.__setattr__(self, "lo", _as_int_tuple(self.lo, "lo"))
        object.__setattr__(self, "hi", _as_int_tuple(self.hi, "hi"))
        if self.status not in CERT_STATUSES:
            raise ValueError(f"证书状态必须是 {CERT_STATUSES} 之一，得到 {self.status!r}")
        if any(self.hi[a] <= self.lo[a] for a in range(3)):
            raise ValueError(f"证书盒必须半开且非空: {self.lo}..{self.hi}")

    def contains(self, cell: Sequence[int]) -> bool:
        cell = tuple(int(v) for v in cell)
        return all(self.lo[a] <= cell[a] < self.hi[a] for a in range(3))


CoverageCertificate = Certificate


@dataclass(frozen=True)
class Revocation:
    """砖块撤销：某 source 在 ``revision`` 起不再参与任何重建/归属。"""

    source: str
    revision: int
    reason: str = "revoked"


# ---------------------------------------------------------------------------
# 重叠归属
# ---------------------------------------------------------------------------

def _owner_key(block: VoxelBlock) -> tuple:
    # revision 优先，其次 source_priority，最后 source 名保证确定性
    return (block.revision, block.priority, block.source)


def resolve_overlap_owner(blocks: dict[str, VoxelBlock],
                         ) -> tuple[dict[tuple[int, Coord], str],
                                    list[tuple[int, str, str, Coord, Coord]]]:
    """计算同一批次内活跃砖块粗盒交集里每个粗坐标格的所有者。

    返回 ``owner[(batch, cell)] -> owner_source`` 与重叠对
    ``(batch, source_a, source_b, lo, hi)``。所有者按
    ``(revision, priority, source)`` 取大；已撤销砖块不应进入 ``blocks``。
    不同批次的同坐标砖块互不构成重叠。
    """
    owner: dict[tuple[int, Coord], str] = {}
    pairs: list[tuple[int, str, str, Coord, Coord]] = []
    sources = list(blocks)
    for ii in range(len(sources)):
        for jj in range(ii + 1, len(sources)):
            a = blocks[sources[ii]]
            b = blocks[sources[jj]]
            if a.batch != b.batch:
                continue
            lo = tuple(max(a.coarse_lo[k], b.coarse_lo[k]) for k in range(3))
            hi = tuple(min(a.coarse_hi[k], b.coarse_hi[k]) for k in range(3))
            if not all(lo[k] < hi[k] for k in range(3)):
                continue
            pairs.append((a.batch, a.source, b.source, lo, hi))
            winner = a if _owner_key(a) > _owner_key(b) else b
            for cell in iter_box(lo, hi):
                key = (a.batch, cell)
                # 多个重叠对可能覆盖同一格；全局再按 key 比较一次
                prev = owner.get(key)
                if prev is None or _owner_key(blocks[winner.source]) > _owner_key(blocks[prev]):
                    owner[key] = winner.source
    return owner, pairs


# ---------------------------------------------------------------------------
# 版本化场景与不可变快照
# ---------------------------------------------------------------------------

class SceneSnapshot:
    """某一修订号下的不可变场景视图（块版本、证书状态、几何）。"""

    def __init__(self, scene: "VersionedScene", revision: int) -> None:
        self.scene = scene
        self.revision = int(revision)
        self.geometry = scene.geometry
        self.calibrations = scene.calibrations

        active: dict[str, VoxelBlock] = {}
        for source, versions in scene.block_history.items():
            revoked_at = scene.revoked_at.get(source)
            candidates = [b for b in versions if b.revision <= self.revision]
            if not candidates:
                continue
            latest = max(candidates, key=lambda b: b.revision)
            if revoked_at is not None and revoked_at <= self.revision:
                continue
            active[source] = latest
        self.blocks: dict[str, VoxelBlock] = active

        # (source, cell) -> 最新覆盖该格的证书状态（按 revision 覆盖）
        self._cert_state: dict[tuple[str, Coord], str] = {}
        for cert in sorted(scene.certificates, key=lambda c: c.revision):
            if cert.revision > self.revision:
                continue
            for cell in iter_box(cert.lo, cert.hi):
                self._cert_state[(cert.source, cell)] = cert.status

        self.overlap_owner, self.overlap_pairs = resolve_overlap_owner(self.blocks)
        self.incompatible_pairs = self._find_incompatible_pairs()

    # -- 证书 -------------------------------------------------------------
    def certificate_state(self, source: str, cell: Sequence[int]) -> str | None:
        return self._cert_state.get((source, tuple(int(v) for v in cell)))

    def effective_certified_cells(self) -> dict[str, set[Coord]]:
        out: dict[str, set[Coord]] = {}
        for (source, cell), status in self._cert_state.items():
            if status == CERTIFIED:
                out.setdefault(source, set()).add(cell)
        return out

    def certified_output_domain(self, batch: int = 0) -> set[GlobalCoord]:
        """certified 粗格经共享几何前向投影得到的精细输出有效域（稀疏集合）。"""
        domain: set[GlobalCoord] = set()
        for source, cells in self.effective_certified_cells().items():
            for cell in cells:
                for tap in range(len(self.geometry.kernel_offsets)):
                    q = self.geometry.map_coord(cell, tap)
                    domain.add(global_key(batch, q))
        return domain

    # -- 几何不相容 -------------------------------------------------------
    def _find_incompatible_pairs(self) -> list[tuple[str, str]]:
        bad: list[tuple[str, str]] = []
        for _batch, a, b, _lo, _hi in self.overlap_pairs:
            ga = self.calibrations.get(self.blocks[a].calib_id)
            gb = self.calibrations.get(self.blocks[b].calib_id)
            if not ga.compatible_with(gb) or not ga.compatible_with(self.geometry):
                bad.append((a, b))
        return bad

    def geometry_incompatible_coords(self, query_lo: Sequence[int],
                                     query_hi: Sequence[int],
                                     batch: int = 0) -> set[GlobalCoord]:
        """重叠且几何契约不一致的区域投影到请求盒内的输出坐标。"""
        qlo = tuple(int(v) for v in query_lo)
        qhi = tuple(int(v) for v in query_hi)
        qset = set(global_key(batch, q) for q in iter_box(qlo, qhi))
        bad: set[GlobalCoord] = set()
        for pair_batch, a, b, lo, hi in self.overlap_pairs:
            if pair_batch != batch:
                continue
            ga = self.calibrations.get(self.blocks[a].calib_id)
            gb = self.calibrations.get(self.blocks[b].calib_id)
            incompatible = (not ga.compatible_with(gb)
                            or not ga.compatible_with(self.geometry)
                            or not gb.compatible_with(self.geometry))
            if not incompatible:
                continue
            for geom in (ga, gb):
                for q in geom.projected_set(lo, hi):
                    gk = global_key(pair_batch, q)
                    if gk in qset:
                        bad.add(gk)
        return bad

    # -- 配对 -------------------------------------------------------------
    def build_pairing(self, ref_id: Any = None,
                      *, register: bool = False) -> "Pairing":
        pairing = build_pairing(self, ref_id=ref_id)
        if register:
            self.scene.register_pairing(pairing)
        return pairing

    def plan(self, query_lo: Sequence[int], query_hi: Sequence[int],
             *, batch: int = 0, weights: np.ndarray | None = None,
             ) -> "QueryResult":
        return plan_snapshot(self, query_lo, query_hi, batch=batch, weights=weights)


class VersionedScene:
    """事件溯源的版本化场景：块版本历史、撤销、证书流、冻结配对注册表。

    所有更正都以带修订号的记录追加；旧版本块与已冻结配对保持不变，
    因此训练端可以持有前一版配对引用而不被后续更正污染。
    """

    def __init__(self, geometry: GridGeometry | None = None,
                 calibrations: CalibrationTable | None = None) -> None:
        self.geometry = geometry or GridGeometry(
            strides=(1, 1, 1), padding=(0, 0, 0), dilation=(1, 1, 1),
            kernel_offsets=[(0, 0, 0)])
        if calibrations is None:
            calibrations = CalibrationTable(default_id=self.geometry.geometry_id)
            calibrations.add(self.geometry)
        self.calibrations = calibrations
        self.block_history: dict[str, list[VoxelBlock]] = {}
        self.revocations: list[Revocation] = []
        self.revoked_at: dict[str, int] = {}
        self.certificates: list[Certificate] = []
        self.pairings: dict[Any, Pairing] = {}
        self._pairing_order: list[Any] = []

    # -- 写入（更正/到达） ------------------------------------------------
    def publish_block(self, block: VoxelBlock) -> "VersionedScene":
        versions = self.block_history.setdefault(block.source, [])
        if versions and block.revision <= max(b.revision for b in versions):
            # 同修订重复发布视为同一版本；更高修订才是修订
            if any(b.revision == block.revision for b in versions):
                versions = [b for b in versions if b.revision != block.revision]
                self.block_history[block.source] = versions
            else:
                raise ValueError(
                    f"block {block.source!r} 修订号必须单调递增: "
                    f"已有 {[b.revision for b in versions]}，收到 {block.revision}")
        versions.append(block)
        versions.sort(key=lambda b: b.revision)
        if block.calib_id is not None and block.calib_id not in self.calibrations.geometries:
            self.calibrations.add(self.geometry)  # 未知标定落到共享契约，避免静默错帧
        return self

    def revoke_block(self, source: str, revision: int, reason: str = "revoked") -> "VersionedScene":
        self.revocations.append(Revocation(source, int(revision), reason))
        prev = self.revoked_at.get(source)
        if prev is None or int(revision) < prev:
            self.revoked_at[source] = int(revision)
        return self

    def add_certificate(self, cert: Certificate) -> "VersionedScene":
        self.certificates.append(cert)
        return self

    def register_pairing(self, pairing: "Pairing") -> "Pairing":
        if pairing.ref_id in self.pairings:
            raise KeyError(f"配对引用 {pairing.ref_id!r} 已存在且冻结，不能被同名版本覆盖")
        self.pairings[pairing.ref_id] = pairing
        self._pairing_order.append(pairing.ref_id)
        return pairing

    def get_pairing(self, ref_id: Any) -> "Pairing":
        if ref_id not in self.pairings:
            raise KeyError(f"没有已冻结的配对引用 {ref_id!r}；请先 freeze_pairing")
        return self.pairings[ref_id]

    def freeze_pairing(self, ref_id: Any, as_of: int) -> "Pairing":
        pairing = self.snapshot(as_of).build_pairing(ref_id=ref_id)
        return self.register_pairing(pairing)

    # -- 读取 -------------------------------------------------------------
    def snapshot(self, revision: int) -> SceneSnapshot:
        return SceneSnapshot(self, revision)

    def latest_revision(self) -> int:
        revs = [b.revision for vs in self.block_history.values() for b in vs]
        revs += [c.revision for c in self.certificates]
        revs += [r.revision for r in self.revocations]
        return max(revs) if revs else 0

    def correction_impact(self, base_revision: int, new_revision: int,
                            query_lo: Sequence[int], query_hi: Sequence[int],
                            *, batch: int = 0, weights: np.ndarray | None = None,
                            ) -> "ImpactReport":
        old = self.snapshot(base_revision)
        new = self.snapshot(new_revision)
        return diff_snapshots(old, new, query_lo, query_hi,
                              batch=batch, weights=weights,
                              base_revision=base_revision, new_revision=new_revision)


VersionedSceneStore = VersionedScene


# ---------------------------------------------------------------------------
# 配对边与冻结配对
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairEdge:
    """一条 ``(块内存储体素行, 核行) -> 全局输出坐标`` 的参与候选边。"""

    batch: int
    q: Coord
    source: str
    block_revision: int
    priority: int
    row: int                       # 该块版本 coords/values 的行号
    local_coord: Coord
    abs_coord: Coord
    tap: int
    kernel_offset: Coord
    participated: bool = True      # 归属失败/几何冲突时为 False（审计保留，不进反传）
    attribution: str = "sole"      # sole / owner / overlap_loser:<owner> / geometry_blocked

    @property
    def key(self) -> GlobalCoord:
        return global_key(self.batch, self.q)

    def identity(self) -> tuple[str, int, int, int]:
        """版本化身份：source, block_revision, row, tap。"""
        return (self.source, self.block_revision, self.row, self.tap)


@dataclass
class SparseOutput:
    """按逻辑坐标排序的稀疏前向输出。"""

    coords: list[GlobalCoord]                 # 已排序
    values: np.ndarray                         # (M, Cout)，与 coords 对齐
    edge_counts: dict[GlobalCoord, int]
    pairing: "Pairing | None" = None

    @property
    def cout(self) -> int:
        return int(self.values.shape[1]) if self.values.size else 0

    def row_of(self, coord: GlobalCoord | Sequence[int], batch: int = 0) -> int:
        """返回坐标在排序输出行中的下标；可传 4 元全局键或 3 元空间坐标。"""
        if len(coord) == 4:
            key = tuple(int(v) for v in coord)  # type: ignore[assignment]
        else:
            key = global_key(batch, coord)
        return self.coords.index(key)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        return {
            "coords": [list(c) for c in self.coords],
            "values": np.asarray(self.values).tolist(),
            "edge_counts": {f"{c[0]},{c[1]},{c[2]},{c[3]}": n
                            for c, n in self.edge_counts.items()},
        }


@dataclass
class RouteRecord:
    coord: GlobalCoord
    cotangent_row: int
    source: str
    block_revision: int
    row: int
    tap: int


@dataclass
class UnroutedGrad:
    coord: GlobalCoord
    cotangent_row: int
    reason: str


@dataclass
class GradientBundle:
    """一次稀疏反传的结果：梯度严格按冻结配对的版本身份落点。"""

    weight_grad: np.ndarray                                  # (K, Cin, Cout)
    voxel_grads: dict[tuple[str, int], np.ndarray]           # (source, rev) -> (N, Cin)
    routed: list[RouteRecord]
    unrouted: list[UnroutedGrad]
    ref_id: Any
    as_of: int
    pairing_fingerprint: str

    def voxel_grad(self, source: str, revision: int) -> np.ndarray:
        return self.voxel_grads[(source, revision)]

    def optimizer_inputs(self) -> dict[str, np.ndarray]:
        """供优化器使用的版本对齐张量（键含版本，杜绝同名坐标混版）。"""
        out: dict[str, np.ndarray] = {"w": self.weight_grad}
        for (source, rev), g in self.voxel_grads.items():
            out[f"voxel::{source}::r{rev}"] = g
        return out

    def routed_coords(self) -> list[GlobalCoord]:
        return sorted({r.coord for r in self.routed})

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "as_of": self.as_of,
            "pairing_fingerprint": self.pairing_fingerprint,
            "weight_grad": self.weight_grad.tolist(),
            "voxel_grads": {f"{s}@r{r}": g.tolist() for (s, r), g in self.voxel_grads.items()},
            "routed": [r.__dict__ for r in self.routed],
            "unrouted": [u.__dict__ for u in self.unrouted],
        }


class Pairing:
    """冻结的训练配对引用：几何快照 + 当时全部候选边与参与边分组。

    配对一旦构建即不可变；后续场景更正不会改变它，反传只访问
    ``participating`` 边。训练端可长期持有本对象作为“前一版配对引用”。
    """

    def __init__(self, *, ref_id: Any, as_of: int, geometry: GridGeometry,
                 snapshot: SceneSnapshot, edges: list[PairEdge]) -> None:
        self.ref_id = ref_id
        self.as_of = int(as_of)
        self.geometry = geometry
        self.snapshot_revision = as_of
        self.edges: list[PairEdge] = list(edges)
        self.participating_edges: list[PairEdge] = [e for e in edges if e.participated]
        self.groups: dict[GlobalCoord, list[PairEdge]] = {}
        for e in self.participating_edges:
            self.groups.setdefault(e.key, []).append(e)
        self.output_coords: list[GlobalCoord] = sort_keys(self.groups)
        # 冻结块版本引用（数组对象即当时版本；场景修订只会追加新版本）
        self.block_versions: dict[tuple[str, int], VoxelBlock] = {
            (b.source, b.revision): b for b in snapshot.blocks.values()
        }
        self.fingerprint = self._compute_fingerprint()

    def _compute_fingerprint(self) -> str:
        import hashlib
        h = hashlib.sha256()
        h.update(repr(self.geometry.mapping_key()).encode("utf-8"))
        h.update(f"|as_of={self.as_of}|ref={self.ref_id!r}".encode("utf-8"))
        for e in sorted(self.edges, key=lambda e: (e.key, e.source, e.block_revision,
                                                   e.row, e.tap)):
            h.update(repr((e.key, e.identity(), e.participated, e.attribution)).encode("utf-8"))
        return h.hexdigest()[:16]

    # -- 前向 -------------------------------------------------------------
    def forward(self, weights: np.ndarray) -> SparseOutput:
        weights = np.asarray(weights, dtype=np.float64)
        k_count = len(self.geometry.kernel_offsets)
        if weights.ndim != 3 or weights.shape[0] != k_count:
            raise ValueError(
                f"weights 形状必须是 (K={k_count}, Cin, Cout)，得到 {weights.shape}")
        cout = weights.shape[2]
        coords = self.output_coords
        values = np.zeros((len(coords), cout), dtype=np.float64)
        edge_counts: dict[GlobalCoord, int] = {}
        index = {k: i for i, k in enumerate(coords)}
        for qk, edges in self.groups.items():
            i = index[qk]
            acc = np.zeros(cout, dtype=np.float64)
            for e in edges:
                block = self.block_versions[(e.source, e.block_revision)]
                v = block.values[e.row]
                w_t = weights[e.tap]            # (Cin, Cout)
                if w_t.shape[0] != v.shape[0]:
                    raise ValueError(
                        f"权重 Cin={w_t.shape[0]} 与块 {e.source} 行 {e.row} 特征维 "
                        f"{v.shape[0]} 不一致")
                acc += v @ w_t
            values[i] = acc
            edge_counts[qk] = len(edges)
        return SparseOutput(coords=coords, values=values,
                            edge_counts=edge_counts, pairing=self)

    # -- 反向 -------------------------------------------------------------
    def backward(self, sparse_grads: Iterable[Sequence[int]], cotangent: np.ndarray,
                 weights: np.ndarray) -> GradientBundle:
        """按稀疏 cotangent 规格反传。

        ``sparse_grads`` 每项为 ``(z, y, x, cotangent_row)``（单批次配对）
        或 ``(batch, z, y, x, cotangent_row)``（多批次）。
        只有冻结配对中存在的输出组会收到梯度；其余记为 ``unrouted``，
        绝不向任何体素/权重写入。
        """
        weights = np.asarray(weights, dtype=np.float64)
        cot = np.asarray(cotangent, dtype=np.float64)
        k_count, cin, cout = weights.shape
        if k_count != len(self.geometry.kernel_offsets):
            raise ValueError("weights 第 0 维必须与 kernel_offsets 行数一致")
        if cot.ndim != 2 or cot.shape[1] != cout:
            raise ValueError(f"cotangent 必须是 (rows, Cout={cout})，得到 {cot.shape}")

        voxel_grads: dict[tuple[str, int], np.ndarray] = {}
        for (src, rev), block in self.block_versions.items():
            voxel_grads[(src, rev)] = np.zeros_like(block.values, dtype=np.float64)
        weight_grad = np.zeros_like(weights, dtype=np.float64)

        routed: list[RouteRecord] = []
        unrouted: list[UnroutedGrad] = []
        default_batch = self._single_batch()

        for spec in sparse_grads:
            spec = list(spec)
            if len(spec) == 4:
                z, y, x, row = spec
                batch = default_batch
            elif len(spec) == 5:
                batch, z, y, x, row = spec
            else:
                raise ValueError(f"sparse_grad 项必须是 4 或 5 列，得到 {spec}")
            row = int(row)
            if not 0 <= row < cot.shape[0]:
                raise IndexError(f"cotangent 行号 {row} 越界（共 {cot.shape[0]} 行）")
            qk = global_key(batch, (int(z), int(y), int(x)))
            g_out = cot[row]
            group = self.groups.get(qk)
            if not group:
                unrouted.append(UnroutedGrad(qk, row, "output_not_in_frozen_pairing"))
                continue
            for e in group:
                block = self.block_versions[(e.source, e.block_revision)]
                v = block.values[e.row]
                w_t = weights[e.tap]
                # dL/dv = W_t @ g_out ; dL/dW_t += outer(v, g_out)
                voxel_grads[(e.source, e.block_revision)][e.row] += w_t @ g_out
                weight_grad[e.tap] += np.outer(v, g_out)
                routed.append(RouteRecord(
                    coord=qk, cotangent_row=row, source=e.source,
                    block_revision=e.block_revision, row=e.row, tap=e.tap))

        return GradientBundle(
            weight_grad=weight_grad, voxel_grads=voxel_grads,
            routed=routed, unrouted=unrouted, ref_id=self.ref_id,
            as_of=self.as_of, pairing_fingerprint=self.fingerprint)

    def _single_batch(self) -> int:
        batches = {e.batch for e in self.edges}
        if len(batches) == 1:
            return next(iter(batches))
        return 0

    def participating_identities(self) -> set[tuple[str, int, int, int]]:
        return {e.identity() for e in self.participating_edges}


TrainingPairing = Pairing


def build_pairing(snapshot: SceneSnapshot, ref_id: Any = None) -> Pairing:
    """从快照构建归属解析后的冻结配对（几何与规划/训练同一套）。"""
    geom = snapshot.geometry
    edges: list[PairEdge] = []
    for source in sorted(snapshot.blocks):
        block = snapshot.blocks[source]
        for row, local in enumerate(block.coords):
            abs_cell = tuple(int(block.origin[a]) + int(local[a]) for a in range(3))
            owner = snapshot.overlap_owner.get((block.batch, abs_cell))
            for tap, offset in enumerate(geom.kernel_offsets):
                q = geom.map_coord(abs_cell, tap)
                # 几何相容性：块的标定几何与共享契约不一致时阻断归属
                block_geom = snapshot.calibrations.get(block.calib_id)
                geom_blocked = not block_geom.compatible_with(geom)
                if geom_blocked:
                    participated, attribution = False, "geometry_blocked"
                elif owner is not None and owner != source:
                    participated, attribution = False, f"overlap_loser:{owner}"
                elif owner == source and snapshot.overlap_pairs:
                    participated, attribution = True, "owner"
                else:
                    participated, attribution = True, "sole"
                edges.append(PairEdge(
                    batch=block.batch, q=q, source=source,
                    block_revision=block.revision, priority=block.priority,
                    row=row, local_coord=tuple(int(v) for v in local),
                    abs_coord=abs_cell, tap=tap, kernel_offset=tuple(offset),
                    participated=participated, attribution=attribution))
    return Pairing(ref_id=ref_id, as_of=snapshot.revision, geometry=geom,
                   snapshot=snapshot, edges=edges)


# ---------------------------------------------------------------------------
# 深度头：可接入的算子门面（NumPy 实现，接口形状对齐稀疏 ConvTranspose）
# ---------------------------------------------------------------------------

class SparseTransposedDepthHead:
    """深度头可直接持有的稀疏转置卷积 + 配对训练接口。

    用法::

        head = SparseTransposedDepthHead(geometry, weights)
        scene = VersionedScene(geometry).publish_block(block)...
        pairing = head.pair(scene, ref_id=4, as_of=4)
        out = head.forward(pairing)
        grads = head.backward(pairing, sparse_grads, cotangent)
        result = head.plan(scene.snapshot(5), lo, hi)
    """

    def __init__(self, geometry: GridGeometry, weights: np.ndarray | None = None) -> None:
        self.geometry = geometry
        self.weights = (np.asarray(weights, dtype=np.float64)
                        if weights is not None else None)

    def pair(self, scene: VersionedScene, ref_id: Any = None, as_of: int | None = None,
             *, freeze: bool = False) -> Pairing:
        rev = scene.latest_revision() if as_of is None else as_of
        snap = scene.snapshot(rev)
        pairing = build_pairing(snap, ref_id=ref_id)
        if freeze:
            scene.register_pairing(pairing)
        return pairing

    def forward(self, pairing: Pairing, weights: np.ndarray | None = None) -> SparseOutput:
        w = self.weights if weights is None else weights
        if w is None:
            raise ValueError("前向需要权重 w：构造 head 时传入或调用时给出")
        return pairing.forward(w)

    def backward(self, pairing: Pairing, sparse_grads: Iterable[Sequence[int]],
                 cotangent: np.ndarray, weights: np.ndarray | None = None) -> GradientBundle:
        w = self.weights if weights is None else weights
        if w is None:
            raise ValueError("反传需要权重 w")
        return pairing.backward(sparse_grads, cotangent, w)

    def plan(self, snapshot: SceneSnapshot, query_lo: Sequence[int],
             query_hi: Sequence[int], *, batch: int = 0,
             weights: np.ndarray | None = None) -> QueryResult:
        w = self.weights if weights is None else weights
        return plan_query(snapshot, query_lo, query_hi, batch=batch, weights=w)


SparseTransposedConv = SparseTransposedDepthHead


def sparse_transposed_conv(blocks: Sequence[VoxelBlock], geometry: GridGeometry,
                          weights: np.ndarray, *, revision: int = 0,
                          ) -> SparseOutput:
    """一次性便捷前向：把给定块放入临时场景的同一快照中计算稀疏转置卷积。"""
    scene = VersionedScene(geometry=geometry)
    for b in blocks:
        scene.publish_block(b)
    snap = scene.snapshot(revision if revision else max(b.revision for b in blocks))
    return snap.build_pairing().forward(weights)


def sparse_backward(pairing: Pairing, sparse_grads: Iterable[Sequence[int]],
                    cotangent: np.ndarray, weights: np.ndarray) -> GradientBundle:
    return pairing.backward(sparse_grads, cotangent, weights)


# ---------------------------------------------------------------------------
# 规划查询：值与有效域分别报告
# ---------------------------------------------------------------------------

@dataclass
class PathInfo:
    """一个输出坐标的一条可能来路及其证书状态。"""

    source: str
    block_revision: int
    abs_cell: Coord
    tap: int
    cert_status: str | None       # None = 没有任何证书覆盖该粗格


@dataclass
class CellReport:
    coord: GlobalCoord
    status: str                   # CELL_CERTIFIED / CELL_UNKNOWN / CELL_INCOMPATIBLE
    value: np.ndarray | None
    value_kind: str
    usable: bool
    owner: str | None
    paths: list[PathInfo] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "coord": list(self.coord),
            "status": self.status,
            "value": None if self.value is None else np.asarray(self.value).tolist(),
            "value_kind": self.value_kind,
            "usable": self.usable,
            "owner": self.owner,
            "paths": [p.__dict__ for p in self.paths],
            "reasons": list(self.reasons),
        }


@dataclass
class QueryResult:
    batch: int
    lo: Coord
    hi: Coord
    cells: list[CellReport]
    weights_provided: bool

    def __post_init__(self) -> None:
        self.cells.sort(key=lambda c: c.coord)

    @property
    def usable_cells(self) -> list[CellReport]:
        return [c for c in self.cells if c.usable]

    @property
    def unknown_cells(self) -> list[CellReport]:
        return [c for c in self.cells if c.status == CELL_UNKNOWN]

    @property
    def incompatible_cells(self) -> list[CellReport]:
        return [c for c in self.cells if c.status == CELL_INCOMPATIBLE]

    @property
    def zero_cells(self) -> list[CellReport]:
        return [c for c in self.cells if c.value_kind in
                (VALUE_ZERO_ACTIVE, VALUE_CONFIRMED_EMPTY)]

    def usable_coords(self) -> list[GlobalCoord]:
        return [c.coord for c in self.usable_cells]

    def coords_by_status(self, status: str) -> list[GlobalCoord]:
        return [c.coord for c in self.cells if c.status == status]

    def get(self, coord: Sequence[int]) -> CellReport | None:
        key = tuple(coord) if len(coord) == 4 else global_key(self.batch, coord)
        for c in self.cells:
            if c.coord == key:
                return c
        return None

    def summary(self) -> dict[str, int]:
        counts = {CELL_CERTIFIED: 0, CELL_UNKNOWN: 0, CELL_INCOMPATIBLE: 0}
        kinds: dict[str, int] = {}
        for c in self.cells:
            counts[c.status] = counts.get(c.status, 0) + 1
            kinds[c.value_kind] = kinds.get(c.value_kind, 0) + 1
        return {"total": len(self.cells), **counts, **{f"kind:{k}": v for k, v in kinds.items()}}

    def to_dict(self) -> dict[str, Any]:
        return {"batch": self.batch, "lo": list(self.lo), "hi": list(self.hi),
                "summary": self.summary(),
                "cells": [c.to_dict() for c in self.cells]}


def _paths_for_coord(snapshot: SceneSnapshot, qxyz: Coord, batch: int
                     ) -> list[PathInfo]:
    """枚举 q 在指定批次所有活跃块粗盒内的可能来路（逆映射，块级局部）。"""
    paths: list[PathInfo] = []
    for source in sorted(snapshot.blocks):
        block = snapshot.blocks[source]
        if block.batch != batch:
            continue  # 批次是重建/规划的隔离边界，不同批次同坐标互不为来路
        for i, tap in snapshot.geometry.inverse_paths(qxyz):
            if block.contains_cell(i):
                paths.append(PathInfo(
                    source=source, block_revision=block.revision, abs_cell=i,
                    tap=tap, cert_status=snapshot.certificate_state(source, i)))
    return paths


def plan_snapshot(snapshot: SceneSnapshot, query_lo: Sequence[int], query_hi: Sequence[int],
                  *, batch: int = 0, weights: np.ndarray | None = None) -> QueryResult:
    """对单个快照的请求细栅格盒做规划交接判定（核心实现）。

    判定规则（每个输出坐标独立）：

    * 落在几何不相容重叠区 -> ``geometry_incompatible``（不可合并，不得使用）；
    * 没有任何活跃块的逆映射来路 -> 覆盖未扫到 -> ``unknown``；
    * 存在来路但任一条粗格证书不是 ``certified``（缺证/unknown/retracted）
      -> ``unknown``，并在 reasons 中给出具体来路；
    * 所有来路均 certified -> ``certified``：
      - 配对中有活跃边且加权值非零 -> ``nonzero``；
      - 有活跃边但值为零 -> ``zero_active``（身份仍在）；
      - 无活跃边（来路格全部是 certified 缺坐标的已查空空单元）
        -> ``confirmed_empty``，给出真正的零。
    """
    qlo = _as_int_tuple(query_lo, "query_lo")
    qhi = _as_int_tuple(query_hi, "query_hi")
    if any(qhi[a] <= qlo[a] for a in range(3)):
        raise ValueError(f"查询盒必须非空半开: {qlo}..{qhi}")

    pairing = build_pairing(snapshot, ref_id=None)
    output = pairing.forward(weights) if weights is not None else None
    value_index = {k: i for i, k in enumerate(output.coords)} if output is not None else {}

    incompat = snapshot.geometry_incompatible_coords(qlo, qhi, batch=batch)

    reports: list[CellReport] = []
    for qxyz in iter_box(qlo, qhi):
        gk = global_key(batch, qxyz)
        if gk in incompat:
            reports.append(CellReport(
                coord=gk, status=CELL_INCOMPATIBLE, value=None,
                value_kind="geometry_blocked", usable=False, owner=None,
                paths=_paths_for_coord(snapshot, qxyz, batch),
                reasons=[f"重叠块几何契约不一致: {snapshot.incompatible_pairs}"]))
            continue

        paths = _paths_for_coord(snapshot, qxyz, batch)
        group = pairing.groups.get(gk, [])
        owner = group[0].source if group else None
        # 归属所有者以配对中参与边的多数/首个版本为准；重叠胜者已在配对内解析
        if group:
            owners = {e.source for e in group}
            if len(owners) == 1:
                owner = next(iter(owners))

        provisional_value = None
        if output is not None and gk in value_index:
            provisional_value = output.values[value_index[gk]].copy()

        if not paths:
            reports.append(CellReport(
                coord=gk, status=CELL_UNKNOWN, value=provisional_value,
                value_kind=VALUE_PROVISIONAL if group else "outside_support",
                usable=False, owner=owner, paths=paths,
                reasons=["逆映射来路不在任何活跃砖块粗盒内：覆盖未扫到"]))
            continue

        bad = [p for p in paths if p.cert_status != CERTIFIED]
        if bad:
            reasons = [
                f"来路 {p.source}@r{p.block_revision} 粗格{p.abs_cell}/tap{p.tap} "
                f"证书状态={p.cert_status or 'missing'}"
                for p in bad
            ]
            reports.append(CellReport(
                coord=gk, status=CELL_UNKNOWN, value=provisional_value,
                value_kind=VALUE_PROVISIONAL if group else "coverage_incomplete",
                usable=False, owner=owner, paths=paths, reasons=reasons))
            continue

        # 所有来路已查清 -> 可交接；区分值的性质
        if provisional_value is not None:
            kind = VALUE_NONZERO if np.any(provisional_value != 0.0) else VALUE_ZERO_ACTIVE
            value = provisional_value
        elif weights is not None:
            cout = weights.shape[2]
            value = np.zeros(cout, dtype=np.float64)
            kind = VALUE_CONFIRMED_EMPTY
        else:
            value = None
            kind = VALUE_CONFIRMED_EMPTY if not group else VALUE_ACTIVE

        reports.append(CellReport(
            coord=gk, status=CELL_CERTIFIED, value=value, value_kind=kind,
            usable=True, owner=owner, paths=paths, reasons=[]))

    return QueryResult(batch=batch, lo=qlo, hi=qhi, cells=reports,
                       weights_provided=weights is not None)


def plan_query(scene_or_snapshot: "VersionedScene | SceneSnapshot",
              query_lo: Sequence[int], query_hi: Sequence[int],
              *, revision: int | None = None, batch: int = 0,
              weights: np.ndarray | None = None) -> QueryResult:
    """顶层便捷函数：可传场景（配合 ``revision``）或快照。"""
    if isinstance(scene_or_snapshot, VersionedScene):
        rev = scene_or_snapshot.latest_revision() if revision is None else revision
        snap = scene_or_snapshot.snapshot(rev)
    else:
        snap = scene_or_snapshot
    return plan_snapshot(snap, query_lo, query_hi, batch=batch, weights=weights)


# ---------------------------------------------------------------------------
# 更正影响范围与增量交接
# ---------------------------------------------------------------------------

@dataclass
class ImpactReport:
    base_revision: int
    new_revision: int
    query_lo: Coord
    query_hi: Coord
    status_changes: list[tuple[GlobalCoord, str, str]]
    value_changes: list[GlobalCoord]
    routing_changed: list[GlobalCoord]
    invalidated_voxel_coords: list[GlobalCoord]
    lost_usable: list[GlobalCoord]
    gained_usable: list[GlobalCoord]
    still_usable: list[GlobalCoord]
    affected_coords: list[GlobalCoord]
    notes: list[str] = field(default_factory=list)

    def is_affected(self, coord: Sequence[int]) -> bool:
        key = tuple(coord) if len(coord) == 4 else None
        if key is not None:
            return key in set(self.affected_coords)
        return any(c[1:] == tuple(coord) for c in self.affected_coords)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_revision": self.base_revision,
            "new_revision": self.new_revision,
            "query_lo": list(self.query_lo),
            "query_hi": list(self.query_hi),
            "status_changes": [[list(c), old, new] for c, old, new in self.status_changes],
            "value_changes": [list(c) for c in self.value_changes],
            "routing_changed": [list(c) for c in self.routing_changed],
            "invalidated_voxel_coords": [list(c) for c in self.invalidated_voxel_coords],
            "lost_usable": [list(c) for c in self.lost_usable],
            "gained_usable": [list(c) for c in self.gained_usable],
            "still_usable": [list(c) for c in self.still_usable],
            "affected_coords": [list(c) for c in self.affected_coords],
            "notes": self.notes,
        }


def _coord_value_signature(report: CellReport) -> tuple | None:
    if report.value is None:
        return None
    return tuple(np.round(np.asarray(report.value), 12).tolist())


def diff_snapshots(old: SceneSnapshot, new: SceneSnapshot,
                   query_lo: Sequence[int], query_hi: Sequence[int],
                   *, batch: int = 0, weights: np.ndarray | None = None,
                   base_revision: int | None = None,
                   new_revision: int | None = None) -> ImpactReport:
    """比较两个版本快照在请求盒内的规划结果与配对路由差异。

    只对请求盒与更正局部投影做重算，不重建全场景。
    """
    r_old = plan_snapshot(old, query_lo, query_hi, batch=batch, weights=weights)
    r_new = plan_snapshot(new, query_lo, query_hi, batch=batch, weights=weights)
    old_map = {c.coord: c for c in r_old.cells}
    new_map = {c.coord: c for c in r_new.cells}
    keys = sorted(set(old_map) | set(new_map))

    status_changes: list[tuple[GlobalCoord, str, str]] = []
    value_changes: list[GlobalCoord] = []
    for k in keys:
        co, cn = old_map.get(k), new_map.get(k)
        so = co.status if co else "<absent>"
        sn = cn.status if cn else "<absent>"
        if so != sn:
            status_changes.append((k, so, sn))
        vo = _coord_value_signature(co) if co else None
        vn = _coord_value_signature(cn) if cn else None
        if vo != vn and (vo is not None or vn is not None):
            value_changes.append(k)

    # 配对路由差异（边身份集合按输出坐标比较）
    p_old = old.build_pairing()
    p_new = new.build_pairing()
    routing_changed: list[GlobalCoord] = []
    for k in sorted(set(p_old.groups) | set(p_new.groups)):
        id_old = sorted(e.identity() for e in p_old.groups.get(k, []))
        id_new = sorted(e.identity() for e in p_new.groups.get(k, []))
        if id_old != id_new:
            routing_changed.append(k)

    old_usable = set(r_old.usable_coords())
    new_usable = set(r_new.usable_coords())
    lost = sorted(old_usable - new_usable)
    gained = sorted(new_usable - old_usable)
    still = sorted(old_usable & new_usable)

    # 失效的旧活跃体素全局坐标：旧快照有、新快照对应 source 版本消失/被撤销
    invalidated: list[GlobalCoord] = []
    for src, block in old.blocks.items():
        nb = new.blocks.get(src)
        if nb is None or nb.revision != block.revision:
            for local in block.coords:
                abs_cell = tuple(int(block.origin[a]) + int(local[a]) for a in range(3))
                for tap in range(len(old.geometry.kernel_offsets)):
                    invalidated.append(global_key(
                        batch, old.geometry.map_coord(abs_cell, tap)))
    invalidated = sorted(set(invalidated))

    affected = sorted(set(lost) | set(gained) | set(routing_changed)
                      | set(value_changes) | set(invalidated))
    notes: list[str] = []
    if still:
        notes.append(f"{len(still)} 个输出坐标在更正前后均已查清，规划方可继续使用")
    if lost:
        notes.append(f"{len(lost)} 个原可用坐标因更正/证书范围变动重新变为不可用")
    if status_changes and not lost:
        notes.append("状态发生变化但未离开可用域（值或归属调整）")

    return ImpactReport(
        base_revision=old.revision if base_revision is None else base_revision,
        new_revision=new.revision if new_revision is None else new_revision,
        query_lo=_as_int_tuple(query_lo, "query_lo"),
        query_hi=_as_int_tuple(query_hi, "query_hi"),
        status_changes=status_changes, value_changes=value_changes,
        routing_changed=routing_changed, invalidated_voxel_coords=invalidated,
        lost_usable=lost, gained_usable=gained, still_usable=still,
        affected_coords=affected, notes=notes)


# ---------------------------------------------------------------------------
# 离线样本接线（samples/capture.json + materials.read 协议）
# ---------------------------------------------------------------------------

SAMPLE_DIR = Path(__file__).resolve().parent / "samples"


def read_verified_tensor(path: str | Path, name: str) -> np.ndarray:
    """读取 ``<name>.json`` 张量并核对形状/类型/负载 sha256（与 materials.read 同协议）。"""
    import hashlib
    directory = Path(path)
    doc = json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))
    payload = json.dumps(doc["values"], separators=(",", ":"), allow_nan=False).encode("ascii")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != doc.get("sha256"):
        raise ValueError(f"数据摘要不符 {name}")
    result = np.asarray(doc["values"], dtype=doc["dtype"])
    if tuple(result.shape) != tuple(doc["shape"]):
        raise ValueError(f"数据维度不符 {name}: {result.shape} vs {doc['shape']}")
    return result


def scene_from_manifest(manifest: dict[str, Any],
                        tensors: dict[str, np.ndarray] | None = None,
                        *, retract_on_retracted_cert: bool = True) -> tuple[
                            GridGeometry, VersionedScene, np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """从 capture.json 风格清单与张量字典构建几何/场景/权重/cotangent/sparse_grads。

    便于测试或上游直接以内存中的协议字典接入，无需落盘。
    清单中块记录第二列是块修订号（A=2、B=3，与 coverage 修订流 2..5 同线）；
    该合成场景为单批次（batch=0），批次维度由本库 API 显式携带。
    """
    tensors = dict(tensors or {})
    geometry = GridGeometry.from_manifest(manifest, geometry_id="capture-shared",
                                         version="1")
    calibs = CalibrationTable({geometry.geometry_id: geometry},
                              default_id=geometry.geometry_id)
    scene = VersionedScene(geometry=geometry, calibrations=calibs)
    priorities = manifest.get("block_priorities", {})

    for rec in manifest["blocks"]:
        source, revision, origin, vox_name, val_name = rec
        if vox_name not in tensors or val_name not in tensors:
            raise KeyError(f"清单块 {source} 需要张量 {vox_name}/{val_name}，"
                           f"可用: {sorted(tensors)}")
        block = VoxelBlock(
            source=str(source), revision=int(revision), batch=0,
            origin=tuple(origin),
            coords=tensors[vox_name],
            values=tensors[val_name].astype(np.float64),
            priority=int(priorities.get(source, 0)),
            calib_id=geometry.geometry_id,
            metadata={"vox_tensor": vox_name, "vals_tensor": val_name})
        scene.publish_block(block)

    for rec in manifest["coverage"]:
        source, revision, lo, hi, status = rec
        cert = Certificate(source=str(source), revision=int(revision),
                          lo=tuple(lo), hi=tuple(hi), status=str(status),
                          batch=0)
        scene.add_certificate(cert)
        # 样本中 rev5 的 retracted 记录覆盖 B 整块，即砖块撤销事件
        if retract_on_retracted_cert and status == RETRACTED:
            scene.revoke_block(str(source), int(revision),
                               reason="coverage certificate retracted")

    if "w" not in tensors or "cotangent" not in tensors:
        raise KeyError("清单 tensors 需包含 w 与 cotangent")
    weights = np.asarray(tensors["w"], dtype=np.float64)
    cotangent = np.asarray(tensors["cotangent"], dtype=np.float64)
    sparse_grads = [tuple(int(v) for v in row) for row in manifest["sparse_grads"]]
    return geometry, scene, weights, cotangent, sparse_grads


def build_scenario_from_manifest(manifest: dict[str, Any],
                                 tensors: dict[str, np.ndarray] | None = None) -> "SampleScenario":
    geometry, scene, weights, cotangent, sparse_grads = scene_from_manifest(
        manifest, tensors)
    return SampleScenario(
        manifest=manifest, scene=scene, geometry=geometry, weights=weights,
        cotangent=cotangent, sparse_grads=sparse_grads,
        query_lo=tuple(manifest["query_lo"]),
        query_hi=tuple(manifest["query_hi"]),
        workspace_bytes=int(manifest.get("workspace_bytes", 0)))


def load_capture(directory: str | Path = SAMPLE_DIR,
                 ) -> "SampleScenario":
    """读取 ``samples/`` 离线采集协议（校验负载摘要），构建可运行的样本场景。"""
    directory = Path(directory)
    manifest = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
    names = manifest.get("tensors", [])
    tensors = {name: read_verified_tensor(directory, name) for name in names}
    return build_scenario_from_manifest(manifest, tensors)


@dataclass
class SampleScenario:
    manifest: dict[str, Any]
    scene: VersionedScene
    geometry: GridGeometry
    weights: np.ndarray
    cotangent: np.ndarray
    sparse_grads: list[tuple[int, ...]]
    query_lo: Coord
    query_hi: Coord
    workspace_bytes: int = 0

    # -- 协议事件对应的标准动作 -------------------------------------------
    def pairing_ref4(self) -> Pairing:
        """事件 train-ref=4：冻结 rev4 状态的训练配对（B 已 certified 缩盒，rev5 未到）。"""
        if 4 in self.scene.pairings:
            return self.scene.pairings[4]
        return self.scene.freeze_pairing(ref_id=4, as_of=4)

    def backward_ref4(self, pairing: Pairing | None = None) -> GradientBundle:
        pairing = pairing or self.pairing_ref4()
        return pairing.backward(self.sparse_grads, self.cotangent, self.weights)

    def query_revision(self, revision: int) -> QueryResult:
        """事件 query=2 / query=5：对指定修订状态做规划交接查询。"""
        return plan_query(self.scene, self.query_lo, self.query_hi,
                          revision=revision, batch=0, weights=self.weights)

    def impact_rev5(self) -> ImpactReport:
        """cert B rev5 retracted（B 撤销）相对 rev4 的更正影响范围。"""
        return self.scene.correction_impact(4, 5, self.query_lo, self.query_hi,
                                            batch=0, weights=self.weights)

    def report(self) -> dict[str, Any]:
        pairing = self.pairing_ref4()
        grads = pairing.backward(self.sparse_grads, self.cotangent, self.weights)
        q2 = self.query_revision(2)
        q5 = self.query_revision(5)
        impact = self.impact_rev5()
        fwd4 = pairing.forward(self.weights)
        return {
            "geometry": {
                "strides": list(self.geometry.strides),
                "padding": list(self.geometry.padding),
                "dilation": list(self.geometry.dilation),
                "kernel_offsets": [list(k) for k in self.geometry.kernel_offsets],
            },
            "pairing_ref4": {
                "edges_total": len(pairing.edges),
                "edges_participating": len(pairing.participating_edges),
                "outputs": [list(c) for c in pairing.output_coords],
                "fingerprint": pairing.fingerprint,
            },
            "forward_ref4": fwd4.to_dict(),
            "backward_ref4": grads.to_dict(),
            "query_rev2": q2.summary(),
            "query_rev5": q5.summary(),
            "usable_rev2": [list(c) for c in q2.usable_coords()],
            "usable_rev5": [list(c) for c in q5.usable_coords()],
            "impact_4_to_5": impact.to_dict(),
            "workspace_bytes_declared": self.workspace_bytes,
        }


# ---------------------------------------------------------------------------
# 黄金核对与命令行演示
# ---------------------------------------------------------------------------

# 由协议几何独立算出的关键黄金值（float64 累积，输入为样本 float32 提升）
GOLDEN = {
    "route_coords": [(0, -1, -2), (0, 0, 0), (0, 1, 2)],
    "unrouted_coords": [(0, 3, 4)],
    "a_row0_grad": [-0.34544104, -0.29082805],
    "b_row0_grad": [2.65355277, -0.82376856],
    "b_row1_grad": [-1.40898752, -3.83724999],
    "w_tap1_ci1": [0.92631567, 1.78132890, -5.67245670],
    "w_tap2_ci0": [-3.87067030, 4.61924930, 0.28515870],
    "usable_rev2_count": 20,
    "usable_rev5_count": 20,
}


def golden_check(scenario: SampleScenario | None = None) -> list[str]:
    """对照样本协议核对关键语义；返回失败信息列表（空列表表示全部通过）。"""
    sc = scenario or load_capture()
    failures: list[str] = []
    pairing = sc.pairing_ref4()
    bundle = pairing.backward(sc.sparse_grads, sc.cotangent, sc.weights)

    routed_q = [tuple(r.coord[1:]) for r in bundle.routed]
    if routed_q != GOLDEN["route_coords"]:
        failures.append(f"路由坐标不符: {routed_q} != {GOLDEN['route_coords']}")
    unrouted_q = [tuple(u.coord[1:]) for u in bundle.unrouted]
    if unrouted_q != GOLDEN["unrouted_coords"]:
        failures.append(f"未路由坐标不符: {unrouted_q}")

    ga = bundle.voxel_grads[("A", 2)][0]
    gb0 = bundle.voxel_grads[("B", 3)][0]
    gb1 = bundle.voxel_grads[("B", 3)][1]
    for name, got, want in (
        ("A.r0 grad", ga, GOLDEN["a_row0_grad"]),
        ("B.r0 grad", gb0, GOLDEN["b_row0_grad"]),
        ("B.r1 grad", gb1, GOLDEN["b_row1_grad"]),
    ):
        if not np.allclose(got, want, rtol=2e-5, atol=2e-6):
            failures.append(f"{name} 不符: {got.tolist()} vs {want}")

    wg = bundle.weight_grad
    if not np.allclose(wg[1, 1], GOLDEN["w_tap1_ci1"], rtol=2e-5, atol=2e-6):
        failures.append(f"w tap1 ci1 不符: {wg[1,1].tolist()}")
    if not np.allclose(wg[2, 0], GOLDEN["w_tap2_ci0"], rtol=2e-5, atol=2e-6):
        failures.append(f"w tap2 ci0 不符: {wg[2,0].tolist()}")
    # A 的重叠行（A.r1/A.r2）作为归属失败者不得收到梯度
    if np.any(bundle.voxel_grads[("A", 2)][1:3] != 0.0):
        failures.append("A 的重叠归属失败行不应收到反传梯度")
    # tap0 权重梯度来自全零值 A.r0，必须为零（身份仍有体素梯度）
    if np.any(wg[0] != 0.0):
        failures.append("全零值活跃体素对 weight_grad 的贡献必须为零")

    q2 = sc.query_revision(2)
    q5 = sc.query_revision(5)
    if len(q2.usable_coords()) != GOLDEN["usable_rev2_count"]:
        failures.append(f"rev2 可用域数量 {len(q2.usable_coords())} != 20")
    if len(q5.usable_coords()) != GOLDEN["usable_rev5_count"]:
        failures.append(f"rev5 可用域数量 {len(q5.usable_coords())} != 20（A 未变化区域应继续可用）")
    u2 = set(q2.usable_coords())
    u5 = set(q5.usable_coords())
    if u2 != u5:
        failures.append("rev2 与 rev5 的 A 侧已查清域应一致")

    impact = sc.impact_rev5()
    if not impact.still_usable:
        failures.append("更正影响报告必须给出未变化且继续可用的坐标")
    if not impact.lost_usable:
        failures.append("rev5 撤销 B 后必须有坐标离开可用域")

    # 负原点身份核对：A 原点 z? 实际 A origin=[0,0,-1]，
    # A.r0 局部 (0,0,0) -> 全局粗 (0,0,-1) -> q=(0,-1,-2)
    edge0 = [e for e in pairing.edges if e.source == "A" and e.row == 0 and e.tap == 0][0]
    if edge0.abs_coord != (0, 0, -1) or edge0.q != (0, -1, -2):
        failures.append(f"负原点全局身份映射错误: {edge0.abs_coord=} {edge0.q=}")
    return failures


def run_demo(*, verbose: bool = True) -> SampleScenario:
    """加载样本、跑通 配对->前向/反传->规划->影响 全链路并做黄金核对。"""
    sc = load_capture()
    failures = golden_check(sc)
    if verbose:
        pairing = sc.pairing_ref4()
        bundle = pairing.backward(sc.sparse_grads, sc.cotangent, sc.weights)
        q2 = sc.query_revision(2)
        q5 = sc.query_revision(5)
        impact = sc.impact_rev5()
        print("== 几何 ==")
        print(" strides", sc.geometry.strides, "padding", sc.geometry.padding,
              "dilation", sc.geometry.dilation)
        print(" kernel_offsets", sc.geometry.kernel_offsets)
        print(" A 负原点映射样例: origin", sc.scene.snapshot(4).blocks["A"].origin,
              "A.r0/tap0 ->",
              sc.geometry.map_local((0, 0, -1), (0, 0, 0), 0))
        print("== 训练配对 ref=4 ==")
        print(f" 候选边 {len(pairing.edges)}，参与边 {len(pairing.participating_edges)}，"
              f"输出坐标 {len(pairing.output_coords)}，指纹 {pairing.fingerprint}")
        for r in bundle.routed:
            print(f"  route {r.coord} <- {r.source}@r{r.block_revision} row{r.row} tap{r.tap} "
                  f"(cot row {r.cotangent_row})")
        for u in bundle.unrouted:
            print(f"  unrouted {u.coord} cot row {u.cotangent_row}: {u.reason}")
        print(" weight_grad 非零 tap:",
              [t for t in range(sc.weights.shape[0]) if np.any(bundle.weight_grad[t] != 0)])
        print("== 规划查询 ==")
        print(" rev2(仅A) 汇总:", q2.summary())
        print(" rev5(B撤销) 汇总:", q5.summary())
        print(" rev5 仍可用(未变化A域) 数量:", len(impact.still_usable))
        print(" rev4->rev5 失去可用:", [list(c) for c in impact.lost_usable])
        print(" 影响坐标数:", len(impact.affected_coords))
        for note in impact.notes:
            print("  note:", note)
        print("== 黄金核对 ==")
        if failures:
            for f in failures:
                print("  FAIL", f)
        else:
            print("  ALL GOLDEN CHECKS PASSED")
    if failures:
        raise AssertionError("样本黄金核对失败: " + "; ".join(failures))
    return sc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="活跃体素稀疏转置卷积：样本全链路演示与黄金核对")
    parser.add_argument("--check", action="store_true", help="只运行样本黄金核对")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 报告")
    args = parser.parse_args(argv)
    if args.json:
        sc = load_capture()
        print(json.dumps(sc.report(), ensure_ascii=False, indent=2))
        return 0
    sc = load_capture()
    failures = golden_check(sc)
    if args.check:
        if failures:
            for f in failures:
                print("FAIL", f)
            print(f"golden check: {len(failures)} failure(s)")
            return 1
        print("ALL GOLDEN CHECKS PASSED")
        return 0
    try:
        run_demo()
    except AssertionError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
