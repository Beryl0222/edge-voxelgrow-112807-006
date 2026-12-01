"""转置卷积 / 训练配对 / 证书可见域 / 增量交接的契约测试。

运行: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import importlib
import json
import unittest

import numpy as np

import transconv as tc
from transconv import (
    CERTIFIED, UNKNOWN, RETRACTED,
    CELL_CERTIFIED, CELL_UNKNOWN, CELL_INCOMPATIBLE,
    VALUE_NONZERO, VALUE_ZERO_ACTIVE, VALUE_CONFIRMED_EMPTY,
    GridGeometry, CalibrationTable, VoxelBlock, Certificate,
    VersionedScene, build_pairing, golden_check, load_capture,
)


SAMPLE_DIR = None  # 使用 transconv 默认 samples/


def sample_geometry() -> GridGeometry:
    return GridGeometry(
        strides=(1, 2, 2), padding=(0, 1, 0), dilation=(1, 1, 2),
        kernel_offsets=[(0, 0, 0), (0, 0, 1), (0, 1, 0)],
        geometry_id="capture-shared")


class GeometryTest(unittest.TestCase):
    def test_manifest_formula_and_negative_origin(self):
        g = sample_geometry()
        # README 公式: q = stride*i - pad + dilation*k
        # A 原点 (0,0,-1)，局部 (0,0,0) -> 全局粗 (0,0,-1)，tap0 -> (0,-1,-2)
        self.assertEqual(g.map_local((0, 0, -1), (0, 0, 0), 0), (0, -1, -2))
        # A 局部 (0,0,1) -> 粗 (0,0,0)，tap2 偏移 (0,1,0) -> (0,0,0)
        self.assertEqual(g.map_local((0, 0, -1), (0, 0, 1), 2), (0, 0, 0))
        # 负原点 + 任意负坐标
        self.assertEqual(g.map_local((-2, -3, -5), (0, 0, 0), 0), (-2, -7, -10))
        # output_offset 是同一几何契约的一部分
        g2 = GridGeometry((2, 2, 2), (0, 0, 0), (1, 1, 1), [(0, 0, 0)],
                           output_offset=(1, 2, 3))
        self.assertEqual(g2.map_coord((0, 0, 0), 0), (1, 2, 3))
        self.assertEqual(g2.map_coord((1, 1, 1), 0), (3, 4, 5))

    def test_inverse_roundtrip_and_non_integer(self):
        g = sample_geometry()
        for q in [(0, -1, -2), (0, 0, 0), (0, 1, 2), (1, -1, 4)]:
            for tap in range(len(g.kernel_offsets)):
                i = g.inverse_solutions(q, tap)
                if i is not None:
                    self.assertEqual(g.map_coord(i, tap), q)
        # q=(0,3,4) 对 tap2(ky=1) 的 y 逆解非整数
        self.assertIsNone(g.inverse_solutions((0, 3, 4), 2))
        paths = g.inverse_paths((0, 3, 4))
        # tap0 -> (0,2,2), tap1 -> (0,2,1) 是整数来路；tap2 无解
        self.assertIn(((0, 2, 2), 0), paths)
        self.assertIn(((0, 2, 1), 1), paths)

    def test_mapping_fingerprint_detects_geometry_version_change(self):
        g1 = sample_geometry()
        g2 = GridGeometry((1, 2, 2), (0, 1, 0), (1, 1, 3),
                          [(0, 0, 0), (0, 0, 1), (0, 1, 0)])
        self.assertTrue(g1.compatible_with(sample_geometry()))
        self.assertFalse(g1.compatible_with(g2))
        table = CalibrationTable({g1.geometry_id: g1, "v2": g2},
                                 default_id=g1.geometry_id)
        self.assertEqual(table.incompatible_pairs(
            [g1.geometry_id, "v2"]), [(g1.geometry_id, "v2")])


class SampleProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = load_capture()

    def test_golden_check_passes(self):
        self.assertEqual(golden_check(self.sc), [])

    def test_manifest_protocol_facts(self):
        m = self.sc.manifest
        self.assertTrue(m["blocks"][0][2][-1] < 0)            # A 负原点
        self.assertEqual(self.sc.weights.shape[0],
                         len(m["kernel_offsets"]))            # w tap 轴对齐
        self.assertTrue((self.sc.weights is not None))
        # vals_a 存在全零行但仍是存储活跃坐标
        va = tc.read_verified_tensor(SAMPLE_DIR or tc.SAMPLE_DIR, "vals_a")
        self.assertTrue((va == 0).all(axis=1).any())
        self.assertEqual(m["coverage"][-1][-1], RETRACTED)

    def test_frozen_pairing_routes_only_participants(self):
        p = self.sc.pairing_ref4()
        b = p.backward(self.sc.sparse_grads, self.sc.cotangent, self.sc.weights)
        routed = [tuple(r.coord[1:]) for r in b.routed]
        self.assertEqual(routed, [(0, -1, -2), (0, 0, 0), (0, 1, 2)])
        self.assertEqual([tuple(u.coord[1:]) for u in b.unrouted], [(0, 3, 4)])
        # 版本化梯度落点
        self.assertIn(("A", 2), b.voxel_grads)
        self.assertIn(("B", 3), b.voxel_grads)
        # A 的两个重叠归属失败行（row1/row2）梯度必须为零
        self.assertTrue(np.all(b.voxel_grads[("A", 2)][1:3] == 0.0))
        # A.row0 是全零值活跃体素：体素梯度非零，其 weight 贡献为零
        self.assertFalse(np.allclose(b.voxel_grads[("A", 2)][0], 0))
        self.assertTrue(np.all(b.weight_grad[0] == 0.0))
        # 关键黄金数值
        np.testing.assert_allclose(b.voxel_grads[("A", 2)][0],
                                   [-0.34544104, -0.29082805], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(b.voxel_grads[("B", 3)][0],
                                   [2.65355277, -0.82376856], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(b.voxel_grads[("B", 3)][1],
                                   [-1.40898752, -3.83724999], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(b.weight_grad[1, 1],
                                   [0.92631567, 1.78132890, -5.67245670],
                                   rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(b.weight_grad[2, 0],
                                   [-3.87067030, 4.61924930, 0.28515870],
                                   rtol=2e-5, atol=2e-6)
        # 配对边统计：21 候选 = A12 + B9；6 条 A 重叠边被判失败者
        self.assertEqual(len(p.edges), 21)
        self.assertEqual(len(p.participating_edges), 15)
        self.assertEqual(len(p.output_coords), 14)

    def test_pairing_is_frozen_against_later_corrections(self):
        sc = load_capture()
        scene = sc.scene
        p4 = scene.freeze_pairing(4, as_of=4)
        before = p4.backward(sc.sparse_grads, sc.cotangent, sc.weights)
        fp_before = p4.fingerprint
        # 下一批更正：A 出新版 + 撤销 A（rev99），不应影响 ref4
        scene.publish_block(VoxelBlock(
            source="A", revision=99, batch=0, origin=(0, 0, -1),
            coords=np.array([[0, 0, 0]], dtype=np.int64),
            values=np.array([[9.0, 9.0]]), priority=2,
            calib_id=sc.geometry.geometry_id))
        scene.revoke_block("A", 99, reason="next batch correction")
        p4_again = scene.get_pairing(4)
        self.assertIs(p4_again, p4)
        self.assertEqual(p4.fingerprint, fp_before)
        after = p4_again.backward(sc.sparse_grads, sc.cotangent, sc.weights)
        np.testing.assert_array_equal(after.weight_grad, before.weight_grad)
        for key in before.voxel_grads:
            np.testing.assert_array_equal(after.voxel_grads[key],
                                          before.voxel_grads[key])
        # 同名引用不能被新版本覆盖注册
        with self.assertRaises(KeyError):
            scene.register_pairing(p4)
        # 新快照反映更正：A 已撤销
        self.assertNotIn("A", scene.snapshot(99).blocks)

    def test_report_is_json_serializable(self):
        sc = self.sc
        text = json.dumps(sc.report(), ensure_ascii=False)
        self.assertIn("pairing_ref4", text)

    def test_cli_check_returns_zero(self):
        self.assertEqual(tc.main(["--check"]), 0)


class SyntheticOverlapBackwardTest(unittest.TestCase):
    """最小双块重叠：归属按 revision 优先，反传只到胜者版本行。"""

    def _scene(self):
        g = GridGeometry((1, 1, 1), (0, 0, 0), (1, 1, 1), [(0, 0, 0)],
                         geometry_id="id")
        ct = CalibrationTable({g.geometry_id: g}, default_id=g.geometry_id)
        scene = VersionedScene(geometry=g, calibrations=ct)
        scene.publish_block(VoxelBlock(
            source="A", revision=1, batch=0, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0]]), values=np.array([[1.0, 0.0]]),
            priority=1, calib_id="id", box_hi=(1, 1, 1)))
        scene.publish_block(VoxelBlock(
            source="B", revision=2, batch=0, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0]]), values=np.array([[0.0, 1.0]]),
            priority=2, calib_id="id", box_hi=(1, 1, 1)))
        scene.add_certificate(Certificate("A", 1, (0, 0, 0), (1, 1, 1), CERTIFIED))
        scene.add_certificate(Certificate("B", 2, (0, 0, 0), (1, 1, 1), CERTIFIED))
        w = np.eye(2, 2, dtype=np.float64).reshape(1, 2, 2)  # K=1,Cin=Cout=2
        cot = np.array([[1.0, 1.0]])
        return scene, g, w, cot

    def test_owner_wins_gradient_routing(self):
        scene, g, w, cot = self._scene()
        snap = scene.snapshot(2)
        p = build_pairing(snap, ref_id="s")
        self.assertEqual(snap.overlap_owner[(0, (0, 0, 0))], "B")
        bundle = p.backward([(0, 0, 0, 0)], cot, w)
        self.assertEqual([r.source for r in bundle.routed], ["B"])
        np.testing.assert_allclose(bundle.voxel_grads[("B", 2)][0], [1.0, 1.0])
        np.testing.assert_allclose(bundle.voxel_grads[("A", 1)][0], [0.0, 0.0])
        np.testing.assert_allclose(bundle.weight_grad[0],
                                   [[0.0, 0.0], [1.0, 1.0]])
        out = p.forward(w)
        np.testing.assert_allclose(out.values[0], [0.0, 1.0])

    def test_multibatch_distinct_identity(self):
        scene, g, w, cot = self._scene()
        # 再放一个 batch=1 的同坐标块 C（独立 source，避免与 A/B 版本线冲突）
        scene.publish_block(VoxelBlock(
            source="C", revision=1, batch=1, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0]]), values=np.array([[5.0, 5.0]]),
            priority=0, calib_id="id", box_hi=(1, 1, 1)))
        scene.add_certificate(Certificate("C", 1, (0, 0, 0), (1, 1, 1), CERTIFIED, batch=1))
        p = scene.freeze_pairing("mb", as_of=2)
        bundle = p.backward(
            [(0, 0, 0, 0, 0), (1, 0, 0, 0, 0)],  # (batch,z,y,x,row)
            np.array([[1.0, 0.0]]), w)
        coords = sorted(r.coord for r in bundle.routed)
        self.assertEqual(coords, [(0, 0, 0, 0), (1, 0, 0, 0)])
        # batch1 的 C 行梯度 = W @ [1,0] = [1,0]（W=I），输入值 [5,5]
        np.testing.assert_allclose(bundle.voxel_grads[("C", 1)][0], [1.0, 0.0])

    def test_planning_paths_scoped_by_batch(self):
        scene, g, w, cot = self._scene()
        # batch=1 的 D 同坐标但证书 unknown：不得污染 batch=0 的判定
        scene.publish_block(VoxelBlock(
            source="D", revision=1, batch=1, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0]]), values=np.array([[9.0, 9.0]]),
            priority=0, calib_id="id", box_hi=(1, 1, 1)))
        scene.add_certificate(Certificate("D", 1, (0, 0, 0), (1, 1, 1),
                                           UNKNOWN, batch=1))
        r0 = tc.plan_query(scene, (0, 0, 0), (1, 1, 1),
                           revision=2, batch=0, weights=w)
        c0 = r0.get((0, 0, 0, 0))
        self.assertEqual(c0.status, CELL_CERTIFIED)
        np.testing.assert_allclose(c0.value, [0.0, 1.0])  # 重叠胜者 B 的值
        r1 = tc.plan_query(scene, (0, 0, 0), (1, 1, 1),
                           revision=2, batch=1, weights=w)
        c1 = r1.get((1, 0, 0, 0))
        self.assertEqual(c1.status, CELL_UNKNOWN)


class PlannerClassificationTest(unittest.TestCase):
    G = GridGeometry((1, 1, 1), (0, 0, 0), (1, 1, 1), [(0, 0, 0)],
                     geometry_id="id")
    W = np.array([[[2.0]]])  # (K=1,Cin=1,Cout=1)

    def _scene(self, status=CERTIFIED, *, cert_hi=(1, 1, 3),
               coords=None, values=None, revoke=False):
        ct = CalibrationTable({self.G.geometry_id: self.G},
                              default_id=self.G.geometry_id)
        scene = VersionedScene(geometry=self.G, calibrations=ct)
        coords = np.array([[0, 0, 0]] if coords is None else coords)
        values = np.array([[1.0]] if values is None else values)
        scene.publish_block(VoxelBlock(
            source="S", revision=1, batch=0, origin=(0, 0, 0),
            coords=coords, values=values, priority=0,
            calib_id="id", box_hi=cert_hi))
        scene.add_certificate(Certificate("S", 1, (0, 0, 0), cert_hi, status))
        if revoke:
            scene.revoke_block("S", 2)
        return scene

    def test_nonzero_zero_active_and_confirmed_empty(self):
        # 盒内三个粗格：row0 活跃非零；row1 是存储的全零活跃行；row2 缺坐标=已查空
        scene = self._scene(
            CERTIFIED, cert_hi=(1, 1, 3),
            coords=np.array([[0, 0, 0], [0, 0, 1]]),
            values=np.array([[1.0], [0.0]]))
        res = tc.plan_query(scene, (0, 0, 0), (1, 1, 3),
                            revision=1, weights=self.W)
        by = {c.coord[3]: c for c in res.cells}
        self.assertEqual(by[0].status, CELL_CERTIFIED)
        self.assertEqual(by[0].value_kind, VALUE_NONZERO)
        np.testing.assert_allclose(by[0].value, [2.0])
        self.assertEqual(by[1].status, CELL_CERTIFIED)
        self.assertEqual(by[1].value_kind, VALUE_ZERO_ACTIVE)  # 全零行仍有身份
        np.testing.assert_allclose(by[1].value, [0.0])
        self.assertEqual(by[2].status, CELL_CERTIFIED)
        self.assertEqual(by[2].value_kind, VALUE_CONFIRMED_EMPTY)  # 缺坐标=真零
        np.testing.assert_allclose(by[2].value, [0.0])
        self.assertTrue(all(c.usable for c in res.cells))
        # 排序按逻辑坐标
        self.assertEqual([c.coord for c in res.cells],
                         [(0, 0, 0, i) for i in range(3)])

    def test_missing_and_unknown_coverage_are_unusable(self):
        # 完全没有证书
        ct = CalibrationTable({self.G.geometry_id: self.G},
                              default_id=self.G.geometry_id)
        scene = VersionedScene(geometry=self.G, calibrations=ct)
        scene.publish_block(VoxelBlock(
            source="S", revision=1, batch=0, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0]]), values=np.array([[1.0]]),
            calib_id="id", box_hi=(1, 1, 2)))
        res = tc.plan_query(scene, (0, 0, 0), (1, 1, 2),
                            revision=1, weights=self.W)
        self.assertTrue(all(c.status == CELL_UNKNOWN for c in res.cells))
        self.assertTrue(all(not c.usable for c in res.cells))
        # 活跃观测的临时值仍随报告给出，但不能交给规划
        self.assertIsNotNone(res.get((0, 0, 0, 0)).value)

        # unknown 证书同样不可用
        scene2 = self._scene(UNKNOWN, cert_hi=(1, 1, 2))
        res2 = tc.plan_query(scene2, (0, 0, 0), (1, 1, 2),
                             revision=1, weights=self.W)
        self.assertTrue(all(c.status == CELL_UNKNOWN for c in res2.cells))
        self.assertTrue(any("证书状态=unknown" in r for c in res2.cells for r in c.reasons))

    def test_retracted_certificate_turns_domain_unknown_without_new_values(self):
        scene = self._scene(CERTIFIED, cert_hi=(1, 1, 2),
                            coords=np.array([[0, 0, 0]]), values=np.array([[1.0]]))
        res1 = tc.plan_query(scene, (0, 0, 0), (1, 1, 2), revision=1, weights=self.W)
        self.assertTrue(all(c.usable for c in res1.cells))
        # 同一范围的新证书修订把状态改为 retracted（没有任何新体素数值）
        scene.add_certificate(Certificate("S", 2, (0, 0, 0), (1, 1, 2), RETRACTED))
        res2 = tc.plan_query(scene, (0, 0, 0), (1, 1, 2), revision=2, weights=self.W)
        self.assertTrue(all(c.status == CELL_UNKNOWN for c in res2.cells))
        impact = scene.correction_impact(1, 2, (0, 0, 0), (1, 1, 2), weights=self.W)
        self.assertEqual(impact.lost_usable, [(0, 0, 0, 0), (0, 0, 0, 1)])
        self.assertEqual(impact.still_usable, [])

    def test_geometry_incompatibility_distinct_from_coverage(self):
        g_other = GridGeometry((1, 2, 2), (0, 1, 0), (1, 1, 2),
                                [(0, 0, 0), (0, 0, 1), (0, 1, 0)],
                                geometry_id="part-v2")
        ct = CalibrationTable({self.G.geometry_id: self.G, "part-v2": g_other},
                              default_id=self.G.geometry_id)
        scene = VersionedScene(geometry=self.G, calibrations=ct)
        for src, cid, rev in [("A", "id", 1), ("B", "part-v2", 2)]:
            scene.publish_block(VoxelBlock(
                source=src, revision=rev, batch=0, origin=(0, 0, 0),
                coords=np.array([[0, 0, 0]]), values=np.array([[1.0]]),
                priority=rev, calib_id=cid, box_hi=(2, 2, 2)))
            scene.add_certificate(Certificate(src, rev, (0, 0, 0), (2, 2, 2), CERTIFIED))
        res = tc.plan_query(scene, (0, 0, 0), (2, 2, 2), revision=2, weights=self.W)
        bad = res.incompatible_cells
        self.assertTrue(bad, "几何换版导致重叠归属不相容时必须显式报告")
        self.assertTrue(all(c.status == CELL_INCOMPATIBLE for c in bad))
        self.assertTrue(all(not c.usable for c in bad))
        self.assertTrue(any("几何契约不一致" in r for c in bad for r in c.reasons))
        # 三种响应在同一库里可区分：
        #   几何不相容 -> CELL_INCOMPATIBLE
        #   覆盖不足   -> CELL_UNKNOWN（见上一测试）
        #   无非零值   -> CELL_CERTIFIED + confirmed_empty/zero_active
        empty_scene = self._scene(CERTIFIED, cert_hi=(1, 1, 1),
                                  coords=np.zeros((0, 3), dtype=np.int64),
                                  values=np.zeros((0, 1)))
        res_empty = tc.plan_query(empty_scene, (0, 0, 0), (1, 1, 1),
                                  revision=1, weights=self.W)
        cell = res_empty.get((0, 0, 0, 0))
        self.assertEqual(cell.status, CELL_CERTIFIED)
        self.assertEqual(cell.value_kind, VALUE_CONFIRMED_EMPTY)
        np.testing.assert_allclose(cell.value, [0.0])


class CorrectionImpactSampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = load_capture()
        cls.impact = cls.sc.impact_rev5()

    def test_unchanged_a_domain_remains_usable(self):
        # rev5 撤销 B 后，A 侧 20 个已查清坐标仍可用，且与 rev2 完全一致
        q2 = self.sc.query_revision(2)
        q5 = self.sc.query_revision(5)
        self.assertEqual(len(q2.usable_coords()), 20)
        self.assertEqual(len(q5.usable_coords()), 20)
        self.assertEqual(set(q2.usable_coords()), set(q5.usable_coords()))
        # 影响报告必须指出 14 个两端均可用的坐标（重叠回退到 A 后仍查清的集合）
        self.assertEqual(len(self.impact.still_usable), 14)
        self.assertTrue(set(self.impact.still_usable) <= set(q5.usable_coords()))

    def test_b_only_certified_rim_becomes_unknown(self):
        lost = [tuple(c[1:]) for c in self.impact.lost_usable]
        self.assertEqual(lost, [(0, -1, 4), (0, 0, 2), (0, 1, 4), (0, 2, 2)])
        q5 = self.sc.query_revision(5)
        for c in self.impact.lost_usable:
            self.assertEqual(q5.get(c).status, CELL_UNKNOWN)

    def test_impact_lists_routing_and_invalidation(self):
        self.assertTrue(self.impact.routing_changed)
        # B 被撤销：旧 B 活跃体素映射出的输出坐标进入失效清单
        self.assertTrue(self.impact.invalidated_voxel_coords)
        self.assertTrue(self.impact.affected_coords)
        self.assertTrue(any("继续使用" in n for n in self.impact.notes))

    def test_revision_of_block_creates_new_version_not_mixed(self):
        # 独立小场景：B 从 r1 修订到 r2；旧配对引用必须继续指向 r1
        g = GridGeometry((1, 1, 1), (0, 0, 0), (1, 1, 1), [(0, 0, 0)],
                         geometry_id="id")
        ct = CalibrationTable({g.geometry_id: g}, default_id=g.geometry_id)
        scene = VersionedScene(geometry=g, calibrations=ct)
        scene.publish_block(VoxelBlock(
            source="B", revision=1, batch=0, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0]]), values=np.array([[1.0, 0.0]]),
            priority=1, calib_id="id", box_hi=(1, 1, 1)))
        w = np.eye(2, dtype=np.float64).reshape(1, 2, 2)
        cot = np.array([[1.0, 1.0]])
        p_old = scene.freeze_pairing("old", as_of=1)
        g_old = p_old.backward([(0, 0, 0, 0)], cot, w)
        self.assertIn(("B", 1), g_old.voxel_grads)

        # 下一批更正：B 修订为 r2（坐标集合与特征都变了）
        scene.publish_block(VoxelBlock(
            source="B", revision=2, batch=0, origin=(0, 0, 0),
            coords=np.array([[0, 0, 0], [0, 0, 1]]),
            values=np.array([[0.0, 1.0], [1.0, 0.0]]),
            priority=2, calib_id="id", box_hi=(1, 1, 2)))
        p_new = scene.snapshot(2).build_pairing(ref_id="new")
        self.assertTrue(any(e.block_revision == 2 for e in p_new.edges))
        self.assertFalse(any(e.block_revision == 1 for e in p_new.edges))
        self.assertNotEqual(p_old.fingerprint, p_new.fingerprint)

        # 旧配对反传的梯度键仍是 ("B", 1)，数值与更正前一致
        g_old_again = p_old.backward([(0, 0, 0, 0)], cot, w)
        self.assertIn(("B", 1), g_old_again.voxel_grads)
        self.assertNotIn(("B", 2), g_old_again.voxel_grads)
        np.testing.assert_array_equal(g_old_again.weight_grad, g_old.weight_grad)
        np.testing.assert_array_equal(g_old_again.voxel_grads[("B", 1)],
                                      g_old.voxel_grads[("B", 1)])


class SparseMemoryAndIdentityTest(unittest.TestCase):
    def test_far_negative_origin_no_dense_scene(self):
        g = sample_geometry()
        # 原点很远、局部只有一个点：任何实现都不得按原点分配稠密体
        block = VoxelBlock(
            source="FAR", revision=1, batch=0, origin=(-100000, -100000, -100000),
            coords=np.array([[0, 0, 0]], dtype=np.int64),
            values=np.array([[1.0, 2.0]]), priority=0,
            calib_id=g.geometry_id)
        scene = VersionedScene(geometry=g)
        scene.publish_block(block)
        out = tc.sparse_transposed_conv([block], g,
                                       np.zeros((3, 2, 3), dtype=np.float64))
        # 权重为零 -> 输出值全零但坐标身份存在
        self.assertEqual(len(out.coords), 3)  # 单 voxel × 3 taps
        self.assertTrue(all(c[0] == 0 for c in out.coords))
        # 全局身份由绝对坐标算出，而非局部行号/下标
        edge_q = g.map_coord((-100000, -100000, -100000), 0)
        self.assertIn((0, *edge_q), out.coords)
        # 小请求盒规划不触发大盒枚举
        res = tc.plan_query(scene, (-100001, -100001, -100001),
                             (-99999, -99999, -99999), revision=1,
                             weights=np.zeros((3, 2, 3)))
        self.assertEqual(len(res.cells), 2 * 2 * 2)

    def test_forward_matches_bruteforce_reference(self):
        rng = np.random.default_rng(0)
        g = sample_geometry()
        blocks = [
            VoxelBlock("A", 1, 0, (0, 0, -1),
                       np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0]]),
                       rng.normal(size=(4, 2)), priority=2),
            VoxelBlock("B", 2, 0, (0, 0, 0),
                       np.array([[0, 0, 0], [0, 1, 0], [1, 0, 1]]),
                       rng.normal(size=(3, 2)), priority=3),
        ]
        w = rng.normal(size=(3, 2, 3))
        scene = VersionedScene(geometry=g)
        for b in blocks:
            scene.publish_block(b)
        # 不登记证书：只验证前向数值与朴素字典累加一致（归属默认 B 胜重叠）
        p = scene.snapshot(2).build_pairing()
        out = p.forward(w)
        brute: dict[tuple, np.ndarray] = {}
        for e in p.participating_edges:
            b = p.block_versions[(e.source, e.block_revision)]
            brute.setdefault(e.key, np.zeros(3))
            brute[e.key] += b.values[e.row] @ w[e.tap]
        self.assertEqual(out.coords, sorted(brute))
        for i, k in enumerate(out.coords):
            np.testing.assert_allclose(out.values[i], brute[k], rtol=1e-12)


class DepthHeadFacadeTest(unittest.TestCase):
    """可接入深度头的统一门面：pair -> forward/backward -> plan。"""

    def test_head_end_to_end(self):
        sc = load_capture()
        head = tc.SparseTransposedDepthHead(sc.geometry, sc.weights)
        pairing = head.pair(sc.scene, ref_id="head-ref", as_of=4, freeze=True)
        out = head.forward(pairing)
        self.assertEqual(len(out.coords), 14)
        self.assertEqual(out.values.shape, (14, 3))
        bundle = head.backward(pairing, sc.sparse_grads, sc.cotangent)
        self.assertEqual(len(bundle.routed), 3)
        self.assertEqual(len(bundle.unrouted), 1)
        result = head.plan(sc.scene.snapshot(5), sc.query_lo, sc.query_hi)
        self.assertEqual(len(result.usable_coords()), 20)
        # 优化器视角的键全部带版本
        inputs = bundle.optimizer_inputs()
        self.assertIn("w", inputs)
        self.assertIn("voxel::A::r2", inputs)
        self.assertIn("voxel::B::r3", inputs)


class AliasEntryTest(unittest.TestCase):
    def test_alias_modules_share_implementation(self):
        for name in ["transconv", "depth_head", "sparse_transconv", "depthconv",
                     "voxel_transconv", "conv", "transpose_conv", "sparse_conv",
                     "depthhead", "depthhead.geometry"]:
            mod = importlib.import_module(name)
            self.assertTrue(hasattr(mod, "GridGeometry"), name)
        import transconv
        import depth_head
        import depthhead
        import conv
        self.assertIs(depth_head.GridGeometry, transconv.GridGeometry)
        self.assertIs(depthhead.SparseTransposedDepthHead,
                      transconv.SparseTransposedDepthHead)
        self.assertIs(conv.SparseTransposedConv, transconv.SparseTransposedConv)


if __name__ == "__main__":
    unittest.main()
