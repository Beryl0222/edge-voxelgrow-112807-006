# 活跃体素转置卷积的可见域与增量交接

坐标为 batch、z、y、x，体素绝对坐标等于砖块原点加局部坐标。transposed 的目标坐标定义为 stride 乘输入坐标减 pad 加 dilation 乘核偏移。输出在细栅格盒 query_lo/hi 之间，右端不含。coverage start/end 是粗栅格半开盒，certified、unknown、retracted 为三种证书状态。砖块重叠的所有者按 revision 后按 source_priority 比较，已撤销的砖块不参与。一个观察只有存储的稀疏坐标才是活跃，值全零仍有伴随身份。证书覆盖缺坐标表示已观察空。  sparse_grads 各项为输出 z、y、x 与 cotangent 的行号。已知活跃坐标能由块给出，未覆盖坐标的空不能由相邻非空砖块推断。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。

## 活跃体素转置卷积接口（`transconv.py`）

`transconv.py` 是只依赖 NumPy 的稀疏转置卷积 + 版本化训练配对 + 证书可见域/增量交接实现，
与 `materials.py` 的离线协议完全同构；`depth_head.py`、`sparse_transconv.py`、`depthconv.py`、
`voxel_transconv.py` 与 `depthhead/` 包是同一实现的兼容入口。

```sh
python3 -m transconv            # 跑通样本全链路并做黄金核对（打印路由/梯度/规划/影响）
python3 -m transconv --check    # 只做样本黄金核对，全部通过退出码 0
python3 -m transconv --json     # 输出完整结构化报告
python3 -m unittest discover -s tests -v
```

核心约定（与上方协议段一致）：

- **同一套几何**：`GridGeometry(strides, padding, dilation, kernel_offsets, output_offset)`
  同时服务前向、配对、规划与反传；全局输出坐标恒为
  `q = stride*(origin+local) - padding + dilation*kernel_offset + output_offset`，
  负原点安全，绝不使用局部行下标推导全局身份。
- **三类输入**：`VoxelBlock(source, revision, batch, origin, coords(N,3), values(N,C),
  priority, calib_id, box_hi)`（全零值行仍保留身份）、`Certificate(source, revision, lo, hi,
  status)`（粗栅格半开盒，`certified/unknown/retracted`）、`CalibrationTable`（几何版本）。
- **版本化场景** `VersionedScene`：块按 revision 追加历史，`revoke_block` 记撤销，证书按
  revision 最新覆盖；`scene.snapshot(R)` 得到不可变视图。重叠归属只在同批次活跃块之间按
  `(revision, source_priority, source)` 取所有者，已撤销块不参与；几何契约不一致的重叠
  单独标记为 `geometry_incompatible`，不做静默合并。
- **训练配对**：`scene.freeze_pairing(ref_id, as_of=R)` 冻结当时的候选边/参与边与几何指纹；
  `Pairing.forward(w)` 给出按逻辑坐标排序的稀疏输出；`Pairing.backward(sparse_grads,
  cotangent, w)` 只沿冻结的参与边路由，返回 `GradientBundle(weight_grad,
  voxel_grads{("A",2): ...}, routed, unrouted)`。样本中 `sparse_grads` 的第四个坐标
  `(0,3,4)` 不在 ref4 配对内，记为 unrouted，不产生任何梯度；A 的两条重叠归属失败行梯度
  恒为零。同名坐标的不同版本以 `(source, revision, row, tap)` 身份区分，优化器不会拿到混版张量。
- **规划查询**：`plan_query(scene/snapshot, lo, hi, batch=0, weights=w)` 对请求细栅格盒
  逐坐标判定。每个输出坐标枚举所有逆映射来路，只有全部粗格都被 `certified` 证书覆盖才
  `usable=True`；响应三态可区分：
  `geometry_incompatible`（几何换版、重叠归属不可合并）、`unknown`（缺证/unknown/retracted/
  超出块支撑=覆盖不足）、`certified`（值性质再分 `nonzero` / `zero_active`（活跃边求和为零，
  含全零存储行）/ `confirmed_empty`（certified 盒内缺坐标=已观察空，给出真正的零））。
  未知坐标即使带活跃临时值也 `usable=False`。
- **更正影响**：`scene.correction_impact(base_rev, new_rev, lo, hi, weights=w)` 返回
  `ImpactReport`：`lost_usable / gained_usable / still_usable`、状态与值变化、配对路由变化、
  失效旧体素坐标与受影响坐标集合。样本 rev4→rev5（B 证书 retracted 并撤销砖块）后，
  A 侧 20 个已查清坐标保持可用（其中 14 个在两版均可用），仅 4 个 B 证书投影的边缘零域
  重新变未知——无需重建全场景。
- **内存**：全程稀疏坐标字典/列表，不分配全场景稠密体；枚举只发生在调用方请求的局部盒与
  块级证书盒内。

样本黄金数值与上述行为由 `tests/test_transconv.py`（23 个用例，含协议样本、归属反传、
三态规划、版本冻结、更正影响、负原点与别名入口）锁定；`transconv.golden_check()` 可在
任意环境复算这些断言。

