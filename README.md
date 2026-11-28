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
