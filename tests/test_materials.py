"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(events["blocks"][0][2][-1] < 0)
        self.assertTrue(tensors["w"].shape[0] == len(events["kernel_offsets"]))
        self.assertTrue((tensors["vals_a"] == 0).all(axis=1).any())
        self.assertTrue(events["coverage"][-1][-1] == "retracted")
