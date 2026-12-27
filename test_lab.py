import unittest
from unittest.mock import patch

import numpy as np

import lab
from adapters import placement, Unverified


class Tests(unittest.TestCase):
    def test_reference_and_seed(self):
        x, w, ref = lab.workload((2, 3, 4), 120)
        np.testing.assert_array_equal(x, lab.workload((2, 3, 4), 120)[0])
        self.assertEqual(ref.dtype, np.float64)
        self.assertEqual(ref.shape, (2, 4))
        self.assertTrue(lab.check(x @ w, ref)["passed"])

    def test_reject_bad_outputs(self):
        ref = np.ones((2, 2))
        for y in (ref, np.ones(2, np.float32), np.zeros_like(ref, dtype=np.float32),
                  np.full_like(ref, np.nan, dtype=np.float32)):
            self.assertFalse(lab.check(y, ref)["passed"])

    def test_node_evidence(self):
        event = dict(cat="Node", name="projection_kernel_time",
                     args=dict(op_name="MatMul", provider="CUDAExecutionProvider"))
        self.assertEqual(placement([event])["device"], "cuda")
        for events in ([], [event, event], [dict(event, args={"op_name": "Memcpy"})]):
            with self.assertRaises(Unverified):
                placement(events)

    def test_fallback_never_timed(self):
        data = lab.workload((2, 3, 4), 120)
        with patch.dict(lab.BACKENDS, fake=unittest.mock.Mock()) as backends:
            instance = backends["fake"].return_value
            instance.verify.return_value = (data[2].astype(np.float32), {"device": "cpu"})
            result = lab.experiment("fake", "cuda", data, 10)
            self.assertEqual(result["status"], "cpu_fallback")
            instance.run.assert_not_called()

    def test_timing_excludes_warmup(self):
        run = unittest.mock.Mock()
        timing = lab.benchmark(run, 3)
        self.assertEqual(run.call_count, 8)
        self.assertEqual(len(timing["samples"]), 3)

    def test_no_numpy(self):
        result = lab.experiment("torch", "cpu", None, 1)
        self.assertEqual(result["status"], "missing_dependency")
        self.assertEqual(result["module"], "numpy")

    def test_mismatch_does_not_produce_timings(self):
        data = lab.workload((2, 3, 4), 120)
        with patch.dict(lab.BACKENDS, fake=unittest.mock.Mock()) as backends:
            instance = backends["fake"].return_value
            instance.verify.return_value = (np.zeros((2, 4), np.float32), {"device": "cuda"})
            result = lab.experiment("fake", "cuda", data, 10)
            self.assertEqual(result["status"], "incorrect")
            instance.run.assert_not_called()

    def test_profile_cpu_provider(self):
        event = dict(cat="Node", name="projection_kernel_time",
                     args=dict(op_name="MatMul", provider="CPUExecutionProvider"))
        self.assertEqual(placement([event])["device"], "cpu")
