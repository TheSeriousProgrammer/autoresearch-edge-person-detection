import argparse
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from benchmark.cpu_worker import load_cpu_inference


class CPUWorkerTests(unittest.TestCase):
    def test_uses_cpu_interpreter_and_preserves_binary_contract(self):
        args = argparse.Namespace(model="test.tflite", input_size=4, output_size=2, threads=2)
        model = MagicMock()
        model.get_input_details.return_value = [
            {"index": 0, "dtype": np.uint8, "shape": [1, 4, 4, 3]}
        ]
        model.get_output_details.return_value = [
            {"index": 1, "dtype": np.uint8, "shape": [1, 2, 2, 1]}
        ]
        model.get_signature_list.return_value = {
            "serving_default": {"inputs": ["image"], "outputs": ["mask"]}
        }
        model.get_tensor.return_value = np.array([0, 1, 1, 0], np.uint8).reshape(1, 2, 2, 1)
        with patch("benchmark.cpu_worker.Interpreter", return_value=model) as interpreter:
            signature, infer = load_cpu_inference(args)
            interpreter.assert_called_once_with(model_path="test.tflite", num_threads=2)
            self.assertEqual(signature, "serving_default")
            result, latency = infer(np.zeros((1, 4, 4, 3), np.uint8))
            self.assertEqual(result.shape, (2, 2))
            self.assertGreaterEqual(latency, 0)
            model.invoke.assert_called_once()
            model.get_tensor.return_value = np.full((1, 2, 2, 1), 255, np.uint8)
            with self.assertRaisesRegex(ValueError, "nonbinary"):
                infer(np.zeros((1, 4, 4, 3), np.uint8))
