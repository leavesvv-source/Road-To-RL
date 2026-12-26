"""Two-GPU regression. Run with python -m stage8_v24.test_pipeline."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from stage8_v24.test_v24_train import T, files, gap, off, run


class PipelineTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "two CUDA devices required")
    def test_checkpoint_during_prefetch(self):
        # Check that the saved environment belongs to the completed horizon,
        # even if the next horizon is already using the shared-memory slots.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files(root)
            common = ["--device", "cuda:0", "--critic-device", "cuda:1",
                      "--split", "cuda:1", "--save-every", "1"]
            pipelined = [*common, "--pipeline"]
            run(root, "whole", 3, 2, 4, *pipelined)
            logs = [json.loads(s) for s in (root/"whole/train.jsonl").read_text().splitlines()]
            self.assertEqual([r["prefetched_next"] for r in logs], [1, 1, 0])
            first = sorted((root/"whole").glob("resume_*.pt"))[0]
            run(root, "resume", 3, 2, 4, *pipelined, "--resume", str(first))
            run(root, "serial", 3, 2, 4, *common)

            def load(name):
                return torch.load(T.latest_resume(root/name), weights_only=False, map_location="cpu")

            a = load("whole")
            for name in ("resume", "serial"):
                b = load(name)
                self.assertEqual([e["hash"] for e in a["envs"]], [e["hash"] for e in b["envs"]])
                self.assertEqual(a["counters"]["shop_steps"], b["counters"]["shop_steps"])
                # GPU reductions are not bitwise deterministic. Compare the
                # distance between policies relative to the total update.
                self.assertLess(off(root, a, b), .02)
                self.assertLess(gap(a["critic_state"], b["critic_state"]), 1e-4)


if __name__ == "__main__":
    unittest.main()
