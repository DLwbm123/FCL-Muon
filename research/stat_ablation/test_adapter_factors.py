from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from fcl.adapter_factors import install_factors, save_factors
from fcl.model import QVAdapter


class FactorArchiveTests(unittest.TestCase):
    def test_original_fp32_order_and_resume(self):
        adapter = QVAdapter(nn.Linear(4,12),rank=2)
        restored = QVAdapter(nn.Linear(4,12),rank=2)
        restored.load_state_dict(adapter.state_dict())
        model = SimpleNamespace(adapters={0:adapter})
        copy = SimpleNamespace(adapters={0:restored})
        with TemporaryDirectory() as tmp, torch.no_grad():
            out = Path(tmp)
            for task in range(3):
                adapter.start(torch.randn_like(adapter.A))
                adapter.Bq.copy_(torch.randn_like(adapter.Bq))
                adapter.Bv.copy_(torch.randn_like(adapter.Bv))
                save_factors(out,task,model)
                save_factors(out,task,model)
                install_factors(copy,torch.load(out/f"factors_{task+1:02d}.pt",weights_only=True),task+1)
                adapter.merge()
                restored.merge()
                self.assertTrue(torch.equal(adapter.base.weight,restored.base.weight))
            self.assertEqual(len(list(out.iterdir())),3)
