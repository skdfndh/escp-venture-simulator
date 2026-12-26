"""离线检查两条编码路径的分段、顺序和缓存，不下载模型。"""
from collections import OrderedDict
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from transformers import AutoTokenizer, BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[1] / "model-runtime" / "research"
sys.path.insert(0, str(ROOT / "enterprise_path_sequence"))
sys.path.insert(0, str(ROOT / "enterprise_path_finance_knowledge"))
from finance_text import FinancialTextEncoder, LOCAL_MODEL
from semantic import TextEncoder


class EncoderTests(unittest.TestCase):
    def test_windows_and_order(self):
        tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL, local_files_only=True)
        # 使用小型随机模型核对接口和分段，不依赖生产权重。
        model = BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=8,
                          num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)).eval()
        text = "投资机构完成新一轮融资，新增供应商。" * 3
        expected = tokenizer.encode(text, add_special_tokens=False)
        for cls in (FinancialTextEncoder, TextEncoder):
            with self.subTest(encoder=cls.__name__):
                encoder = cls.__new__(cls)
                encoder.model, encoder.tokenizer = model, tokenizer
                encoder.dimension, encoder.window = 8, 12
                encoder.cache, encoder.cache_size = OrderedDict(), 32
                encoder.device = torch.device("cpu")
                seen = []

                def capture(_, args, kwargs):
                    for ids, mask in zip(kwargs["input_ids"], kwargs["attention_mask"]):
                        seen.append(ids[mask.bool()].tolist()[1:-1])

                hook = model.register_forward_pre_hook(capture, with_kwargs=True)
                try:
                    single = encoder.encode([text], batch_size=2)
                finally:
                    hook.remove()
                chunks = [expected[i:i+10] for i in range(0, len(expected), 10)]
                self.assertGreater(len(chunks), 1)
                self.assertEqual(seen, sorted(chunks, key=len))
                batch = encoder.encode(["融资", text, "", text], batch_size=2)
                self.assertEqual(batch.shape, (4, 8))
                np.testing.assert_allclose(batch[[1, 3]], np.repeat(single, 2, axis=0), atol=1e-5)
                np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-5)
                self.assertEqual(encoder.encode([]).shape, (0, 8))
