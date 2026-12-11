import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from elephas.cli import main


class DoctorTest(unittest.TestCase):
    def test_inventory_needs_no_notebook_or_torch(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "untouched.sqlite"
            with (
                patch("elephas.doctor.driver_inventory", return_value=[]),
                redirect_stdout(StringIO()) as stream,
            ):
                main(["--db", str(db), "doctor", "--json"])
            self.assertEqual(json.loads(stream.getvalue())["kernel"], "untested")
            self.assertFalse(db.exists())


@unittest.skipUnless(
    os.getenv("ELEPHAS_TEST_NVFP4") == "1", "requires a Blackwell GPU and Triton"
)
class PackerTest(unittest.TestCase):
    def test_reference_codes_and_scales(self):
        import torch

        from elephas.gpu.nvfp4_ops import pack_torch, swizzle
        from elephas.gpu.pack_triton import pack_activation

        gen = torch.Generator(device="cuda").manual_seed(47)
        # Cover ties, signs, an all-zero group, a partial 512-wide tile and padded rows.
        midpoint = torch.tensor(
            [
                0,
                0.25,
                0.75,
                1.25,
                1.75,
                2.5,
                3.5,
                5,
                -0.25,
                -0.75,
                -1.25,
                -1.75,
                -2.5,
                -3.5,
                -5,
                6,
            ],
            device="cuda",
        )
        for rows, width in [(1, 64), (17, 192), (129, 1024)]:
            x = torch.randn(rows, width, device="cuda", generator=gen).to(
                torch.bfloat16
            )
            x[:, :16] = midpoint
            x[:, 16:32] = 0
            for factor in [1.0, 29.5]:
                scale = torch.tensor([factor], device="cuda")
                ref, ref_scales = pack_activation(x, scale)
                out, out_scales = pack_torch(x, scale)
                torch.testing.assert_close(
                    out.view(torch.uint8)[:rows],
                    ref.view(torch.uint8)[:rows],
                    rtol=0,
                    atol=0,
                )
                valid = swizzle(
                    torch.ones(rows, width // 16, device="cuda", dtype=torch.uint8)
                ).bool()
                torch.testing.assert_close(
                    out_scales.view(torch.uint8)[valid],
                    ref_scales.view(torch.uint8)[valid],
                    rtol=0,
                    atol=0,
                )

    def test_mxfp8_codes_and_scales(self):
        import torch

        from elephas.gpu.nvfp4_ops import pack_mxfp8_torch, swizzle_u8
        from elephas.gpu.pack_triton import pack_mxfp8_activation

        gen = torch.Generator(device="cuda").manual_seed(91)
        for rows, width in [(1, 128), (17, 256), (129, 1024)]:
            x = torch.randn(rows, width, device="cuda", generator=gen).to(
                torch.bfloat16
            )
            x[:, :32] = 0
            ref, ref_scales = pack_mxfp8_activation(x)
            out, out_scales = pack_mxfp8_torch(x)
            torch.testing.assert_close(
                out.view(torch.uint8)[:rows],
                ref.view(torch.uint8)[:rows],
                rtol=0,
                atol=0,
            )
            valid = swizzle_u8(
                torch.ones(rows, width // 32, device="cuda", dtype=torch.uint8)
            ).bool()
            torch.testing.assert_close(
                out_scales[valid],
                ref_scales[valid],
                rtol=0,
                atol=0,
            )
