"""Hand-written reference kernels: numerically faithful to the PyTorch op AND
verifiable by the checker.

These cover ops that inductor lowers to a vendor library (cuBLAS/cuDNN), leaving
no Triton kernel to capture -- chiefly convolution. Each case asserts two things:
(1) the reference matches torch.nn.functional exactly on GPU (it is a faithful
stand-in for the PyTorch op), and (2) the checker proves it self-equivalent (the
checker can soundly simulate it). Requires torch+triton.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
import torch.nn.functional as Fn

from volta_mini.checker import check
from volta_mini.reference_kernels import conv2d_config, conv2d_launch, conv2d_ptx

# (label, shape kwargs) spanning stride / padding / dilation / groups / bias.
CONV_CASES = [
    ("plain",        dict(N=1, C=2, H=6, W=6, OC=3, KH=3, KW=3)),
    ("strided",      dict(N=1, C=2, H=7, W=7, OC=2, KH=3, KW=3, SH=2, SW=2)),
    ("padded",       dict(N=1, C=2, H=5, W=5, OC=2, KH=3, KW=3, PH=1, PW=1)),
    ("dilated",      dict(N=1, C=2, H=7, W=7, OC=2, KH=3, KW=3, DH=2, DW=2)),
    ("grouped",      dict(N=1, C=4, H=6, W=6, OC=4, KH=3, KW=3, groups=2)),
    ("pad+bias",     dict(N=2, C=2, H=6, W=6, OC=3, KH=3, KW=3, PH=1, PW=1, has_bias=True)),
    ("pad+dil+grp",  dict(N=1, C=4, H=7, W=7, OC=4, KH=3, KW=3, PH=2, PW=2,
                          groups=2, DH=2, DW=2)),
]


@pytest.mark.parametrize("label,cf", CONV_CASES, ids=[c[0] for c in CONV_CASES])
def test_conv2d_reference_matches_pytorch_and_verifies(label, cf):
    if not torch.cuda.is_available():
        pytest.skip("conv2d reference runs on GPU")
    hb = cf.get("has_bias", False)
    g = cf.get("groups", 1)
    N, C, H, W, OC, KH, KW = (cf["N"], cf["C"], cf["H"], cf["W"], cf["OC"],
                              cf["KH"], cf["KW"])
    torch.manual_seed(0)
    x = torch.randn(N, C, H, W, device="cuda")
    w = torch.randn(OC, C // g, KH, KW, device="cuda")
    b = torch.randn(OC, device="cuda") if hb else None
    ref = Fn.conv2d(x, w, b, stride=(cf.get("SH", 1), cf.get("SW", 1)),
                    padding=(cf.get("PH", 0), cf.get("PW", 0)),
                    dilation=(cf.get("DH", 1), cf.get("DW", 1)), groups=g)
    got = conv2d_launch(x, w, b, **cf)
    assert torch.allclose(got, ref, atol=1e-4), f"{label}: numeric mismatch vs F.conv2d"

    ptx, _, _ = conv2d_ptx(**cf)
    res = check(ptx, ptx, conv2d_config(**cf))
    assert bool(res), f"{label}: checker could not verify ({res.reason})"
