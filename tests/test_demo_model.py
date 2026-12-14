import numpy as np
import pytest

torch = pytest.importorskip("torch")

from defectsvc import HEIGHT, WIDTH  # noqa: E402
from defectsvc.demo_model import TinyNet, export  # noqa: E402
from defectsvc.engine import Engine  # noqa: E402
from defectsvc.synth import make_sample  # noqa: E402


def test_onnx_export_matches_pytorch_and_manifest_loads(tmp_path):
    torch.manual_seed(0)
    net = TinyNet().eval()
    d = export(net, tmp_path / "demo" / "1", "demo", "1")
    imgs = np.stack([make_sample(s)[0] for s in range(3)]).astype(np.float32) / 255.0
    with torch.no_grad():
        seg_t, cls_t = net(torch.from_numpy(imgs).unsqueeze(1))
    seg_o, cls_o = Engine(d).probabilities(imgs)
    assert seg_o.shape == (3, 4, HEIGHT, WIDTH)
    assert np.abs(seg_o - seg_t.numpy()).max() < 1e-4
    assert np.abs(cls_o - cls_t.numpy()).max() < 1e-4
