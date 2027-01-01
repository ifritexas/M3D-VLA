import torch
from bridgevla.inputs import _preprocess_inputs
from bridgevla.mvt.raft_utils import ConvexUpSample
from bridgevla.utils.ee_trace import _filter_projected_points, _trace_polyline_length
from bridgevla.utils.trace_memory import filter_trace_memory_cache
from m3d_vla import configure


def test_core():
    configure()
    torch.set_num_threads(2)
    rgb = torch.full((1, 3, 8, 8), 255.)
    xyz = torch.rand_like(rgb)
    for data in ({"cam": {"rgb": rgb, "pcd": xyz}},
                 {"cam_rgb": rgb[:, None], "cam_point_cloud": xyz[:, None]}):
        obs, pc = _preprocess_inputs(data, ["cam"])
        assert torch.equal(pc[0], xyz) and obs[0][0].eq(1).all()
    for arms in (1, 2):
        head = ConvexUpSample(8, arms, 14)
        x = torch.randn(3, 8, 16, 16, requires_grad=True)
        logits = head(x)
        assert logits.shape == (3, arms, 224, 224)
        logits.square().mean().backward()
        assert x.grad.isfinite().all()
    points = torch.tensor([[10., 10.], [10., 19.5], [10., 10.]])
    assert _trace_polyline_length(_filter_projected_points(points, 224, 1.)) == 19.
    state = torch.randn(4, 256)
    assert torch.equal(filter_trace_memory_cache({"state": state}, "recurrent")["state"], state)


if __name__ == "__main__":
    test_core()
