"""Export the Apache-2.0 NeDO checkpoint for the browser (web/public/nedo-weights.bin + .json).

Also writes a small reference test vector (web/scripts/nedo-reference.json) produced by the
*upstream* LearnedOptimizer.forward on CPU, so the TypeScript/WGSL ports can be checked against it.
Runs on CPU only (no CUDA / Warp needed): the network module is loaded in isolation.
"""
import importlib.util, json, math, sys, types
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

# Load nedo.state and nedo.nn.network without executing nedo/__init__.py (which imports Warp/CUDA code).
for pkg in ("nedo", "nedo.nn"):
    m = types.ModuleType(pkg); m.__path__ = [str(ROOT / pkg.replace(".", "/"))]; sys.modules[pkg] = m
state = load("nedo.state", ROOT / "nedo/state.py")
network = load("nedo.nn.network", ROOT / "nedo/nn/network.py")

ckpt = torch.load(ROOT / "checkpoints/2026-12-05.pt", map_location="cpu", weights_only=True)
cfg = ckpt["config"]["network"]
net = network.LearnedOptimizer(width=cfg.get("width", 96), depth=cfg.get("depth", 1),
                               initial_scale=cfg.get("initial_scale", 1e-4))
net.load_state_dict(ckpt["network"]); net.eval()
assert net.width == 96 and net.depth == 1, "web port assumes width 96, depth 1"

out = ROOT / "web/public"; out.mkdir(parents=True, exist_ok=True)
blobs, manifest, offset = [], [], 0
for name, tensor in net.state_dict().items():
    flat = tensor.detach().float().contiguous().flatten()
    manifest.append({"name": name, "shape": list(tensor.shape), "offset": offset, "size": flat.numel()})
    blobs.append(flat); offset += flat.numel()
torch.cat(blobs).numpy().astype("<f4").tofile(out / "nedo-weights.bin")
(out / "nedo-weights.json").write_text(json.dumps({
    "source": "checkpoints/2026-12-05.pt (NeDO, Apache-2.0, Zhou et al.)",
    "config": cfg, "parameters": offset, "tensors": manifest}, indent=1))
print("exported", offset, "parameters")

# ---- reference vector from the upstream forward pass ----
torch.manual_seed(7)
n = 5; V = n * n
edges = []
for i in range(n):
    for j in range(n):
        v = i * n + j
        if j + 1 < n: edges.append((v, v + 1))
        if i + 1 < n: edges.append((v, v + n))
        if i + 1 < n and j + 1 < n: edges.append((v, v + n + 1))
e = torch.tensor(edges).T
loops = torch.arange(V).expand(2, -1)
graph = network.MeshGraph.build(torch.cat((e, e.flip(0), loops), dim=1), V)
gradient = torch.randn(1, V, 3) * 3.0
history = state.History(torch.randn(1, V, 3) * 2.0, torch.randn(1, V, 3) * 1e-3,
                        torch.full((1, 1, 3), math.log(1e-3)) + torch.randn(1, 1, 3) * 0.3)
pinned = torch.zeros(V, dtype=torch.bool); pinned[0] = True; pinned[4] = True
with torch.no_grad():
    update, new_hist = net(gradient=gradient, history=history, pinned=pinned, graph=graph)
ref = {"vertices": V, "edges": edges, "pinned": pinned.int().tolist(),
       "gradient": gradient[0].tolist(), "last_gradient": history.last_gradient[0].tolist(),
       "last_update": history.last_update[0].tolist(), "log_scale": history.log_scale.flatten().tolist(),
       "update": update[0].tolist(), "new_log_scale": new_hist.log_scale.flatten().tolist()}
(ROOT / "web/scripts/nedo-reference.json").write_text(json.dumps(ref))
print("reference written; |update| max", update.abs().max().item())
