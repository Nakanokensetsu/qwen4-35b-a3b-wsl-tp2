"""fuse_ba の単体試験: 実物の重み(層0)で in_proj_qkvz / in_proj_ba を作り、つなげた版とつなげない版の出力を比べる。GPU1で小さく。"""
import json, os, sys, types
import torch
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen4_s_plugin"))
from qwen4_s import fuse_ba

ROOT = os.environ.get("MODEL_DIR", "models/Qwen4-35B-A3B-hybrid-vllm-tp2")
torch.cuda.set_device(0)
ctx = set_current_vllm_config(VllmConfig()); ctx.__enter__()
init_distributed_environment(1, 0, "tcp://127.0.0.1:29598", 0, "nccl"); initialize_model_parallel(1, 1)
q = json.load(open(f"{ROOT}/config.json"))["quantization_config"]
q = {k: v for k, v in q.items() if k != "qwen4_s_package"}; q["quant_method"] = "compressed-tensors"; q["ignore"] = []
ct = CompressedTensorsConfig.from_config(q)
idx = json.load(open(f"{ROOT}/model.safetensors.index.json"))["weight_map"]
pre = "model.language_model.layers.0.linear_attn."
def get(k):
    with safe_open(f"{ROOT}/{idx[k]}", "pt") as f: return f.get_tensor(k)
def shape(n): return get(pre + n + ".weight_shape").tolist()
sq, sz, sb, sa = shape("in_proj_qkv"), shape("in_proj_z"), shape("in_proj_b"), shape("in_proj_a")
K = sq[1]
def build(parts, prefix):
    with set_current_vllm_config(VllmConfig()):
        lay = MergedColumnParallelLinear(K, [p[0] for _, p in parts], bias=False, params_dtype=torch.bfloat16,
                                         quant_config=ct, prefix=prefix, return_bias=True).cuda()
    for sid, (name, _) in enumerate(parts):
        for suf in ("weight_packed", "weight_scale", "weight_shape"):
            p = getattr(lay, suf); p.weight_loader(p, get(pre + f"{name}.{suf}").cuda(), sid)
    return lay
def pair():
    return (build([("in_proj_qkv", sq), ("in_proj_z", sz)], pre + "in_proj_qkvz"),
            build([("in_proj_b", sb), ("in_proj_a", sa)], pre + "in_proj_ba"))
ref_q, ref_b = pair()
free0, total0 = torch.cuda.mem_get_info()
print(f"  start: nontorch={(total0-free0-torch.cuda.memory_reserved())/2**20:.0f}MiB")
for l in (ref_q, ref_b): l.quant_method.process_weights_after_loading(l)
free0, total0 = torch.cuda.mem_get_info()
print(f"  after separate process: nontorch={(total0-free0-torch.cuda.memory_reserved())/2**20:.0f}MiB")
fq, fb = pair()
gdn = types.SimpleNamespace(in_proj_qkvz=fq, in_proj_ba=fb, _ba_stream=None)
class G(torch.nn.Module): pass
g = G(); g.in_proj_qkvz, g.in_proj_ba, g._ba_stream = fq, fb, None
print("fused:", fuse_ba._fuse(g), "nq", g.in_proj_qkvz.nq, "N", g.in_proj_qkvz.inner.output_size_per_partition)
def nt(tag):
    free, total = torch.cuda.mem_get_info(); torch.cuda.synchronize()
    print(f"  {tag}: used={(total-free)/2**20:.0f}MiB reserved={torch.cuda.memory_reserved()/2**20:.0f}MiB nontorch={(total-free-torch.cuda.memory_reserved())/2**20:.0f}MiB")
nt("before fused process")
for m in (g.in_proj_qkvz.inner, g.in_proj_ba.original):
    m.quant_method.process_weights_after_loading(m)
nt("after fused process")
torch.manual_seed(0)
for M in (1, 4, 24, 512):
    x = (torch.randn(M, K, device="cuda") * 0.5).bfloat16()
    a, _ = ref_q(x); b, _ = ref_b(x)
    c, _ = g.in_proj_qkvz(x); d, _ = g.in_proj_ba(x)
    print(f"M={M}: qkvz equal {torch.equal(a, c)} maxdiff {(a.float()-c.float()).abs().max().item():.2e}  "
          f"ba equal {torch.equal(b, d)} maxdiff {(b.float()-d.float()).abs().max().item():.2e}")
    def gtime(fn):
        fn(); torch.cuda.synchronize()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            for _ in range(20): fn()
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(10): gph.replay()
        en.record(); torch.cuda.synchronize()
        return st.elapsed_time(en) / 200 * 1000
    print(f"   GPU時間(graph) separate {gtime(lambda: (ref_q(x), ref_b(x))):.1f} us   fused {gtime(lambda: (g.in_proj_qkvz(x), g.in_proj_ba(x))):.1f} us")
