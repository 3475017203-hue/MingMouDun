"""导出 ONNX (FP32 & INT8 动态量化) 并实测端侧 CPU / GPU 推理时延与模型体积。

用法：python export_onnx.py
输出：
  weights/sf_litenet_fp32.onnx, weights/sf_litenet_int8.onnx
  weights/rawaudio_lite_fp32.onnx, weights/rawaudio_lite_int8.onnx
  runs/benchmark_onnx.json
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from mmd.models.rawaudio_lite import RawAudioLite
from mmd.models.sf_litenet import SFLiteNet

ROOT = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.join(ROOT, "weights")
os.makedirs(WDIR, exist_ok=True)


def export_model(model, dummy, fp32_path, int8_path, input_name):
    model.eval().cpu()
    rel_fp32 = os.path.relpath(fp32_path)
    rel_int8 = os.path.relpath(int8_path)
    torch.onnx.export(
        model,
        dummy,
        rel_fp32,
        input_names=[input_name],
        output_names=["logit"],
        dynamic_axes={input_name: {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(rel_fp32, rel_int8, weight_type=QuantType.QUInt8)


def bench(onnx_path, dummy_np, input_name, providers, warmup=15, iters=100):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
    actual = sess.get_providers()
    for _ in range(warmup):
        sess.run(None, {input_name: dummy_np})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, {input_name: dummy_np})[0]
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(ts)
    return {
        "providers": actual,
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / arr.mean()),
        "size_mb": float(os.path.getsize(onnx_path) / (1024 * 1024)),
        "sample_out": float(out[0]),
    }


def bench_torch_gpu(model, dummy, warmup=20, iters=100):
    if not torch.cuda.is_available():
        return None
    m = model.cuda().eval()
    x = dummy.cuda()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.float16):
                m(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                m(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(ts)
    return {
        "device": torch.cuda.get_device_name(0),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / arr.mean()),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v-ckpt", default=None)
    args = ap.parse_args()

    res = {"available_providers": ort.get_available_providers(), "models": {}}

    # 1. SF-LiteNet
    deploy_ckpt = os.path.join(ROOT, "runs", "video_dual_deploy", "best.pt")
    default_ckpt = os.path.join(ROOT, "runs", "video_dual", "best.pt")
    v_ckpt = args.v_ckpt or (deploy_ckpt if os.path.exists(deploy_ckpt) else default_ckpt)
    if os.path.exists(v_ckpt):
        vm = SFLiteNet("dual", pretrained=False)
        vm.load_state_dict(torch.load(v_ckpt, map_location="cpu"))
        vm.eval()
        dummy_v = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            pt_v = float(vm(dummy_v).item())
        fp32_v = os.path.join(WDIR, "sf_litenet_fp32.onnx")
        int8_v = os.path.join(WDIR, "sf_litenet_int8.onnx")
        export_model(vm, dummy_v, fp32_v, int8_v, "image")
        dv_np = dummy_v.numpy()
        v_res = {"pt_logit": pt_v, "params_M": sum(p.numel() for p in vm.parameters()) / 1e6}
        v_res["fp32_cpu"] = bench(fp32_v, dv_np, "image", ["CPUExecutionProvider"])
        v_res["int8_cpu"] = bench(int8_v, dv_np, "image", ["CPUExecutionProvider"])
        gpu_v = bench_torch_gpu(vm, dummy_v)
        if gpu_v:
            v_res["fp16_gpu"] = gpu_v
        res["models"]["sf_litenet"] = v_res
        print("SF-LiteNet benchmark:", json.dumps(v_res, indent=2), flush=True)

    # 2. RawAudio-Lite
    a_ckpt = os.path.join(ROOT, "runs", "audio_dual", "best.pt")
    if os.path.exists(a_ckpt):
        am = RawAudioLite("dual")
        am.load_state_dict(torch.load(a_ckpt, map_location="cpu"))
        am.eval()
        dummy_a = torch.randn(1, 64000)
        with torch.no_grad():
            pt_a = float(am(dummy_a).item())
        fp32_a = os.path.join(WDIR, "rawaudio_lite_fp32.onnx")
        int8_a = os.path.join(WDIR, "rawaudio_lite_int8.onnx")
        export_model(am, dummy_a, fp32_a, int8_a, "audio")
        da_np = dummy_a.numpy()
        a_res = {"pt_logit": pt_a, "params_M": sum(p.numel() for p in am.parameters()) / 1e6}
        a_res["fp32_cpu"] = bench(fp32_a, da_np, "audio", ["CPUExecutionProvider"])
        a_res["int8_cpu"] = bench(int8_a, da_np, "audio", ["CPUExecutionProvider"])
        gpu_a = bench_torch_gpu(am, dummy_a)
        if gpu_a:
            a_res["fp16_gpu"] = gpu_a
        res["models"]["rawaudio_lite"] = a_res
        print("RawAudio-Lite benchmark:", json.dumps(a_res, indent=2), flush=True)

    out_json = os.path.join(ROOT, "runs", "benchmark_onnx.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
