"""Adapters return a host array and evidence from an actual invocation."""
import json
from pathlib import Path
import tempfile


class Unverified(Exception):
    pass


class Torch:
    def __init__(self, x, w, device):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        if device == "cuda":
            if not torch.cuda.is_available():
                raise Unverified("CUDA unavailable in torch. Check wheel and driver.")
            torch.backends.cuda.matmul.allow_tf32 = False
        self.x, self.w, self.device = x, w, device

    def run(self):
        t = self.torch
        with t.inference_mode():
            y = t.from_numpy(self.x).to(self.device) @ t.from_numpy(self.w).to(self.device)
            self.actual = y.device
            return y.cpu().numpy()  # blocking copy

    def verify(self):
        y = self.run()
        info = dict(device=self.actual.type, tensor=str(self.actual))
        if self.actual.type == "cuda":
            cuda = self.torch.cuda
            info.update(model=cuda.get_device_name(self.actual),
                        capability=cuda.get_device_capability(self.actual),
                        runtime_build=self.torch.version.cuda,
                        cudnn=self.torch.backends.cudnn.version())
        return y, info


def placement(events):
    providers = [e["args"].get("provider") for e in events
                 if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time")
                 and e.get("args", {}).get("op_name") == "MatMul"]
    if len(providers) != 1:
        raise Unverified("Expected one MatMul kernel event. Check ORT profiling format.")
    device = {"CUDAExecutionProvider": "cuda", "CPUExecutionProvider": "cpu"}.get(providers[0])
    if not device:
        raise Unverified("Unknown MatMul provider.")
    return dict(device=device, matmul_provider=providers[0])


class Ort:
    def __init__(self, x, w, device):
        from onnx import helper, TensorProto
        if device == "cuda":
            try:
                import torch  # load compatible CUDA and cuDNN DLLs when installed
            except ModuleNotFoundError:
                pass
        import onnxruntime as ort
        if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
            raise Unverified("CUDA EP unavailable. Check onnxruntime-gpu installation.")
        def tensor(name, shape):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])], "projection",
            [tensor("x", x.shape), tensor("w", w.shape)],
            [tensor("y", (x.shape[0], w.shape[1]))])
        model = helper.make_model(graph, ir_version=9,
                                  opset_imports=[helper.make_opsetid("", 17)])
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_profiling = True
        self.tmp = tempfile.TemporaryDirectory()
        options.profile_file_prefix = str(Path(self.tmp.name) / "trace")
        providers = ([("CUDAExecutionProvider", {"use_tf32": "0", "device_id": "0"})]
                     if device == "cuda" else ["CPUExecutionProvider"])
        self.session = ort.InferenceSession(model.SerializeToString(), options, providers=providers)
        self.session.disable_fallback()
        self.inputs = {"x": x, "w": w}

    def run(self):
        return self.session.run(["y"], self.inputs)[0]

    def verify(self):
        try:
            y = self.run()
            path = Path(self.session.end_profiling())
            return y, placement(json.loads(path.read_text(encoding="utf-8")))
        finally:
            self.tmp.cleanup()
