import os
import torch
import onnx
import onnxruntime as ort
from model import FraudDetectionMLP as Model
from configs import config


def export_model_to_onnx(model=None, onnx_path=None):
    """Export a PyTorch model to ONNX and verify the graph."""
    if model is None:
        try:
            print("Initializing model architecture from model.py...")
            device = torch.device(config.training.device)
            model = Model(input_dim=config.inference.input_dim).to(device)
            model.eval()
        except Exception as e:
            print(f"[Error] Failed to initialize model architecture: {e}")
            return None, None

    device = next(model.parameters()).device
    input_dim = model.net[0].in_features
    model.eval()

    if onnx_path is None:
        onnx_path = "exported_model.onnx"

    parent_dir = os.path.dirname(onnx_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    optimized_onnx_path = onnx_path.replace(".onnx", "_optimized.onnx")
    dummy_input = torch.randn(2, input_dim, device=device)

    try:
        print(f"Exporting graph to {onnx_path}...")
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"}
            }
        )
    except Exception as e:
        print(f"[Error] PyTorch to ONNX export failed: {e}")
        return None, None

    try:
        print("Verifying ONNX graph structure via onnx.checker...")
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX structure check passed successfully.")
    except Exception as e:
        print(f"[Error] ONNX graph validation failed: {e}")
        return None, None

    try:
        print("Configuring ONNX Runtime session options...")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.optimized_model_filepath = optimized_onnx_path

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
        ort_session = ort.InferenceSession(onnx_path, sess_options, providers=providers)
        print(f"Active ORT Execution Provider: {ort_session.get_providers()[0]}")
        return ort_session, onnx_path
    except Exception as e:
        print(f"[Error] Failed to initialize ONNX Runtime session: {e}")
        return None, None
