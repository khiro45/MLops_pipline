# export_and_test.py
import time
import os
import psutil
import numpy as np
import torch
import onnx
import onnxruntime as ort
from model import FraudDetectionMLP  as Model # Import architecture from model.py
from configs import config 

def export_model_to_onnx(model):
    """Initializes the model, exports it to ONNX, and performs graph checks."""
    if not model:
        try:
            print("Initializing model architecture from model.py...")
            device = torch.device(config.training.device )
            model = Model(input_dim=512).to(device)
            model.eval()
        except Exception as e:
            print(f"[Error] Failed to initialize model architecture: {e}")
            return None, None

    batch_size, input_dim = 16, 512
    dummy_input = torch.randn(batch_size, input_dim, device=device)
    if model :
        onnx_path = "temp_exported_model.onnx"
    else :  
        onnx_path = "exported_train_model.onnx"

    optimized_onnx_path = "exported_model_optimized.onnx"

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

        providers = [ "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
        ort_session = ort.InferenceSession(onnx_path, sess_options, providers=providers)
        print(f"Active ORT Execution Provider: {ort_session.get_providers()[0]}")
        return ort_session, dummy_input
    except Exception as e:
        print(f"[Error] Failed to initialize ONNX Runtime session: {e}")
        return None, None
