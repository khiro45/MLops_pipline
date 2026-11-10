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
def export_model_to_onnx():
    """Initializes the model, exports it to ONNX, and performs graph checks."""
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
    onnx_path = "temp_exported_model.onnx"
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

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
        ort_session = ort.InferenceSession(onnx_path, sess_options, providers=providers)
        print(f"Active ORT Execution Provider: {ort_session.get_providers()[0]}")
        return ort_session, dummy_input
    except Exception as e:
        print(f"[Error] Failed to initialize ONNX Runtime session: {e}")
        return None, None

def test_inference_and_metrics(ort_session, dummy_input, iterations=300):
    """
    Tests inference correctness, tracks RAM consumption, computes latency statistics 
    (Avg, Max, P90, P95), and exports two visualization graphs using matplotlib.
    Fails explicitly if inference encounters exceptions or structural dimension mismatch.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Warning] matplotlib is not installed. Graphs will not be exported.")
        plt = None

    print("\nRunning dedicated inference test, RAM tracking, and latency profiling...")
    process = psutil.Process(os.getpid())
    
    latencies = []
    ram_usages = []
    outputs = []

    # Warm-up phase
    for _ in range(30):
        try:
            _ = ort_session.run(None, {"input": dummy_input.cpu().numpy()})
        except Exception as e:
            raise RuntimeError(f"Warm-up inference failed: {e}")

    # Profiling loop
    for i in range(iterations):
        # Measure baseline RAM before inference step
        mem_before = process.memory_info().rss / (1024 * 1024)
        
        start_time = time.perf_counter()
        try:
            ort_inputs = {"input": dummy_input.cpu().numpy()}
            res = ort_session.run(None, ort_inputs)
        except Exception as e:
            raise RuntimeError(f"Inference execution failed at iteration {i}: {e}")
            
        end_time = time.perf_counter()
        
        mem_after = process.memory_info().rss / (1024 * 1024)
        
        latencies.append((end_time - start_time) * 1000.0) # convert to ms
        ram_usages.append((mem_before + mem_after) / 2.0)     # average memory footprint during call
        outputs.append(res[0])

    # Validate output integrity and shapes
    if not outputs or outputs[0] is None:
        raise AssertionError("Test Failed: Inference returned empty or invalid outputs.")
    
    expected_shape = (dummy_input.shape[0], 10)
    if outputs[0].shape != expected_shape:
        raise AssertionError(f"Test Failed: Output shape mismatch. Expected {expected_shape}, got {outputs[0].shape}")

    # Compute latency percentiles and metrics
    latencies_arr = np.array(latencies)
    avg_lat = np.mean(latencies_arr)
    max_lat = np.max(latencies_arr)
    p90_lat = np.percentile(latencies_arr, 90)
    p95_lat = np.percentile(latencies_arr, 95)
    avg_ram = np.mean(ram_usages)

    print("\n=== INFERENCE TEST & PERFORMANCE REPORT ===")
    print(f"Status:       PASSED (Inference verified successfully)")
    print(f"Sample Output Preview: {outputs[0][0][:3]} ...")
    print(f"Average RAM:  {avg_ram:.2f} MB")
    print(f"Average Latency: {avg_lat:.4f} ms")
    print(f"P90 Latency:     {p90_lat:.4f} ms")
    print(f"P95 Latency:     {p95_lat:.4f} ms")
    print(f"Max Latency:     {max_lat:.4f} ms")
    print("===========================================")

    # Export 2 separate graph plots if matplotlib is available
    if plt is not None:
        try:
            # Graph 1: Latency distribution per iteration
            plt.figure(figsize=(10, 4))
            plt.plot(latencies_arr, color='tab:blue', linewidth=1.2, label='Iteration Latency (ms)')
            plt.axhline(avg_lat, color='tab:red', linestyle='--', label=f'Avg: {avg_lat:.2f}ms')
            plt.axhline(p95_lat, color='tab:orange', linestyle=':', label=f'P95: {p95_lat:.2f}ms')
            plt.title('ONNX Runtime Inference Latency per Iteration')
            plt.xlabel('Iteration')
            plt.ylabel('Latency (ms)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('latency_profile.png', dpi=300)
            plt.close()

            # Graph 2: RAM Consumption tracking
            plt.figure(figsize=(10, 4))
            plt.plot(ram_usages, color='tab:green', linewidth=1.2, label='Process RSS RAM (MB)')
            plt.title('Memory Footprint During Inference Runs')
            plt.xlabel('Iteration')
            plt.ylabel('RAM (MB)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('ram_profile.png', dpi=300)
            plt.close()
            
            print("\nGraphs successfully exported to: 'latency_profile.png' and 'ram_profile.png'")
        except Exception as graph_err:
            print(f"[Warning] Failed to generate/export plot graphs: {graph_err}")

if __name__ == "__main__":
    session, sample_input = export_model_to_onnx()
    if session is not None and sample_input is not None:
        try:
            test_inference_and_metrics(session, sample_input)
        except Exception as test_err:
            print(f"\n[CRITICAL FAILURE] {test_err}")
            exit(1)