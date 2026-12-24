import time
import os
from typing import Optional
import psutil
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field


class BenchMarksResults(BaseModel):
    loading_time: float
    model_ram_footprint: float
    avg_inference_time: float
    min_inference_time: float
    max_inference_time: float
    mean_inference_time: float
    median_inference_time: float
    p50_inference_time: float
    p90_inference_time: float
    p95_inference_time: float
    latency_graph_path: Optional[str] = None


def run_benchmarks(
    model_path: str,
    dummy_input_shape: tuple = (1, 3, 224, 224),
    num_iterations: int = 50,
    graph_output_path: Optional[str] = "latency_benchmark.png",
) -> BenchMarksResults:
    process = psutil.Process(os.getpid())

    # 1. Measure Loading Time & RAM baseline
    ram_before = process.memory_info().rss / (1024 * 1024)

    start_load = time.perf_counter()
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    end_load = time.perf_counter()

    loading_time = end_load - start_load

    # Prepare dummy input
    input_name = session.get_inputs()[0].name
    input_type = session.get_inputs()[0].type
    np_dtype = np.float32 if "float" in input_type else np.int64
    dummy_input = np.random.randn(*dummy_input_shape).astype(np_dtype)

    # Warmup run
    session.run(None, {input_name: dummy_input})

    # 2. Measure Inference Latencies & RAM
    latencies = []
    ram_during = []

    for _ in range(num_iterations):
        start_inf = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        end_inf = time.perf_counter()

        latencies.append((end_inf - start_inf) * 1000.0)
        ram_during.append(process.memory_info().rss / (1024 * 1024))

    latencies_arr = np.array(latencies)
    model_ram_footprint = max(0.0, max(ram_during) - ram_before)

    # 3. Compute statistics
    min_time = float(np.min(latencies_arr))
    max_time = float(np.max(latencies_arr))
    mean_time = float(np.mean(latencies_arr))
    median_time = float(np.median(latencies_arr))
    p50_time = float(np.percentile(latencies_arr, 50))
    p90_time = float(np.percentile(latencies_arr, 90))
    p95_time = float(np.percentile(latencies_arr, 95))

    # 4. Generate and save latency graph if a path is provided
    saved_graph_path = None
    if graph_output_path:
        parent_dir = os.path.dirname(graph_output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        plt.figure(figsize=(10, 5))
        plt.plot(range(1, num_iterations + 1), latencies_arr, label="Iteration Latency (ms)", marker="o", markersize=3)
        plt.axhline(mean_time, color="green", linestyle="--", label=f"Mean ({mean_time:.2f} ms)")
        plt.axhline(p95_time, color="red", linestyle="--", label=f"P95 ({p95_time:.2f} ms)")

        plt.title("ONNX Model Inference Latency Over Iterations")
        plt.xlabel("Iteration")
        plt.ylabel("Latency (ms)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(graph_output_path)
        plt.close()
        saved_graph_path = os.path.abspath(graph_output_path)

    return BenchMarksResults(
        loading_time=loading_time,
        model_ram_footprint=model_ram_footprint,
        avg_inference_time=mean_time,
        min_inference_time=min_time,
        max_inference_time=max_time,
        mean_inference_time=mean_time,
        median_inference_time=median_time,
        p50_inference_time=p50_time,
        p90_inference_time=p90_time,
        p95_inference_time=p95_time,
        latency_graph_path=saved_graph_path,
    )