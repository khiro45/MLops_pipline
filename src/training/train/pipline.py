from pull_data import run_dvc_pull
from dataset import  get_dataloaders
from evaluation import evaluate 
from model import FraudDetectionMLP as Model
from model_optimise import export_model_to_onnx
from benchmarks import run_benchmarks
from train import train_model
from prefect import flow, task



def run_pipline():

        