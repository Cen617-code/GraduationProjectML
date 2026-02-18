import sys

print(f"Python version: {sys.version}")

try:
    import deepxde as dde
    print(f"DeepXDE version: {dde.__version__}")
except ImportError:
    print("DeepXDE not installed")

try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except ImportError:
    print("PyTorch not installed")

try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU available: {tf.config.list_physical_devices('GPU')}")
except ImportError:
    print("TensorFlow not installed")

try:
    import matplotlib
    print(f"Matplotlib version: {matplotlib.__version__}")
except ImportError:
    print("Matplotlib not installed")
