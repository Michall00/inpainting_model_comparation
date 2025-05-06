import os
from onnxruntime.quantization import quantize_dynamic, QuantType

# Input and output paths
INPUT_MODEL = "models/lama_fp32.onnx"
OUTPUT_DIR = "models/quantized"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# List of quantization configurations
QUANTIZATION_CONFIGS = [
    {
        "name": "dynamic_qint8",
        "type": "dynamic",
        "output": "lama_dynamic_qint8.onnx",
        "kwargs": {
            "weight_type": QuantType.QInt8,
        },
    },
    {
        "name": "dynamic_qint8_per_channel",
        "type": "dynamic",
        "output": "lama_dynamic_qint8_per_channel.onnx",
        "kwargs": {
            "weight_type": QuantType.QInt8,
            "per_channel": True,
        },
    },
    {
        "name": "dynamic_quint8",
        "type": "dynamic",
        "output": "lama_dynamic_quint8.onnx",
        "kwargs": {
            "weight_type": QuantType.QUInt8,
        },
    },
]

def run_quantization():
    for config in QUANTIZATION_CONFIGS:
        output_path = os.path.join(OUTPUT_DIR, config["output"])
        print(f"[INFO] Running quantization: {config['name']} → {output_path}")

        if config["type"] == "dynamic":
            quantize_dynamic(
                model_input=INPUT_MODEL,
                model_output=output_path,
                **config["kwargs"],
            )
        else:
            print(f"[WARNING] Unsupported quantization type: {config['type']}")

    print("\n[SUCCESS] All quantized models have been saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    run_quantization()
