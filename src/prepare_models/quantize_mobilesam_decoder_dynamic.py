import argparse
import os

from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize_model(model_path: str, output_path: str) -> None:
    quantize_dynamic(
        model_input=model_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Attention", "Conv", "Gemm"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/decoder_best.onnx")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print("Check model path.")
        raise SystemExit(1)

    output = args.output
    if output is None:
        base, _ = os.path.splitext(args.model)
        output = f"{base}_int8_dynamic.onnx"

    quantize_model(args.model, output)
    print(f"Quantized model saved to: {output}")
