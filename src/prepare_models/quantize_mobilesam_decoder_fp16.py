import argparse
import os

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16


def convert_to_fp16(input_path: str, output_path: str) -> None:
    model_fp16 = convert_float_to_float16(
        input_path,
        keep_io_types=True,
        op_block_list=None,
        node_block_list=None,
        force_fp16_initializers=True,
    )
    onnx.save(model_fp16, output_path)

    orig_size = os.path.getsize(input_path) / (1024 * 1024)
    new_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Size: {orig_size:.1f} MB -> {new_size:.1f} MB")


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
        output = f"{base}_fp16.onnx"

    convert_to_fp16(args.model, output)
