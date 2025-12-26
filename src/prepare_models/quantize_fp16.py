import os
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

def convert_migan_to_fp16(input_path: str, output_path: str) -> None:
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
    # input_model_path = "models/lama_fp32.onnx"
    input_model_path = "models/lama_fp32.onnx"
    output_model_path = "models/lama_mixed_fp16.onnx"
    # output_model_path = "models/lama_mixed_fp16.onnx"
    convert_migan_to_fp16(input_model_path, output_model_path)