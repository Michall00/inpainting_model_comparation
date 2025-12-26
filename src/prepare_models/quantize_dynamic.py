import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxsim import simplify

def simplify_model(model_path: str) -> str:
    print(f"Simplifying: {model_path}...")
    model = onnx.load(model_path)
    
    model_simp, check = simplify(model)
    
    assert check, "Simplified ONNX model could not be validated"
    
    simplified_model_path = model_path.replace(".onnx", "_simp.onnx")
    onnx.save(model_simp, simplified_model_path)
    return simplified_model_path

def quantize_model(model_path: str) -> str:
    print(f"Quantizing: {model_path}...")
    quantized_model_path = model_path.replace(".onnx", "_quant.onnx")
    
    quantize_dynamic(
        model_input=model_path,
        model_output=quantized_model_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=['MatMul', 'Attention', 'Conv', 'Gemm'] 
    )
    
    return quantized_model_path


if __name__ == "__main__":
    model_fp32 = "models/migan.onnx"

    simplified_model = simplify_model(model_fp32)
    print(f"Model simplified and saved as: {simplified_model}")

    final_model = quantize_model(simplified_model)
    print(f"Final quantized model saved as: {final_model}")

    # Print size reduction
    try:
        import os
        original_size = os.path.getsize(model_fp32) / (1024*1024)
        final_size = os.path.getsize(final_model) / (1024*1024)
        print(f"Size reduced from {original_size:.2f} MB to {final_size:.2f} MB")
    except Exception:
        pass