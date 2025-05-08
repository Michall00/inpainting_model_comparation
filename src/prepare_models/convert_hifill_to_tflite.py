import tensorflow as tf

# Ścieżki
pb_model_path = "models/hifill.pb"
tflite_model_path = "models/hifill.tflite"

# 1. Załaduj GraphDef
def load_graph(pb_file_path):
    graph_def = tf.compat.v1.GraphDef()
    with tf.io.gfile.GFile(pb_file_path, "rb") as f:
        graph_def.ParseFromString(f.read())
    return graph_def

graph_def = load_graph(pb_model_path)

# 2. Zamontuj graph
with tf.Graph().as_default() as graph:
    tf.import_graph_def(graph_def, name="")

# 3. Wyszukaj wejścia i wyjścia
input_tensor_img = graph.get_tensor_by_name("img:0")
input_tensor_mask = graph.get_tensor_by_name("mask:0")
output_tensor = graph.get_tensor_by_name("inpainted:0")

# 4. Zbuduj funkcję operującą na tensorach
@tf.function
def model_fn(img, mask):
    # Zwracamy output tak jak jest po graph_def
    return tf.import_graph_def(graph_def, input_map={"img:0": img, "mask:0": mask}, return_elements=["inpainted:0"])

# 5. Stwórz ConcreteFunction
concrete_func = model_fn.get_concrete_function(
    img=tf.TensorSpec(shape=[1, 512, 512, 3], dtype=tf.float32),
    mask=tf.TensorSpec(shape=[1, 512, 512, 1], dtype=tf.float32)
)

# 6. Konwerter
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])

# (opcjonalnie) optymalizacja
# converter.optimizations = [tf.lite.Optimize.DEFAULT]

# 7. Konwertuj
tflite_model = converter.convert()

# 8. Zapisz model
with open(tflite_model_path, "wb") as f:
    f.write(tflite_model)

print(f"✅ Model zapisany jako: {tflite_model_path}")
