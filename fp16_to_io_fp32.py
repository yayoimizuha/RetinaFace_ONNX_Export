import onnx
from onnx import helper, TensorProto


def convert_io_to_fp32(input_onnx_path, output_onnx_path):
    """
    ONNXモデルの入出力のみをFP16からFP32に変換する関数

    Args:
        input_onnx_path: 入力ONNXファイルのパス（FP16モデル）
        output_onnx_path: 出力ONNXファイルのパス（入出力のみFP32に変換されたモデル）
    """
    # ONNXモデルの読み込み
    model = onnx.load(input_onnx_path)

    # グラフの取得
    input_all = [node.name for node in model.graph.input]
    input_initializer = [node.name for node in model.graph.initializer]
    # print(set(input_all)-set(input_initializer))
    graph = model.graph

    # 入力テンソルの型を変更
    for input_tensor in graph.input:
        if input_tensor.name in set(input_all) - set(input_initializer):
            if input_tensor.type.tensor_type.elem_type == TensorProto.FLOAT16:
                print(f"Converting input '{input_tensor.name}' from FLOAT16 to FLOAT32")
                input_tensor.type.tensor_type.elem_type = TensorProto.FLOAT

    # 出力テンソルの型を変更
    for output_tensor in graph.output:
        if output_tensor.type.tensor_type.elem_type == TensorProto.FLOAT16:
            print(f"Converting output '{output_tensor.name}' from FLOAT16 to FLOAT32")
            output_tensor.type.tensor_type.elem_type = TensorProto.FLOAT

    # 入力に対するキャストノードの追加
    new_nodes = []
    for input_tensor in graph.input:
        if input_tensor.type.tensor_type.elem_type == TensorProto.FLOAT:
            # 入力テンソルのFP32からFP16へのキャスト用ノードを作成
            cast_output_name = input_tensor.name + "_fp16"
            cast_node = helper.make_node(
                "Cast",
                inputs=[input_tensor.name],
                outputs=[cast_output_name],
                name=input_tensor.name + "_to_fp16",
                to=TensorProto.FLOAT16
            )
            new_nodes.append(cast_node)

            # 元の入力を使っているノードの入力を、キャスト後の出力に置き換え
            for node in graph.node:
                for i, node_input in enumerate(node.input):
                    if node_input == input_tensor.name:
                        node.input[i] = cast_output_name

    # 出力に対するキャストノードの追加
    output_map = {}
    for output_tensor in graph.output:
        if output_tensor.type.tensor_type.elem_type == TensorProto.FLOAT:
            # 出力テンソルの元の名前を保存
            original_output_name = output_tensor.name
            # 中間出力用の名前を作成
            internal_output_name = original_output_name + "_fp16"
            output_map[original_output_name] = internal_output_name

            # FP16からFP32へのキャストノードを作成
            cast_node = helper.make_node(
                "Cast",
                inputs=[internal_output_name],
                outputs=[original_output_name],
                name=original_output_name + "_to_fp32",
                to=TensorProto.FLOAT
            )
            new_nodes.append(cast_node)

    # 元の出力を生成しているノードの出力を、中間出力名に変更
    for node in graph.node:
        for i, node_output in enumerate(node.output):
            if node_output in output_map:
                node.output[i] = output_map[node_output]

    # 新しいノードをグラフに追加
    for node in new_nodes:
        graph.node.append(node)

    # モデルの保存
    onnx.save(model, output_onnx_path)
    print(f"Modified model saved to {output_onnx_path}")


# 使用例
if __name__ == "__main__":
    input_model = "onnx_dest/arcface_unpg_f16.onnx"
    output_model = "onnx_dest/arcface_unpg_f16_with_fp32_io.onnx"
    convert_io_to_fp32(input_model, output_model)
