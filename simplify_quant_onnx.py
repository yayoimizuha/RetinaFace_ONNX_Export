import onnx
from onnx import helper


def remove_redundant_quant_dequant_pairs(model_path, output_path=None):
    """
    ONNXモデル内の冗長なQuantizeLinear-DequantizeLinearペアを削除します。

    Args:
        model_path: 入力ONNXモデルのパス
        output_path: 最適化されたモデルの保存先パス（Noneの場合は最適化されたモデルを返す）

    Returns:
        最適化されたONNXモデルまたは削除されたペアの数
    """
    # モデルを読み込む
    model = onnx.load(model_path)
    graph = model.graph

    # ノード出力から生成ノードへのマッピング
    output_to_node = {}
    for node in graph.node:
        for output in node.output:
            output_to_node[output] = node

    # ノード入力から消費ノードへのマッピング
    input_to_nodes = {}
    for node in graph.node:
        for input_name in node.input:
            if input_name not in input_to_nodes:
                input_to_nodes[input_name] = []
            input_to_nodes[input_name].append(node)

    # QuantizeLinearノードを見つける
    quantize_nodes = [node for node in graph.node if node.op_type == 'QuantizeLinear']

    # 削除するノード
    nodes_to_remove = []
    # 入力から出力へのマッピング（リダイレクト）
    input_output_map = {}

    for q_node in quantize_nodes:
        # QuantizeLinearノードの出力が1つのDequantizeLinearノードだけに使われているか確認
        q_output = q_node.output[0]
        if q_output not in input_to_nodes or len(input_to_nodes[q_output]) != 1:
            continue

        dq_node = input_to_nodes[q_output][0]
        if dq_node.op_type != 'DequantizeLinear':
            continue

        # scaleパラメータが同じか確認
        if len(q_node.input) < 2 or len(dq_node.input) < 2:
            continue
        q_scale = q_node.input[1]
        dq_scale = dq_node.input[1]
        if q_scale != dq_scale:
            continue

        # zero_pointパラメータが同じか確認（存在する場合）
        q_zero_point = q_node.input[2] if len(q_node.input) > 2 else None
        dq_zero_point = dq_node.input[2] if len(dq_node.input) > 2 else None

        if q_zero_point != dq_zero_point:
            continue

        # 冗長なペアを見つけた - 削除対象に追加
        nodes_to_remove.extend([q_node, dq_node])

        # 元の入力と最終出力をマッピング
        q_input = q_node.input[0]
        dq_output = dq_node.output[0]
        input_output_map[dq_output] = q_input

    if not nodes_to_remove:
        if output_path:
            onnx.save(model, output_path)
            return 0
        return model

    # 新しいグラフを作成
    new_graph = helper.make_graph(
        nodes=[],
        name=graph.name,
        inputs=[],
        outputs=[],
        initializer=[]
    )

    # 全ての初期化子をコピー
    for initializer in graph.initializer:
        new_graph.initializer.append(initializer)

    # 全ての入力をコピー
    for input_info in graph.input:
        new_graph.input.append(input_info)

    # 全ての出力をコピー
    for output_info in graph.output:
        new_graph.output.append(output_info)

    # 削除するノード以外のノードをコピーし、必要に応じて入力を書き換え
    for node in graph.node:
        if node in nodes_to_remove:
            continue

        new_node = onnx.NodeProto()
        new_node.CopyFrom(node)

        # 入力を書き換え
        for i, input_name in enumerate(new_node.input):
            if input_name in input_output_map:
                new_node.input[i] = input_output_map[input_name]

        new_graph.node.append(new_node)

    # モデルの出力ノードの名前は保持しつつ、接続関係だけ更新
    output_value_map = {}
    for output in new_graph.output:
        if output.name in input_output_map:
            # 出力の名前を保持するために元の名前をマップに追加
            output_value_map[output.name] = input_output_map[output.name]

    # 出力の接続を更新するための特別なIdentityノードを追加
    for output_name, source_name in output_value_map.items():
        # Identityノードを作成
        identity_node = helper.make_node(
            'Identity',
            inputs=[source_name],
            outputs=[output_name],
            name=f"OutputPreservingIdentity_{output_name}"
        )
        new_graph.node.append(identity_node)

    # 新しいモデルを作成
    new_model = onnx.ModelProto()
    new_model.CopyFrom(model)
    new_model.graph.CopyFrom(new_graph)

    pairs_removed = len(nodes_to_remove) // 2
    print(f"削除された冗長なQuantizeLinear-DequantizeLinearペア: {pairs_removed}")

    if output_path:
        # モデルの検証
        onnx.checker.check_model(new_model)
        onnx.save(new_model, output_path)
        return pairs_removed
    else:
        return new_model


# 使用例
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("使用法: python script.py input_model.onnx output_model.onnx")
    else:
        input_model = sys.argv[1]
        output_model = sys.argv[2]
        remove_redundant_quant_dequant_pairs(input_model, output_model)
