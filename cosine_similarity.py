import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import onnx
import onnxruntime


# 1. PyTorchモデルの定義
class CosineSimilarityModel(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps  # ゼロ除算を避けるための微小値

    def forward(self, input1: torch.Tensor, input2: torch.Tensor):
        # norm1 = F.normalize(input1, eps=self.eps)
        # norm2 = F.normalize(input2, eps=self.eps)
        # cosine_sim_matrix = torch.matmul(norm1, norm2.transpose(0, 1))
        cosine_sim_matrix = F.cosine_similarity(input1, input2, eps=self.eps)

        return cosine_sim_matrix


M = 1  # 入力1の行数 (例)
B = 304231  # 入力2の行数 (例)
N = 512  # ベクトルの次元数 (例)
onnx_file_path = "onnx_dest/cosine_similarity_model.onnx"
epsilon = 1e-8

# --- モデルのインスタンス化 ---
model = CosineSimilarityModel(eps=epsilon)
model.eval()  # 推論モードに設定

# --- ダミー入力の作成 ---
# ONNXエクスポートには、モデルを実行するためのサンプル入力が必要
dummy_input1 = torch.randn(M, N, requires_grad=False)
dummy_input2 = torch.randn(B, N, requires_grad=False)

# --- 入出力名と動的軸の設定 ---
# ONNXグラフ内でテンソルを識別するための名前
input_names = ["input_matrix_A", "input_matrix_B"]
output_names = ["cosine_similarity_matrix"]

# 可変長の次元を指定（バッチサイズや特徴量数が実行時に変わる場合）
# ここでは M, B, N が可変であることを示す
dynamic_axes = {
    "input_matrix_A": {1: "features_N"},  # dim 0 を 'batch_M', dim 1 を 'features_N' という名前で動的に
    "input_matrix_B": {0: "batch_B", 1: "features_N"},  # dim 0 を 'batch_B', dim 1 を 'features_N' という名前で動的に
    "cosine_similarity": {0: "batch_B"},  # 出力の dim 0 が 'batch_M', dim 1 が 'batch_B' に対応
}

# 3. ONNXへのエクスポート実行
print(f"PyTorchモデルをONNX形式でエクスポートします: {onnx_file_path}")
torch.onnx.export(
    model,  # エクスポートするモデル
    (dummy_input1, dummy_input2),  # モデルへの入力（タプル形式）
    onnx_file_path,  # 保存先のファイルパス
    export_params=True,  # モデルの学習済みパラメータをONNXファイルに含める
    opset_version=11,  # 使用するONNX演算子セットのバージョン (11以上が推奨されることが多い)
    do_constant_folding=True,  # 定数畳み込み最適化を実行するかどうか
    input_names=input_names,  # ONNXモデルの入力名
    output_names=output_names,  # ONNXモデルの出力名
    dynamic_axes=dynamic_axes  # 動的な軸の情報
)
print("ONNXエクスポートが完了しました。")

# 4. (任意) ONNXモデルの検証
print("\nONNXモデルの検証を開始します...")
try:
    # ONNXモデルを読み込み
    onnx_model = onnx.load(onnx_file_path)
    onnx.checker.check_model(onnx_model)  # モデルの構造チェック
    print("ONNXモデルの構造は有効です。")

    # onnxruntimeで推論を実行し、PyTorchの結果と比較
    ort_session = onnxruntime.InferenceSession(onnx_file_path)

    # onnxruntimeへの入力はNumpy配列である必要がある
    ort_inputs = {
        input_names[0]: dummy_input1.numpy(),
        input_names[1]: dummy_input2.numpy()
    }

    # ONNX推論実行
    ort_outs = ort_session.run(None, ort_inputs)  # Noneを指定すると全ての出力が得られる
    onnx_result = ort_outs[0]

    # PyTorchでの推論実行 (勾配計算なし)
    with torch.no_grad():
        pytorch_result = model(dummy_input1, dummy_input2).numpy()

    # 結果の比較 (非常に小さい誤差は許容)
    np.testing.assert_allclose(pytorch_result, onnx_result, rtol=1e-05, atol=1e-05)
    print("ONNX Runtimeの推論結果がPyTorchの推論結果と一致しました。")
    print(f"PyTorch 出力形状: {pytorch_result.shape}")
    print(f"ONNX 出力形状: {onnx_result.shape}")

except FileNotFoundError:
    print(f"エラー: ONNXファイル '{onnx_file_path}' が見つかりません。")
except ImportError:
    print("警告: onnxruntime がインストールされていません。ONNXモデルの実行検証をスキップします。")
    print("検証を行うには 'pip install onnx onnxruntime' を実行してください。")
except Exception as e:
    print(f"ONNXモデルの検証中にエラーが発生しました: {e}")
