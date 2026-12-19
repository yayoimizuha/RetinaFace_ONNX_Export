import time

import onnxruntime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import os
from PIL import Image
import torch
import torchvision.transforms as transforms


def compare_onnx_outputs_visual(onnx_model_path1, onnx_model_path2, input_data, tolerance=1e-6):
    """
    2つのONNXモデルの出力を比較し、結果を可視化します。

    Args:
        onnx_model_path1 (str): 1つ目のONNXモデルへのパス。
        onnx_model_path2 (str): 2つ目のONNXモデルへのパス。
        input_data (dict): モデルへの入力データ (例: {'input_name': numpy_array})。
                       入力の名前はモデルの入力ノードの名前と一致する必要があります。
        tolerance (float): 出力の差が許容される許容範囲。 デフォルトは1e-6です。

    Returns:
        bool: 出力が許容範囲内で一致する場合はTrue、そうでない場合はFalse。
        dict: 各出力の名前、出力1の値、出力2の値、および差を含む辞書。
              モデルが一致しない場合は、詳細な不一致情報が含まれます。
    """

    try:
        # ONNX Runtimeセッションを作成
        sess1 = onnxruntime.InferenceSession(onnx_model_path1)
        sess2 = onnxruntime.InferenceSession(onnx_model_path2)

        # モデルの入出力情報を取得
        output_names1 = [output.name for output in sess1.get_outputs()]
        output_names2 = [output.name for output in sess2.get_outputs()]

        # 入力データが提供されているか確認
        if not input_data:
            raise ValueError("入力データが提供されていません。")

        # 推論を実行
        begin  =time.time()
        output1 = sess1.run(output_names1, input_data)
        print(f"{time.time()-begin:.4f}秒@",onnx_model_path1)
        begin  =time.time()
        output2 = sess2.run(output_names2, input_data)
        print(f"{time.time()-begin:.4f}秒@",onnx_model_path2)

        # 出力を辞書に変換
        output1_dict = dict(zip(output_names1, output1))
        output2_dict = dict(zip(output_names2, output2))

        # 出力名が一致するか確認
        if set(output_names1) != set(output_names2):
            print("警告：出力名は一致しません。モデル1：{}、モデル2：{}".format(output_names1, output_names2))

        # 出力の比較
        results = {}
        all_close = True  # すべての出力が許容範囲内にあるかどうかのフラグ

        # すべての出力名に対して反復処理 (両方のモデルに共通のもの)
        for output_name in set(output_names1).intersection(set(output_names2)):
            value1 = output1_dict[output_name]
            value2 = output2_dict[output_name]

            # NumPy配列であるか確認
            if not isinstance(value1, np.ndarray) or not isinstance(value2, np.ndarray):
                print(f"エラー: 出力 '{output_name}' はNumPy配列ではありません。比較できません。")
                return False, {"error": f"出力 '{output_name}' はNumPy配列ではありません。"}

            # 出力の比較
            try:
                close = np.allclose(value1, value2, atol=tolerance)  # 許容範囲内で近いか確認
                max_diff = np.max(np.abs(value1 - value2)) if close == False else 0  # 最大差を計算

                results[output_name] = {
                    "output1": value1,
                    "output2": value2,
                    "max_difference": max_diff,
                    "all_close": close
                }
                all_close = all_close and close  # すべての出力が近い場合にのみTrue

                # 可視化
                plt.figure(figsize=(10, 5))

                # 出力1をプロット
                plt.subplot(1, 2, 1)  # 1行2列の最初のサブプロット
                plt.imshow(value1[0, :3600, 0].reshape((60, 60)))  # 画像の場合
                plt.title(f"モデル1 - {output_name}")
                plt.axis('off')

                # 出力2をプロット
                plt.subplot(1, 2, 2)  # 1行2列の2番目のサブプロット
                plt.imshow(value2[0, :3600, 0].reshape((60, 60)))  # 画像の場合
                plt.title(f"モデル2 - {output_name}")
                plt.axis('off')

                plt.suptitle(f"出力比較 - {output_name} (最大差: {max_diff:.4f}, 許容範囲内: {close})")  # 図のタイトル
                plt.tight_layout()  # レイアウトを調整
                plt.subplots_adjust(top=0.85)  # 図のタイトル用に余白を追加
                plt.show()  # プロットを表示


            except Exception as e:
                print(f"出力 '{output_name}' の比較中にエラーが発生しました: {e}")
                return False, {"error": f"出力 '{output_name}' の比較中にエラーが発生しました: {e}"}

        # 出力名が一致しない場合の結果を処理
        for output_name in set(output_names1).difference(set(output_names2)):
            results[output_name] = {"error": "モデル2に出力がありません"}
            all_close = False  # モデル2に出力がないため、一致しない
        for output_name in set(output_names2).difference(set(output_names1)):
            results[output_name] = {"error": "モデル1に出力がありません"}
            all_close = False  # モデル1に出力がないため、一致しない

        return all_close, results

    except Exception as e:
        print(f"エラーが発生しました: {e}")
        return False, {"error": str(e)}




def load_and_process_images(directory_path):
    # ディレクトリ内の画像ファイルを取得
    image_files = [f for f in os.listdir(directory_path) if
                   f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

    # 32枚の画像が必要
    image_count =16

    if len(image_files) < image_count:
        raise ValueError(f"ディレクトリには少なくとも32枚の画像が必要です。現在は{len(image_files)}枚しかありません。")

    # 最初の32枚の画像を使用
    image_files = image_files[:image_count]

    # 結果を格納するためのテンソル (BCHW形式: 32x3x640x640)
    batch_tensor = np.zeros((image_count, 3, 640, 640),dtype=np.float32)

    for i, img_file in enumerate(image_files):
        # 画像を読み込む
        img_path = os.path.join(directory_path, img_file)
        img = Image.open(img_path).convert('RGB')

        # アスペクト比を保持して画像をリサイズ
        # 最大寸法が640になるように調整
        width, height = img.size
        scale = min(640 / width, 640 / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        img_resized = img.resize((new_width, new_height), Image.LANCZOS)

        # パディング用のキャンバスを作成 (640x640)
        canvas = Image.new('RGB', (640, 640), (0, 0, 0))

        # リサイズした画像をキャンバスの中央に配置
        paste_x = (640 - new_width) // 2
        paste_y = (640 - new_height) // 2
        canvas.paste(img_resized, (paste_x, paste_y))

        # PIL画像をテンソルに変換
        to_tensor = transforms.ToTensor()
        img_tensor = to_tensor(canvas).numpy()

        # バッチテンソルに追加
        batch_tensor[i] = img_tensor

    return batch_tensor

if __name__ == '__main__':
    # 例：
    model_path1 = 'onnx_dest/retinaface_resnet_fused.onnx'  # 最初のONNXモデルへのパスに置き換えてください
    model_path2 = 'onnx_dest/retinaface_resnet_fp16.onnx'  # 2番目のONNXモデルへのパスに置き換えてください

    # ダミー入力データを作成
    # モデルの入力形状とデータ型に合わせて調整してください
    input_data = {'input': load_and_process_images(r"D:\helloproject-ai-data\blog_images\吉田姫杷")}

    # モデルの比較
    are_close, results = compare_onnx_outputs_visual(model_path1, model_path2, input_data)

    if are_close:
        print("モデルの出力は許容範囲内で一致します。")
    else:
        print("モデルの出力は一致しません。")
    print("詳細：")
    for output_name, result in results.items():
        print(f"出力名: {output_name}")
        if "error" in result:
            print(f"  エラー: {result['error']}")
        else:
            print(f"  最大相対誤差: {result['max_difference']:.4f}")  # 相対誤差を表示
            print(f"  許容範囲内: {result['all_close']}")
