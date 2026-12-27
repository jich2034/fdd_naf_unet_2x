# Run CPU super-resolution inference with OpenVINO for FFD_NAF_U_Net_SR_X2.
import os
import time
import cv2
import numpy as np
import openvino as ov  # 🌟 OpenVINO公式ランタイム

def run_openvino_inference(xml_path, input_image_path, output_image_path):
    """
    🌟 【48x48特化・2倍U-Net専用】OpenVINO 超高速推論スクリプト
    元の画像がどんな奇数・大画像でも、16の倍数に整えてからOpenVINOでミリ秒処理し、
    正確に「2倍」の寸法に復元して美しく保存します。
    """
    if not os.path.exists(xml_path):
        print(f"❌ OpenVINOモデル(.xml)が見つかりません: {xml_path}")
        return
    if not os.path.exists(input_image_path):
        print(f"❌ 入力画像が見つかりません: {input_image_path}")
        return

    # 1. ⚙️ OpenVINOコアの初期化とコンパイル (CPU/GPU/NPUを自動最適化)
    core = ov.Core()
    print("🤖 OpenVINO 推論エンジンを読み込み中...")
    model = core.read_model(model=xml_path)
    
    # 🌟 無料版ColabやインテルCPU環境で最速を叩き出すコンパイル
    compiled_model = core.compile_model(model=model, device_name="CPU")
    output_layer = compiled_model.output(0)

    # 2. 🖼️ 画像の読み込みと 16の倍数パディング
    img_bgr = cv2.imread(input_image_path, cv2.IMREAD_COLOR)
    h, w, _ = img_bgr.shape
    
    # 🌟 モデルの U-Net 2段階縮小(16の倍数)を完璧に通すためのミラーパディングガード
    h_pad = (16 - h % 16) % 16
    w_pad = (16 - w % 16) % 16
    if h_pad != 0 or w_pad != 0:
        img_bgr = cv2.copyMakeBorder(img_bgr, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
    
    # [0.0 〜 1.0] の Float32 テンソルへ変換 (BCHW形式)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_input = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))
    img_input = np.expand_dims(img_input, axis=0) # [1, 3, H_pad, W_pad]

    # 3. ⏱️ 運命の超高速推論（C++ネイティブ領域での爆速タイムアタック）
    start_time = time.time()
    
    # 🌟 実行！ 内部に埋め込まれた品質30(0.3)と7x7カーネル12連が一瞬で駆け抜けます
    results = compiled_model([img_input])[output_layer]
    
    inference_time = (time.time() - start_time) * 1000.0
    print(f"⚡ OpenVINO推論が完了！ 処理時間: {inference_time:.2f} ms")

    # 4. 💾 【修正ポイント】：2倍拡大に厳密に連動したトリミング後処理
    output_tensor = results[0] # バッチ次元を解除 [3, H_out, W_out]
    output_img = np.transpose(output_tensor, (1, 2, 0))
    output_img = np.clip(output_img * 255.0, 0, 255).astype(np.uint8)

    # 🌟【ここが命の修正！】
    # 入力画像がパディングによって（h + h_pad）に広がっていた場合、
    # モデルの出力画像は「2倍」の（2*h + 2*h_pad）に広がっています。
    # 余分なパディング領域（2*h_pad）を正確に削り落とし、純粋な2倍サイズへジャスト復元します！
    if h_pad != 0 or w_pad != 0:
        output_img = output_img[0:h * 2, 0:w * 2, :]  # 👈 4から「2」へ完璧に修正！

    # 保存
    output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_image_path, output_bgr)
    print(f"✨ 2倍超解像画像を保存しました ({w*2}x{h*2}): {output_image_path}")

# =====================================================================
# 🚀 実行
# =====================================================================
if __name__ == "__main__":
    # ※先に mo コマンド等で ONNX ➔ OpenVINO(.xml/.bin) へ変換しておいてください
    OPENVINO_XML = "openvino_model_unet/FFD_NAFUnet_SR_X2_Features96_Q30.xml" 
    INPUT_IMG    = "054805.jpg"
    OUTPUT_IMG   = "054805clean_face_2x.png"
    
    run_openvino_inference(OPENVINO_XML, INPUT_IMG, OUTPUT_IMG)