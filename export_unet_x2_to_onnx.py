# Export FFD_NAF_U_Net_SR_X2 (2x) PyTorch weights to ONNX (opset 14).
import torch
import os
import torch.nn.functional as F

from train_2x_real_sr import FFD_NAF_U_Net_SR_X2

def export_unet_x2_to_onnx(pth_path, onnx_output_path):
    # 🌟【変更点①】：今回大成功している最新のU-Netモデル（features=96仕様）を正確に召喚！
    # 外部からの入力は純粋な3ch画像のみを指定します
    model = FFD_NAF_U_Net_SR_X2(in_channels=3, out_channels=3, features=64)
    
    if os.path.exists(pth_path):
        print(f"📦 [2倍特化U-Net] 重み {pth_path} をロード中...")
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
        
        # あなたの学習スクリプトの保存形式に合わせて安全にパッキングを解除
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        # 🌟 strict=True で28.60dB以上の最高の知能と完璧にシンクロさせます
        model.load_state_dict(state_dict, strict=True)
    else:
        print("⚠️ 重みファイルが見つかりません。スクラッチのまま出力します。")
        
    model.eval() # 推論モードに固定
    
    # データセットが「72x72」特化仕様になっているため、
    # ONNXのトレーサー（道標）に流すダミー入力画像も [バッチ1, 3ch, 縦72, 横72] にジャスト整合させます！
    dummy_input = torch.randn(1, 3, 72, 72, dtype=torch.float32)
    
    print(f"🚀 [黄金ヘッド72ch・容量64ch] ONNXモデルを生成中...")
    
    # あなたが執念で開拓した、一番エラーの起きない opset_version=14 (または17) でエクスポート
    torch.onnx.export(
        model,
        dummy_input,
        onnx_output_path,
        export_params=True,        # 重みとバッファ(0.3)を一緒に保存
        opset_version=14,          # matmul演算が最も綺麗に最適化されるバージョン
        do_constant_folding=True,  # 定数ノードの計算を事前に1つに畳み込む
        input_names=['input_img'],  # 入力ノード名
        output_names=['output_img'],# 出力ノード名
        dynamic_axes={             # 後から画像サイズやバッチサイズを自由に変えられる魔法の設定
            'input_img':  {0: 'batch_size', 2: 'height', 3: 'width'},
            'output_img': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )
    print(f"✨ [大勝利] 2倍超解像U-NetのONNX化が完了しました！ 保存先: {onnx_output_path}")

# --- エクスポート実行コマンド ---
export_unet_x2_to_onnx('checkpoints/naflk_unet_realSR_2x_df2k36_best.pth', 'realSR_df2k_s72k7_naf_unet_2x4.onnx')
