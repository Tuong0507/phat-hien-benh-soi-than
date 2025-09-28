import os
from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import io
import joblib # Đã import joblib
from tensorflow.keras.models import load_model  # <-- Thêm dòng này

# --- Cấu hình mô hình và tải mô hình SVM ---
MODEL_PATH = 'saved_models/svm_model.pkl' # Đảm bảo đường dẫn này khớp
model = None # Khởi tạo model là None

try:
    # Đã sử dụng joblib.load() để tải mô hình SVM
    with open(MODEL_PATH, 'rb') as f:
        model = joblib.load(f)
    print(f"Mô hình SVM đã được tải thành công từ: {MODEL_PATH}")
    has_predict_proba = hasattr(model, 'predict_proba') and getattr(model, 'probability', False)
    print(f"Mô hình có hàm predict_proba và probability=True: {has_predict_proba}")
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file mô hình SVM tại {MODEL_PATH}.")
    print("Hãy đảm bảo bạn có mô hình 'svm_model.pkl' trong thư mục 'saved_models'.")
except Exception as e:
    print(f"Lỗi khi tải mô hình SVM .pkl: {e}")
    print("Vui lòng kiểm tra lại cách file được lưu và phiên bản thư viện joblib/scikit-learn.")

# --- TẢI MÔ HÌNH PCA ---
# ĐƯỜNG DẪN ĐẾN MÔ HÌNH PCA CỦA BẠN (giả sử nó cũng được lưu bằng joblib)
PCA_MODEL_PATH = 'saved_models/cnn_model_feature_extractor.keras'
pca_model = None
try:
    pca_model = load_model(PCA_MODEL_PATH)
    print(f"Mô hình PCA (Keras) đã được tải thành công từ: {PCA_MODEL_PATH}")
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file mô hình PCA tại {PCA_MODEL_PATH}. PCA sẽ không được áp dụng.")
    print("Hãy đảm bảo bạn có mô hình 'pca_model.keras' trong thư mục 'saved_models'.")
except Exception as e:
    print(f"Lỗi khi tải mô hình PCA .keras: {e}")


# Thay thế bằng tên các lớp đầu ra của mô hình của bạn
CLASS_NAMES = ['Không có sỏi thận', 'Có sỏi thận']

# --- Hàm trích xuất đặc trưng từ ảnh cho SVM ---
# Hàm này phải nhận một luồng byte (stream) của ảnh và trả về một mảng numpy 2D
# (1 hàng, N đặc trưng) đã được chuẩn hóa.

def extract_features_from_image(img_stream, target_size=(256, 256)):
    try:
        if pca_model is None:
            raise Exception("Mô hình PCA không được tải. Không thể trích xuất đặc trưng.")

        img = Image.open(img_stream).convert('L')  # Chuyển sang ảnh xám
        img = img.resize(target_size, Image.LANCZOS)

        img_array = np.array(img) / 255.0  # Chuẩn hóa về 0-1
        img_array = img_array.reshape(1, target_size[0], target_size[1], 1)  # Keras yêu cầu định dạng (batch, H, W, C)

        features = pca_model.predict(img_array)  # Trích xuất đặc trưng từ encoder (dạng vector)

        return features  # Trả về mảng 2D (1, n_features)

    except Exception as e:
        print(f"Lỗi khi trích xuất đặc trưng từ ảnh: {e}")
        return None

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Mô hình SVM chưa được tải. Vui lòng kiểm tra file mô hình và đường dẫn.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'Không có file ảnh được gửi.'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Không có file ảnh được chọn.'}), 400

    if file:
        img_stream = io.BytesIO(file.read())

        # Đảm bảo target_size khớp với kích thước ảnh huấn luyện PCA
        features = extract_features_from_image(img_stream, target_size=(256, 256))

        if features is None:
            # Thông báo lỗi chi tiết hơn nếu extract_features_from_image thất bại
            return jsonify({'error': 'Không thể xử lý ảnh hoặc trích xuất đặc trưng. Vui lòng kiểm tra file ảnh và đảm bảo mô hình PCA đã được tải đúng cách.'}), 400

        try:
            predicted_class_index = model.predict(features)[0]
            predicted_class_name = CLASS_NAMES[int(predicted_class_index)]

            confidence_display = "SVM không cung cấp độ tin cậy trực tiếp (hoặc probability=False)"

            if hasattr(model, 'predict_proba') and getattr(model, 'probability', False):
                probabilities = model.predict_proba(features)[0]
                confidence = float(np.max(probabilities)) * 100
                confidence_display = f'{confidence:.2f}%'

            return jsonify({
                'prediction': predicted_class_name,
                'confidence': confidence_display
            })
        except Exception as e:
            print(f"Lỗi khi dự đoán: {e}")
            # In ra lỗi cụ thể từ quá trình dự đoán
            return jsonify({'error': f'Lỗi trong quá trình dự đoán: {e}'}), 500

if __name__ == '__main__':
    app.run(debug=True)