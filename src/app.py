from flask import Flask, render_template, request
import numpy as np
import pickle

# Khởi tạo ứng dụng Flask
app = Flask(__name__)

# Tải mô hình đã huấn luyện lên
print("Đang tải mô hình...")
model = pickle.load(open('model.pkl', 'rb'))

# 1. Trang chủ (Hiển thị giao diện nhập liệu)
@app.route('/')
def home():
    return render_template('index.html')

# 2. Xử lý khi bấm nút "Dự đoán"
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Lấy dữ liệu người dùng nhập từ form
        # Thứ tự phải đúng y hệt lúc huấn luyện: 
        # Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp
        
        gender = int(request.form['gender']) # 0 là Nam, 1 là Nữ
        age = int(request.form['age'])
        height = float(request.form['height'])
        weight = float(request.form['weight'])
        duration = float(request.form['duration'])
        heart_rate = float(request.form['heart_rate'])
        body_temp = float(request.form['body_temp'])

        # Gom dữ liệu vào mảng 2 chiều để đưa vào mô hình
        features = np.array([[gender, age, height, weight, duration, heart_rate, body_temp]])

        # Yêu cầu mô hình dự đoán
        prediction = model.predict(features)
        
        # Làm tròn kết quả (2 chữ số thập phân)
        result = round(prediction[0], 2)

        # Trả kết quả về giao diện
        return render_template('index.html', prediction_text=f'Lượng Calo tiêu thụ là: {result} calo')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Có lỗi xảy ra: {str(e)}')

# Chạy ứng dụng
if __name__ == "__main__":
    app.run(debug=True)