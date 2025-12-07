import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
import pickle
import os

print("--- BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN ---")

# 1. Đọc dữ liệu (Lưu ý đường dẫn vào thư mục Data)
# Nếu file model.py nằm cùng cấp với thư mục Data
try:
        print("1. Đang đọc dữ liệu từ thư mục Data...")
        try:
            calories = pd.read_csv('Data/calories.csv')
            exercise = pd.read_csv('Data/exercise.csv')
        except pd.errors.ParserError as e:
            print("⚠️ ParserError khi đọc CSV bằng engine C:\n", e)
            print("Thử đọc lại bằng engine='python' và bỏ qua các dòng hỏng (on_bad_lines='skip')")
            # Fallback: đọc với engine python và bỏ qua dòng lỗi
            calories = pd.read_csv('Data/calories.csv', engine='python', on_bad_lines='skip')
            exercise = pd.read_csv('Data/exercise.csv', engine='python', on_bad_lines='skip')
            # Thông báo số dòng bị skip (nếu muốn đánh giá)
            # Đếm dòng gốc và dòng sau khi clean — chỉ làm khi file không quá lớn
            try:
                import os
                def _count_lines(path):
                    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                        return sum(1 for _ in f)
                orig_ex_lines = _count_lines('Data/exercise.csv')
                orig_cal_lines = _count_lines('Data/calories.csv')
                print(f"Original exercise.csv lines: {orig_ex_lines}, loaded rows: {len(exercise)+1} (incl. header)")
                print(f"Original calories.csv lines: {orig_cal_lines}, loaded rows: {len(calories)+1} (incl. header)")
            except Exception:
                pass
except FileNotFoundError:
    print("❌ LỖI: Không tìm thấy file! Bạn hãy chắc chắn terminal đang mở tại thư mục chứa file model.py")
    exit()

# 2. Gộp 2 file lại thành 1 (merge trên User_ID để tránh lỗi align)
print("2. Đang xử lý và gộp dữ liệu (merge trên User_ID)...")
exercise_data = pd.merge(exercise, calories, on='User_ID', how='inner')

# Xóa cột User_ID
if 'User_ID' in exercise_data.columns:
    exercise_data.drop(columns=['User_ID'], inplace=True)

# 3. Chuyển đổi dữ liệu chữ sang số (Nam=0, Nữ=1)
exercise_data.replace({"Gender":{'male':0,'female':1}}, inplace=True)

# 4. Tách dữ liệu: X (Đầu vào), Y (Kết quả Calo)
X = exercise_data.drop(columns=['Calories'])
Y = exercise_data['Calories']

# Chia 80% để học, 20% để thi
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

# 5. Huấn luyện mô hình
print("3. Máy đang học (Training)... Vui lòng đợi 1 chút...")
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, Y_train)

# 6. Đánh giá sơ bộ
test_data_prediction = model.predict(X_test)
mae = metrics.mean_absolute_error(Y_test, test_data_prediction)
print(f"✅ Đã học xong! Sai số trung bình: {mae:.2f} calo")

# 7. Lưu mô hình vào file model.pkl
filename = 'model.pkl'
pickle.dump(model, open(filename, 'wb'))
print(f"🎉 THÀNH CÔNG! Đã tạo file '{filename}'.")