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
    calories = pd.read_csv('Data/calories.csv')
    exercise = pd.read_csv('Data/exercise.csv')
except FileNotFoundError:
    print("❌ LỖI: Không tìm thấy file! Bạn hãy chắc chắn terminal đang mở tại thư mục chứa file model.py")
    exit()

# 2. Gộp 2 file lại thành 1
print("2. Đang xử lý và gộp dữ liệu...")
exercise_data = pd.concat([exercise, calories['Calories']], axis=1)

# Xóa cột User_ID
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