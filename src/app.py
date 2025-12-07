from flask import Flask, render_template, request
import numpy as np
import pickle
import csv
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load model
model = pickle.load(open('model.pkl', 'rb'))


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        gender = int(request.form['gender'])
        age = int(request.form['age'])
        height = float(request.form['height'])
        weight = float(request.form['weight'])
        duration = float(request.form['duration'])
        heart_rate = float(request.form['heart_rate'])
        body_temp = float(request.form['body_temp'])

        features = np.array([[gender, age, height, weight, duration, heart_rate, body_temp]])
        prediction = model.predict(features)
        result = round(prediction[0], 2)

        # ---- GHI DỮ LIỆU VÀO CSV ĐÚNG CHUẨN ----
        # exercise.csv header: User_ID,Gender,Age,Height,Weight,Duration,Heart_Rate,Body_Temp
        # calories.csv header: User_ID,Calories
        # Tạo user_id mới dựa trên thời gian để tránh xung đột
        import time
        user_id = int(time.time() * 1000) % (10**10)

        # Frontend gửi gender dưới dạng '0' (Nam) hoặc '1' (Nữ)
        gender_str = 'male' if int(gender) == 0 else 'female'

        ex_row = [user_id, gender_str, age, height, weight, duration, heart_rate, body_temp]
        cal_row = [user_id, result]

        # Ghi vào exercise.csv (8 cột)
        with open("Data/exercise.csv", "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(ex_row)

        # Ghi vào calories.csv (2 cột)
        with open("Data/calories.csv", "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(cal_row)

        return render_template("index.html",
                               prediction_text=f"Lượng Calo tiêu thụ là: {result} calo")

    except Exception as e:
        return render_template("index.html",
                               prediction_text=f"❌ Lỗi: {str(e)}")


# -----------------------------
# 🚀  ROUTE HUẤN LUYỆN LẠI
# -----------------------------
@app.route('/retrain', methods=['POST'])
def retrain():
    try:
        # Đọc cả 2 file và gộp giống cách trong model.py (an toàn hơn)
        try:
            exercise = pd.read_csv('Data/exercise.csv')
            calories = pd.read_csv('Data/calories.csv')
        except pd.errors.ParserError:
            # Fallback: bỏ qua dòng hỏng
            exercise = pd.read_csv('Data/exercise.csv', engine='python', on_bad_lines='skip')
            calories = pd.read_csv('Data/calories.csv', engine='python', on_bad_lines='skip')

        # Gộp theo User_ID để đảm bảo ghép đúng hàng
        df = pd.merge(exercise, calories, on='User_ID', how='inner')
        if 'User_ID' in df.columns:
            df.drop(columns=['User_ID'], inplace=True)

        # Chuyển Gender text -> số nếu cần
        if df['Gender'].dtype == object:
            df['Gender'] = df['Gender'].replace({'male': 0, 'female': 1})

        # Chuẩn bị X/y
        X = df.drop(columns=['Calories'])
        y = df['Calories']

        new_model = LinearRegression()
        new_model.fit(X, y)

        pickle.dump(new_model, open("model.pkl", "wb"))

        global model
        model = new_model

        return render_template("index.html",
                               train_message="🎉 Mô hình đã huấn luyện lại thành công!")

    except Exception as e:
        return render_template("index.html",
                               train_message=f"❌ Lỗi khi train lại: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
