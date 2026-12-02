import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
import matplotlib.pyplot as plt
import os

np.random.seed(42)
hours = np.random.uniform(0, 12, 30)          # часы подготовки студентов
grade = 40 + 5 * hours + np.random.normal(0, 5, 30)  # оценки с шумом

X = hours.reshape(-1, 1)   # признаки должны быть 2D
y = grade                  # целевая переменная

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("Обучающая выборка:", X_train.shape)
print("Тестовая выборка:", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)
print("\nНаклон (k):", round(model.coef_[0], 2))
print("Свободный член (b):", round(model.intercept_, 2))

y_pred = model.predict(X_test)
print("\nПредсказания (первые 3):", np.round(y_pred[:3], 1))
print("Реальные значения (первые 3):", np.round(y_test[:3], 1))

new_hours = np.array([[6.0]])  # новый студент: 6 часов подготовки
print(f"За 6 часов модель обещает: {round(model.predict(new_hours)[0], 1)}")

mae = mean_absolute_error(y_test, y_pred)
print(f"\nMAE: {round(mae, 2)}")
print(f"Модель ошибается в среднем на {round(mae, 1)} балла")

np.random.seed(42)
n = 30
age = np.random.randint(14, 60, n)
minutes = np.random.randint(10, 400, n)
buy = ((age < 35) & (minutes > 120)).astype(int)
flip = np.random.choice(n, 3, replace=False)
buy[flip] = 1 - buy[flip]  # шум: 3 исключения из правила

df = pd.DataFrame({"age": age, "minutes": minutes, "bought": buy})
print("\nБаланс классов:", df["bought"].value_counts().to_dict())

Xk = df[["age", "minutes"]]
yk = df["bought"]
Xk_train, Xk_test, yk_train, yk_test = train_test_split(
    Xk, yk, test_size=0.3, random_state=42, stratify=yk
)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(Xk_train, yk_train)
pred = knn.predict(Xk_test)
accuracy = accuracy_score(yk_test, pred)
print(f"Accuracy kNN: {round(accuracy, 2)}")

new_user = pd.DataFrame({"age": [25], "minutes": [300]})
print(f"Новый пользователь 25 лет, 300 минут -> купит? {knn.predict(new_user)[0]}")

os.makedirs("images", exist_ok=True)
plt.figure(figsize=(7, 4))
plt.scatter(X_train[:, 0], y_train, label="Обучающие данные")
plt.scatter(X_test[:, 0], y_test, color="red", label="Тестовые данные")
xs = np.linspace(0, 12, 100)
plt.plot(xs, model.intercept_ + model.coef_[0] * xs, "g-", label="Линия регрессии")
plt.xlabel("Часы подготовки")
plt.ylabel("Оценка")
plt.title("Линейная регрессия: часы -> оценка")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("images/regression.png", dpi=150, bbox_inches="tight")
print("\nГрафик сохранён в images/regression.png")