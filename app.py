import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# =====================================
# MEMBACA DATASET
# =====================================
df = pd.read_csv("DATA KECIL BBM DONE.csv", sep=";")

# Menghapus spasi tersembunyi pada nama kolom
df.columns = df.columns.str.strip()

# Menampilkan nama kolom
print("===== NAMA KOLOM =====")
print(df.columns)

# Menampilkan 5 data pertama
print("\n===== 5 DATA PERTAMA =====")
print(df.head())

# =====================================
# MENGUBAH FuelType MENJADI ANGKA
# =====================================
encoder = LabelEncoder()
df["FuelType"] = encoder.fit_transform(df["FuelType"])

# =====================================
# MENENTUKAN VARIABEL X DAN Y
# =====================================
X = df[["EngineSize_L", "Cylinders", "FuelType"]]
y = df["Comb_L100km"]

# =====================================
# MEMBAGI DATA TRAINING DAN TESTING
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# MEMBUAT MODEL REGRESI LINEAR BERGANDA
# =====================================
model = LinearRegression()
model.fit(X_train, y_train)

# =====================================
# MELAKUKAN PREDIKSI
# =====================================
y_pred = model.predict(X_test)

# =====================================
# EVALUASI MODEL
# =====================================
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== HASIL MODEL =====")
print("MAE :", round(mae, 2))
print("R² Score :", round(r2, 2))

# =====================================
# CONTOH PREDIKSI DATA BARU
# =====================================
contoh_data = pd.DataFrame({
    "EngineSize_L": [2.0],
    "Cylinders": [4],
    "FuelType": [encoder.transform(["X"])[0]]
})

hasil_prediksi = model.predict(contoh_data)

print("\n===== CONTOH PREDIKSI =====")
print("Perkiraan konsumsi BBM:", round(hasil_prediksi[0], 2), "L/100km")