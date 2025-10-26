# ==========================================
# Development of Map-Matching Algorithm using AI/ML
# to Distinguish Vehicular Movement on Highway & Service Road
# ==========================================

import numpy as np
import pandas as pd
# import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import joblib
# from shapely.geometry import Point, LineString
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import PCA

# --------------------------------------------------
# 1. Synthetic GPS Data Simulation
# --------------------------------------------------
def simulate_gps_data(num_points=5000):
    np.random.seed(42)
    # Random coordinates near Mysore–Bangalore highway corridor
    lat = 12.9 + np.random.rand(num_points) * 0.5
    lon = 77.3 + np.random.rand(num_points) * 0.5
    speed = np.random.normal(45, 15, num_points)  # km/h
    accel = np.random.normal(1.5, 0.5, num_points)
    heading = np.random.randint(0, 360, num_points)
    
    # Assign random class labels for demo
    road_type = np.random.choice(['Highway', 'ServiceRoad'], size=num_points, p=[0.6, 0.4])
    
    return pd.DataFrame({
        'latitude': lat,
        'longitude': lon,
        'speed': speed,
        'acceleration': accel,
        'heading': heading,
        'road_type': road_type
    })

gps_data = simulate_gps_data()
print("Sample Data:\n", gps_data.head())

# --------------------------------------------------
# 2. Feature Engineering
# --------------------------------------------------
def feature_engineering(df):
    df['speed_variation'] = df['speed'].rolling(window=5).std().fillna(0)
    df['accel_ratio'] = df['acceleration'] / (df['speed'] + 1e-5)
    df['turning_angle'] = np.abs(np.gradient(df['heading']))
    df['spatial_density'] = np.random.uniform(0, 1, len(df))  # proxy for urban vs open area
    return df

gps_data = feature_engineering(gps_data)

# --------------------------------------------------
# 3. Preprocessing
# --------------------------------------------------
encoder = LabelEncoder()
gps_data['road_label'] = encoder.fit_transform(gps_data['road_type'])

X = gps_data[['speed', 'acceleration', 'speed_variation', 'accel_ratio', 'turning_angle', 'spatial_density']]
y = gps_data['road_label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --------------------------------------------------
# 4. Dimensionality Reduction (for feature optimization)
# --------------------------------------------------
pca = PCA(n_components=3)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# --------------------------------------------------
# 5. ML Model (Random Forest + Neural Network Ensemble)
# --------------------------------------------------
rf_model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
rf_model.fit(X_train_pca, y_train)

# Neural Network (secondary layer)
nn_model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(3,)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Combine Random Forest outputs as meta-features
rf_preds_train = rf_model.predict_proba(X_train_pca)[:, 1].reshape(-1, 1)
rf_preds_test = rf_model.predict_proba(X_test_pca)[:, 1].reshape(-1, 1)

# Train the Neural Network
nn_model.fit(rf_preds_train, y_train, epochs=15, batch_size=32, verbose=0)

# --------------------------------------------------
# 6. Evaluation
# --------------------------------------------------
nn_preds = (nn_model.predict(rf_preds_test) > 0.5).astype(int)

print("\nClassification Report:\n")
print(classification_report(y_test, nn_preds, target_names=encoder.classes_))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, nn_preds))

# --------------------------------------------------
# 7. Save Models for Deployment
# --------------------------------------------------
joblib.dump(rf_model, 'rf_map_match_model.pkl')
nn_model.save('nn_map_match_model.h5')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(encoder, 'encoder.pkl')
print("\n✅ Model artifacts saved successfully.")

# --------------------------------------------------
# 8. Visualization
# --------------------------------------------------
sns.set(style="whitegrid")
plt.figure(figsize=(8, 6))
sns.scatterplot(data=gps_data.sample(1000),
                x='speed', y='acceleration',
                hue='road_type', palette='coolwarm', alpha=0.7)
plt.title('Feature Distribution: Highway vs Service Road')
plt.xlabel('Speed (km/h)')
plt.ylabel('Acceleration (m/s²)')
plt.show()
