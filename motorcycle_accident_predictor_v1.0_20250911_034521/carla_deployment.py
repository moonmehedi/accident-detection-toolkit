"""
CARLA Motorcycle Accident Prediction - Deployment Script
Generated: 2025-09-11T03:45:21.755175
Model: Random Forest (Class Weights)
"""

import joblib
import numpy as np
import json
import os

class MotorcycleAccidentPredictor:
    def __init__(self, model_path="motorcycle_accident_predictor_v1.0_20250911_034521"):
        """Load trained model for real-time prediction"""
        self.model_path = model_path
        self.model = joblib.load(os.path.join(model_path, "model.pkl"))
        self.scaler = joblib.load(os.path.join(model_path, "scaler.pkl"))
        self.label_encoder = joblib.load(os.path.join(model_path, "label_encoder.pkl"))
        
        # Load metadata
        with open(os.path.join(model_path, "model_metadata.json"), 'r') as f:
            self.metadata = json.load(f)
        
        self.feature_names = self.metadata["feature_names"]
        self.class_names = self.metadata["class_names"]
        
    def extract_sliding_window_features(self, window_data):
        """Extract 15 features from sliding window - same as training"""
        # Import the extract_sliding_window_features function here
        # (Copy from training notebook)
        pass
    
    def predict_realtime(self, sensor_window):
        """
        Real-time prediction for CARLA deployment
        
        Args:
            sensor_window: pandas.DataFrame with 100 rows × sensor columns
                          Columns: ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps, etc.
        
        Returns:
            dict: {
                "prediction": "Normal_Riding|Reckless_Aggressive|Zigzag_Weaving|Accident",
                "confidence": float,
                "probabilities": dict,
                "is_accident": bool,
                "timestamp": str
            }
        """
        # Extract features
        features = self.extract_sliding_window_features(sensor_window)
        
        if features is None:
            return {"prediction": "Error", "confidence": 0.0}
        
        # Convert to array and scale
        feature_array = np.array([[features[col] for col in self.feature_names]])
        feature_scaled = self.scaler.transform(feature_array)
        
        # Predict
        prediction_idx = self.model.predict(feature_scaled)[0]
        probabilities = self.model.predict_proba(feature_scaled)[0]
        
        prediction_class = self.class_names[prediction_idx]
        confidence = probabilities[prediction_idx]
        
        return {
            "prediction": prediction_class,
            "confidence": float(confidence),
            "probabilities": {self.class_names[i]: float(prob) for i, prob in enumerate(probabilities)},
            "is_accident": prediction_class == "Accident",
            "timestamp": str(np.datetime64('now'))
        }

# Example usage for CARLA integration:
# predictor = MotorcycleAccidentPredictor()
# result = predictor.predict_realtime(sensor_window_dataframe)
# if result["is_accident"]:
#     print(f"ACCIDENT DETECTED! Confidence: {result['confidence']:.2f}")
