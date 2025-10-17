import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from PIL import Image
import io

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- 1. Initialize the Flask App ---
app = Flask(__name__)

# --- 2. Load the Trained Keras Model ---
# IMPORTANT: Replace 'your_model.h5' with the path to your actual model file.
try:
    model = tf.keras.models.load_model('your_model.h5')
except (IOError, ImportError) as e:
    print("Error loading model. Make sure 'your_model.h5' exists and is a valid Keras model file.")
    # You might want to exit or handle this more gracefully
    model = None 

# --- 3. Define Model-Specific Configuration ---
# IMPORTANT: Replace these with your model's actual class names and input size.
CLASS_NAMES = ['Bean', 'Bitter_Gourd', 'Bottle_Gourd', 'Brinjal', 'Broccoli', 'Cabbage', 'Capsicum', 'Carrot', 'Cauliflower', 'Cucumber', 'Papaya', 'Potato', 'Pumpkin', 'Radish', 'Tomato']
IMG_SIZE = 224 # The input size your model expects (e.g., 224 for 224x224 images)

# --- 4. Preprocessing Function ---
def preprocess_image(image_bytes):
    """
    Preprocesses the uploaded image to match the model's input requirements.
    """
    try:
        # Open the image using PIL
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        # Resize the image
        img = img.resize((IMG_SIZE, IMG_SIZE))
        # Convert the image to a numpy array
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        # Expand dimensions to create a batch of 1
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None

# --- 5. Define Flask Routes ---

@app.route('/', methods=['GET'])
def index():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the image upload and returns the prediction."""
    if model is None:
        return jsonify({'error': 'Model is not loaded, please check server logs.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    try:
        # Read image bytes from the uploaded file
        image_bytes = file.read()
        
        # Preprocess the image
        processed_image = preprocess_image(image_bytes)
        if processed_image is None:
             return jsonify({'error': 'Could not process the image.'}), 400

        # Make a prediction
        prediction = model.predict(processed_image)
        
        # Get the predicted class and confidence
        predicted_class_index = np.argmax(prediction[0])
        predicted_class_name = CLASS_NAMES[predicted_class_index]
        confidence = float(np.max(prediction[0]))

        # Return the result as JSON
        return jsonify({
            'prediction': predicted_class_name,
            'confidence': confidence
        })

    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return jsonify({'error': f'An internal error occurred: {e}'}), 500

# --- 6. Run the App ---
if __name__ == '__main__':
    # Use threaded=False if you are using Keras/TensorFlow, as they have their own multithreading
    app.run(debug=True, threaded=False)
