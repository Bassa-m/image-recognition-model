# Image Classification Project: Dog vs Rabbit

This is a simple project I created to classify images and differentiate between dogs and rabbits. I trained the model using Teachable Machine and then wrote a script to test it inside Google Colab.

## 📌 About the Project
The main goal of my project is to train a custom model that recognizes dogs and rabbits, then use a basic Python script to load any new image, check it, and print the correct result with the accuracy percentage.

- **Tools Used:** Python / Keras
- **Training Setup:** Google's Teachable Machine
- **Testing Environment:** Google Colab / Notebook script

---

## 📸 Steps I Followed

### 1. Setting Up the Workspace
First, I opened the website and prepared the categories for my project before uploading any images.

![Teachable Interface](teachable_interface.png.png)

### 2. Training and Testing the Model
I uploaded a few sample pictures for both dogs and rabbits, clicked the train button, and tested the model directly on the preview layout to ensure it worked.

![Model Training Success](model_training_success.png.png)

### 3. Running the Code and Output Result
After downloading the model files, I ran my Python code inside Google Colab on a new rabbit image, and it correctly predicted the class with a 97% confidence score.

![Colab Prediction Output](colab_prediction_output.png.png)

---

## 🛠️ Uploaded Repository Files
My repository includes the following main files:
* `keras_model.h5` - My trained model weights file.
* `labels.txt` - A text file holding the class names (Dog / Rabbit).
* `Animal_Recognition.ipynb` - The primary notebook script I used to run the prediction.

---

## 💻 My Source Code

Here is the exact code script I used to process the image and get the outputs:

```python
from keras.models import load_model  
from PIL import Image, ImageOps  
import numpy as np
import tf_keras as tk 

# Disable scientific notation for cleaner output
np.set_printoptions(suppress=True)

# Load my model
model = tk.models.load_model("keras_model.h5", compile=False)

# Load the categories text
class_names = open("labels.txt", "r").readlines()

# Create data array with the correct dimensions
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

# Load my test image
image = Image.open("test.jpg").convert("RGB")

# Resize and crop the image to 224x224 from the center
size = (224, 224)
image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

# Turn the image into a numpy numerical array
image_array = np.asarray(image)

# Normalize the image values
normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

# Put the normalized array inside the data variable
data = normalized_image_array

# Run the prediction
prediction = model.predict(data)
index = np.argmax(prediction)
class_name = class_names[index]
confidence_score = prediction[index]

# Print final outputs
print("Class:", class_name[2:], end="")
print("Confidence Score:", confidence_score)
```

## 🚀 How to Run
1. Make sure all project files are downloaded together in one folder.
2. Install these required packages:
```bash
pip install tensorflow pillow numpy tf_keras
```
