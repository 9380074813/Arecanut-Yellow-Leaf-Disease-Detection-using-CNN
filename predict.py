# predict.py
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import sys


MODEL_PATH = 'models/yld_mobilenetv2.h5'


model = tf.keras.models.load_model(MODEL_PATH)


def predict(img_path):
img = image.load_img(img_path, target_size=(224,224))
arr = image.img_to_array(img) / 255.0
arr = np.expand_dims(arr, axis=0)
preds = model.predict(arr)
class_idx = np.argmax(preds)
confidence = float(np.max(preds))
class_labels = {v:k for k,v in model._get_dependencies().items()} if False else None
# safer: rely on training generator class indices mapping file
# For simplicity assume classes: ['disease','healthy'] OR check filesystem order
# We'll infer class names by sorting folder names alphabetically
import os
base = 'dataset/train'
classes = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base,d))])
label = classes[class_idx]
return label, confidence


if __name__ == '__main__':
if len(sys.argv) < 2:
print('Usage: python predict.py path_to_image')
sys.exit(1)
label, conf = predict(sys.argv[1])
print(f'Prediction: {label} ({conf*100:.2f}%)')