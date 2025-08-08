import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential,model_from_json
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

plants=['Potato__Early_blight','Potato__healthy',
        'Potato__Late_blight','Tomato_Early_blight',
        'Tomato_healthy','Tomato_Leaf_Mold']
X=[]
Y=[]
for idx, plant in enumerate(plants):
    plant_path=os.path.join('Dataset',plant)
    for img_name in os.listdir(plant_path):
X=np.array(X)
Y=np.array(Y)

if not os.path.exists("model"):
    os.makedirs("model")
np.save("model/myimg_data.npy", X)

np.save("model/myimg_data.npy", Y)

X=X.astype('float32')/255.0
Y=to_categorical(Y, num_classes=len(plants))

indices=np.arange(X.shape[0])
np.random.shuffle(indices)
X=X[indices]
Y=Y[indices]

model=Sequential()
model.add(Conv2D(32, (3,3),activation='relu', input_shape))