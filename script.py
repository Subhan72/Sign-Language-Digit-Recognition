import os
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, roc_auc_score
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, regularizers, utils, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2

DATA_DIR = 'Dataset'
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 50
DROPOUT_RATE = 0.5
L2_LAMBDA = 0.0
PATIENCE = 10
TRAIN_SPLIT = 0.8
IMG_SIZE = (64, 64)
RANDOM_STATE = 42

classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
image_paths = []
labels = []
for cls in classes:
    files = glob(os.path.join(DATA_DIR, cls, '*.jpg'))
    for f in files:
        image_paths.append(f)
        labels.append(cls)
image_paths = np.array(image_paths)
labels = np.array(labels)

lb = LabelBinarizer()
y = lb.fit_transform(labels)

X = []
for p in image_paths:
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype('float32')
    mean = img.mean()
    std = img.std() if img.std() > 1e-6 else 1.0
    img = (img - mean) / std
    img = np.expand_dims(img, -1)
    X.append(img)
X = np.array(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=TRAIN_SPLIT, random_state=RANDOM_STATE, stratify=y)

train_datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1)
train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

def build_model(input_shape, num_classes, dropout_rate, l2_lambda, learning_rate):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3,3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(l2_lambda), input_shape=input_shape))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(l2_lambda)))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(l2_lambda)))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(l2_lambda)))
    model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(num_classes, activation='softmax'))
    opt = optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_model(X_train.shape[1:], y_train.shape[1], DROPOUT_RATE, L2_LAMBDA, LEARNING_RATE)

es = callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
mc = callbacks.ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True)

history = model.fit(train_generator, epochs=EPOCHS, validation_data=(X_test, y_test), callbacks=[es, mc])

y_pred_proba = model.predict(X_test)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred)
acc = accuracy_score(y_true, y_pred)
precision_macro = precision_score(y_true, y_pred, average='macro')
recall_macro = recall_score(y_true, y_pred, average='macro')
try:
    auc_ovr = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
except Exception:
    auc_ovr = None

os.makedirs('results', exist_ok=True)
plt.figure()
plt.imshow(cm, cmap='viridis')
plt.title('Confusion Matrix')
plt.colorbar()
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig('results/confusion_matrix.png')
plt.close()

plt.figure()
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title('Training History')
plt.savefig('results/training_history.png')
plt.close()

sample_idxs = np.random.choice(len(X_test), size=9, replace=False)
fig, axs = plt.subplots(3,3, figsize=(6,6))
for i, ax in enumerate(axs.flatten()):
    img = X_test[sample_idxs[i]].squeeze()
    ax.imshow(img, cmap='gray')
    ax.set_title(f'True:{lb.classes_[y_true[sample_idxs[i]]]} Pred:{lb.classes_[y_pred[sample_idxs[i]]]}')
    ax.axis('off')
plt.tight_layout()
plt.savefig('results/sample_predictions.png')
plt.close()

with open('results/metrics.txt', 'w') as f:
    f.write(f'Accuracy: {acc}\n')
    f.write(f'Precision (macro): {precision_macro}\n')
    f.write(f'Recall (macro): {recall_macro}\n')
    f.write(f'AUC-OVR: {auc_ovr}\n')

print('Training finished. Results saved in the results/ folder.')
