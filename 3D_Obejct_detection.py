import cv2
import PIL
import urllib
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils

def url_to_array(url):
    try:
        req = urllib.request.urlopen(url)
        arr = np.array(bytearray(req.read()), dtype=np.int8)
        arr = cv2.imdecode(arr, -1)
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return arr
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

mug = 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/45/A_small_cup_of_coffee.JPG/800px-A_small_cup_of_coffee.JPG'
mug = url_to_array(mug)

if mug is None:
    exit("Image could not be loaded. Exiting.")

objectron = mp_objectron.Objectron(
    static_image_mode=True,
    max_num_objects=5,
    min_detection_confidence=0.2,
    model_name='Cup')

# Inference
results = objectron.process(mug)

if not results.detected_objects:
    print(f'No box landmarks detected.')

annotated_image = mug.copy()
for detected_object in results.detected_objects:
    # Drawing landmarks
    mp_drawing.draw_landmarks(annotated_image,
                              detected_object.landmarks_2d,
                              mp_objectron.BOX_CONNECTIONS)

    mp_drawing.draw_axis(annotated_image,
                         detected_object.rotation,
                         detected_object.translation)

# RESULT
fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(annotated_image)
ax.axis('off')
plt.show()
