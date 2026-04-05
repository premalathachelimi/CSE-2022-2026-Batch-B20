import cv2
import numpy as np
from PIL import Image
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow import keras
    import pennylane as qml
except:
    pass

import mediapipe as mp

class DrowsinessDetector:
    def __init__(self, model_path, predictor_path=None):
        self.IMG_SIZE = 64
        self.model = None

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        if os.path.exists(model_path):
            try:
                quantum_circuit = self.create_quantum_circuit()
                QuantumLayer = self.create_quantum_layer(quantum_circuit)

                self.model = keras.models.load_model(
                    model_path,
                    custom_objects={'QuantumLayer': QuantumLayer},
                    compile=False
                )
                print(f"Quantum model loaded: {model_path}")
            except Exception as e:
                print(f"Failed to load quantum model: {e}")

    def create_quantum_circuit(self):
        dev = qml.device('default.qubit', wires=4)

        @qml.qnode(dev, interface='tf')
        def quantum_circuit(inputs, weights):
            for i in range(4):
                qml.RY(inputs[i], wires=i)

            for i in range(4):
                qml.RZ(weights[i], wires=i)

            for i in range(3):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[3, 0])

            for i in range(4):
                qml.RY(weights[4 + i], wires=i)

            for i in range(3):
                qml.CNOT(wires=[i, i + 1])

            return [qml.expval(qml.PauliZ(i)) for i in range(4)]

        return quantum_circuit

    def create_quantum_layer(self, quantum_circuit):
        @keras.utils.register_keras_serializable(package='Custom', name='QuantumLayer')
        class QuantumLayer(keras.layers.Layer):
            def __init__(self, n_qubits=4, **kwargs):
                super(QuantumLayer, self).__init__(**kwargs)
                self.n_qubits = n_qubits

            def build(self, input_shape):
                self.weights_var = self.add_weight(
                    name="quantum_weights",
                    shape=(2 * self.n_qubits,),
                    initializer=keras.initializers.RandomUniform(0, 2 * 3.14159),
                    trainable=True,
                    dtype=tf.float32
                )
                super(QuantumLayer, self).build(input_shape)

            def call(self, inputs):
                def process_single(x):
                    x_float32 = tf.cast(x, tf.float32)
                    weights_float32 = tf.cast(self.weights_var, tf.float32)
                    result = quantum_circuit(x_float32, weights_float32)
                    result_tensor = tf.stack(result)
                    return tf.cast(result_tensor, tf.float32)

                return tf.map_fn(process_single, inputs, dtype=tf.float32)

            def get_config(self):
                config = super().get_config()
                config.update({"n_qubits": self.n_qubits})
                return config

        return QuantumLayer

    def eye_aspect_ratio(self, eye):
        A = np.linalg.norm(eye[1] - eye[5])
        B = np.linalg.norm(eye[2] - eye[4])
        C = np.linalg.norm(eye[0] - eye[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def detect_eyes_mediapipe(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]

        # Left eye landmark indices for MediaPipe
        left_eye = np.array([
            (landmarks[33].x * w,  landmarks[33].y * h),
            (landmarks[160].x * w, landmarks[160].y * h),
            (landmarks[158].x * w, landmarks[158].y * h),
            (landmarks[133].x * w, landmarks[133].y * h),
            (landmarks[153].x * w, landmarks[153].y * h),
            (landmarks[144].x * w, landmarks[144].y * h),
        ])

        # Right eye landmark indices for MediaPipe
        right_eye = np.array([
            (landmarks[362].x * w, landmarks[362].y * h),
            (landmarks[385].x * w, landmarks[385].y * h),
            (landmarks[387].x * w, landmarks[387].y * h),
            (landmarks[263].x * w, landmarks[263].y * h),
            (landmarks[373].x * w, landmarks[373].y * h),
            (landmarks[380].x * w, landmarks[380].y * h),
        ])

        left_ear = self.eye_aspect_ratio(left_eye)
        right_ear = self.eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        is_open = ear > 0.25
        confidence = ear / 0.4 if is_open else (0.25 - ear) / 0.25
        confidence = min(max(confidence, 0.0), 1.0)

        return {
            'is_open': bool(is_open),
            'confidence': float(confidence),
            'label': 'Open' if is_open else 'Closed',
            'raw_prediction': float(ear)
        }

    def predict_with_eye_cascade(self, image):
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))

            if len(eyes) == 0:
                return None

            is_open = len(eyes) >= 1
            confidence = min(0.5 + len(eyes) * 0.2, 0.95)

            return {
                'is_open': bool(is_open),
                'confidence': float(confidence),
                'label': 'Open' if is_open else 'Closed',
                'raw_prediction': float(confidence)
            }
        except Exception as e:
            print(f"Cascade error: {e}")
            return None

    def predict_by_intensity(self, image_path):
        try:
            img = np.array(Image.open(image_path).convert('L').resize((64, 64)))
            img_norm = img / 255.0

            std_dev = float(np.std(img_norm))
            mean_val = float(np.mean(img_norm))

            is_open = std_dev > 0.15 and mean_val > 0.3
            confidence = min(max(std_dev * 2, 0.5), 0.95)

            return {
                'is_open': bool(is_open),
                'confidence': float(confidence),
                'label': 'Open' if is_open else 'Closed',
                'raw_prediction': float(std_dev)
            }
        except Exception as e:
            print(f"Intensity prediction error: {e}")
            return {'is_open': True, 'confidence': 0.0, 'label': f'Error: {str(e)}', 'raw_prediction': 0.5}

    def preprocess_image(self, image):
        if isinstance(image, str):
            img = np.array(Image.open(image).convert('L').resize((self.IMG_SIZE, self.IMG_SIZE)))
        else:
            img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, (self.IMG_SIZE, self.IMG_SIZE))

        img = img / 255.0
        img = np.expand_dims(img, axis=-1)
        img = np.expand_dims(img, axis=0)

        return img.astype(np.float32)

    def predict_upload(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return {'is_open': True, 'confidence': 0.0, 'label': 'Could not read image', 'raw_prediction': 0.5}

        # First try MediaPipe with full face detection
        mediapipe_result = self.detect_eyes_mediapipe(image)
        if mediapipe_result is not None:
            return mediapipe_result

        # If no full face found, try Haar Cascade eye detection
        cascade_result = self.predict_with_eye_cascade(image)
        if cascade_result is not None:
            return cascade_result

        # Final fallback: use pixel intensity
        return self.predict_by_intensity(image_path)

    def predict_frame(self, frame):
        return self.detect_eyes_mediapipe(frame)