import sys
import cv2
import time
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QFileDialog, QMessageBox)
from PyQt5.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from pygame import mixer
import numpy as np
from detection import DrowsinessDetector
from email_alerts import EmailAlert

mixer.init()

class WebcamThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    
    def __init__(self):
        super().__init__()
        self.running = False
        self.cap = None
        
    def run(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.running = True
        
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame_ready.emit(frame)
    
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.wait()

class DrowsinessApp(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.detector = DrowsinessDetector('models/drowsiness_hybrid_quantum_legacy.h5', 'shape_predictor_68_face_landmarks.dat')
        self.email_alert = EmailAlert()
        
        self.webcam_thread = None
        self.is_webcam_active = False
        
        self.closed_eye_start_time = None
        self.alert_sent = False
        self.beep_playing = False
        self.beep_start_time = None
        
        try:
            mixer.music.load('siren.mp3')
        except:
            pass
        
        self.initUI()
    
    def initUI(self):
        self.setWindowTitle('Driver Drowsiness Detection System')
        self.setGeometry(100, 100, 1000, 700)
        self.setStyleSheet("background-color: 2C3E50;")
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout()
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)
        
        title = QLabel('Driver Drowsiness Detection System')
        title.setFont(QFont('Arial', 24, QFont.Bold))
        title.setStyleSheet("color: #ECF0F1;")
        title.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title)
        
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: #34495E; border: 3px solid #1ABC9C;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("Video Feed")
        main_layout.addWidget(self.video_label, alignment=Qt.AlignCenter)
        
        self.status_label = QLabel('Status: Ready')
        self.status_label.setFont(QFont('Arial', 16))
        self.status_label.setStyleSheet("color: #1ABC9C; padding: 10px;")
        self.status_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.status_label)
        
        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)
        
        self.webcam_btn = QPushButton('Start Webcam')
        self.webcam_btn.setFont(QFont('Arial', 14))
        self.webcam_btn.setStyleSheet("""
            QPushButton {
                background-color: #27AE60;
                color: white;
                padding: 15px 30px;
                border-radius: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
        """)
        self.webcam_btn.clicked.connect(self.toggle_webcam)
        button_layout.addWidget(self.webcam_btn)
        
        upload_btn = QPushButton('Upload Image')
        upload_btn.setFont(QFont('Arial', 14))
        upload_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498DB;
                color: white;
                padding: 15px 30px;
                border-radius: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980B9;
            }
        """)
        upload_btn.clicked.connect(self.upload_image)
        button_layout.addWidget(upload_btn)
        
        main_layout.addLayout(button_layout)
        
        central_widget.setLayout(main_layout)
    
    def toggle_webcam(self):
        if not self.is_webcam_active:
            self.start_webcam()
        else:
            self.stop_webcam()
    
    def start_webcam(self):
        self.is_webcam_active = True
        self.webcam_btn.setText('Stop Webcam')
        self.webcam_btn.setStyleSheet("""
            QPushButton {
                background-color: #E74C3C;
                color: white;
                padding: 15px 30px;
                border-radius: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #C0392B;
            }
        """)
        
        self.webcam_thread = WebcamThread()
        self.webcam_thread.frame_ready.connect(self.process_frame)
        self.webcam_thread.start()
    
    def stop_webcam(self):
        self.is_webcam_active = False
        self.webcam_btn.setText('Start Webcam')
        self.webcam_btn.setStyleSheet("""
            QPushButton {
                background-color: #27AE60;
                color: white;
                padding: 15px 30px;
                border-radius: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
        """)
        
        if self.webcam_thread:
            self.webcam_thread.stop()
        
        self.stop_beep()
        self.closed_eye_start_time = None
        self.alert_sent = False
        self.video_label.clear()
        self.video_label.setText("Video Feed")
        self.status_label.setText('Status: Ready')
        self.status_label.setStyleSheet("color: #1ABC9C; padding: 10px;")
    
    def process_frame(self, frame):
        small_frame = cv2.resize(frame, (320, 240))
        result = self.detector.predict_frame(small_frame)
        
        if result is None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            self.video_label.setPixmap(pixmap.scaled(640, 480, Qt.KeepAspectRatio))
            self.status_label.setText('No face detected')
            self.status_label.setStyleSheet("color: #F39C12; padding: 10px;")
            return
        
        current_time = time.time()
        
        if not result['is_open']:
            if self.closed_eye_start_time is None:
                self.closed_eye_start_time = current_time
                self.start_beep()
            
            elapsed_time = current_time - self.closed_eye_start_time
            
            if elapsed_time >= 2.0 and not self.alert_sent:
                self.email_alert.send_alert()
                self.alert_sent = True
            
            if self.beep_playing and (current_time - self.beep_start_time >= 5):
                self.stop_beep()
            
            status_text = f'⚠️ EYES CLOSED - {result["confidence"]*100:.1f}% | Alert in: {max(0, 2-elapsed_time):.1f}s'
            color = "#E74C3C"
            
            cv2.putText(frame, "EYES CLOSED!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 0, 255), 3)
        else:
            self.closed_eye_start_time = None
            self.alert_sent = False
            self.stop_beep()
            
            status_text = f'✓ EYES OPEN - {result["confidence"]*100:.1f}%'
            color = "#1ABC9C"
            
            cv2.putText(frame, "EYES OPEN", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 3)
        
        self.status_label.setText(status_text)
        self.status_label.setStyleSheet(f"color: {color}; padding: 10px; font-weight: bold;")
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.video_label.setPixmap(pixmap.scaled(640, 480, Qt.KeepAspectRatio))
    
    def start_beep(self):
        if not self.beep_playing:
            self.beep_playing = True
            self.beep_start_time = time.time()
            try:
                mixer.music.play(-1)
            except:
                pass
    
    def stop_beep(self):
        if self.beep_playing:
            self.beep_playing = False
            try:
                mixer.music.stop()
            except:
                pass
    
    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Image Files (*.png *.jpg *.jpeg)"
        )
        
        if file_path:
            result = self.detector.predict_upload(file_path)
            
            image = cv2.imread(file_path)
            image = cv2.resize(image, (640, 480))
            
            if not result['is_open']:
                status = "⚠️ EYES CLOSED"
                color = (0, 0, 255)
                cv2.putText(image, "EYES CLOSED!", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            else:
                status = "✓ EYES OPEN"
                color = (0, 255, 0)
                cv2.putText(image, "EYES OPEN", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            self.video_label.setPixmap(pixmap)
            
            self.status_label.setText(f'{status} - Confidence: {result["confidence"]*100:.1f}%')
            
            QMessageBox.information(
                self, "Detection Result",
                f"Result: {result['label']}\nConfidence: {result['confidence']*100:.1f}%"
            )
    
    def closeEvent(self, event):
        self.stop_webcam()
        self.stop_beep()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = DrowsinessApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()