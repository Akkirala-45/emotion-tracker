import os
import time
from datetime import datetime
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from deepface import DeepFace

class EmotionTracker:
    def __init__(self, log_file="emotion_history.csv"):
        self.log_file = log_file
        self.emotions_log = []
        self.timestamps = []
        self._initialize_csv()
        
        # Open hardware webcam capture stream
        self.cap = cv2.VideoCapture(0)
        
        # Configure the live matplotlib dashboard plot
        plt.style.use('dark_background')
        self.fig, self.ax = plt.subplots(figsize=(8, 4))
        self.fig.canvas.manager.set_window_title('📊 Live Mood & Emotion Tracker')

    def _initialize_csv(self):
        """Creates the data log file with structure columns if missing."""
        if not os.path.exists(self.log_file):
            df = pd.DataFrame(columns=["Timestamp", "Dominant_Emotion", "Confidence"])
            df.to_csv(self.log_file, index=False)

    def log_to_file(self, emotion, confidence):
        """Appends active mood logs into the local CSV tracking sheets."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Save to memory array trackers for the dynamic dashboard mapping
        self.timestamps.append(datetime.now().strftime("%H:%M:%S"))
        self.emotions_log.append(emotion)
        
        # Keep only the last 15 entries for a clean dashboard view
        if len(self.timestamps) > 15:
            self.timestamps.pop(0)
            self.emotions_log.pop(0)

        # Write data row to persistent file storage
        df = pd.DataFrame([[timestamp, emotion, confidence]], columns=["Timestamp", "Dominant_Emotion", "Confidence"])
        df.to_csv(self.log_file, mode='a', header=False, index=False)

    def analyze_frame(self):
        """Captures a webcam frame and evaluates facial structures via AI models."""
        ret, frame = self.cap.read()
        if not ret:
            return "No Camera Input", 0, None

        try:
            # Pass frame into DeepFace model (enforce_detection=False handles bad lighting safely)
            analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)
            
            # Extract dominant mood profile weights
            dominant_emotion = analysis[0]['dominant_emotion']
            confidence = round(analysis[0]['emotion'][dominant_emotion], 2)
            
            # Draw visual tracking boxes on the live video feedback popup
            # Find face coordinates for optional overlays
            region = analysis[0]['region']
            cv2.rectangle(frame, (region['x'], region['y']), 
                          (region['x'] + region['w'], region['y'] + region['h']), (0, 255, 0), 2)
            cv2.putText(frame, f"Emotion: {dominant_emotion.upper()}", (region['x'], region['y'] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            return dominant_emotion, confidence, frame
        except Exception:
            return "Scanning...", 0, frame

    def update_dashboard(self, frame_num):
        """Animated frame callback loop that re-draws the live graph statistics."""
        emotion, confidence, video_frame = self.analyze_frame()
        
        if video_frame is not None:
            # Show live camera monitoring preview box
            cv2.imshow('📸 AI Camera Tracker (Press ESC to close)', video_frame)
            if cv2.waitKey(1) & 0xFF == 27: # Check if user hits ESC key
                plt.close()
                return

        # Only map legitimate mood reads into graph paths
        if emotion not in ["Scanning...", "No Camera Input"]:
            self.log_to_file(emotion, confidence)

        # Re-render line maps and visual dashboard bars
        self.ax.clear()
        if self.emotions_log:
            # Map tracking timelines
            self.ax.plot(self.timestamps, self.emotions_log, marker='o', color='#00ffcc', linewidth=2)
            self.ax.set_title(f"Current Mood Identity: {emotion.upper()} ({confidence}%)", fontsize=12, color='#00ffcc')
            self.ax.set_ylabel("Detected Emotion Levels")
            self.ax.set_xlabel("Time (H:M:S)")
            plt.xticks(rotation=45)
            
        self.fig.tight_layout()

    def start(self):
        """Starts the simultaneous camera feed and plotting visualization loops."""
        print("🤖 Initializing Deep Learning Models... Please look directly at your webcam.")
        
        # Trigger functional Matplotlib loop cycles running every 1000 milliseconds
        ani = FuncAnimation(self.fig, self.update_dashboard, interval=1000, cache_frame_data=False)
        plt.show()
        
        # Safely disconnect resources when dashboard window is closed by the user
        self.cap.release()
        cv2.destroyAllWindows()
        print(f"📁 Tracking complete. All data stored safely inside: {os.path.abspath(self.log_file)}")

if __name__ == "__main__":
    tracker = EmotionTracker()
    tracker.start()
