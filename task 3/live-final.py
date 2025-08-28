"""
Live Camera Object Detection with Voice Announcements
- Real-time detection using laptop camera
- 3-second delay between new detections
- Voice announcements using pyttsx3
- Press 'q' to quit
"""

import cv2
import time
from ultralytics import YOLO
import pyttsx3


class LiveObjectDetector:
    def __init__(self, model_path, confidence_threshold=0.75):  # Increased confidence
        """Initialize the live detector"""
        print("🚀 Initializing Live Object Detector...")

        # Load YOLO model
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

        # Detection timing
        self.last_detection_time = 0
        self.detection_delay = 3.0  # 3 seconds delay
        self.last_announced_objects = set()

        # Test voice immediately
        self.test_voice()

        print("✅ Detector initialized successfully!")
        print(f"🎯 Confidence threshold: confidence_threshold (higher = more accurate)")

    def test_voice(self):
        """Test voice functionality immediately"""
        print("🔊 Testing voice system...")
        try:
            engine = pyttsx3.init()
            engine.say("Voice test successful")
            engine.runAndWait()
            engine.stop()
            print("✅ Voice system working!")
        except Exception as e:
            print(f"❌ Voice test failed: {e}")

    def speak_now(self, message):
        """Immediate voice announcement (blocking)"""
        try:
            print(f"🔊 Speaking: {message}")
            engine = pyttsx3.init()

            # Configure voice settings
            voices = engine.getProperty('voices')
            if voices and len(voices) > 0:
                # Try to use first available voice
                engine.setProperty('voice', voices[0].id)

            engine.setProperty('rate', 150)  # Slower speech
            engine.setProperty('volume', 1.0)  # Max volume

            engine.say(message)
            engine.runAndWait()
            engine.stop()

            # Force cleanup
            del engine
            print("✅ Speech completed")

        except Exception as e:
            print(f"❌ Speech failed: {e}")
            # Fallback: Try Windows SAPI directly
            try:
                import os
                os.system(
                    f'powershell -Command "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak(\'{message}\')"')
                print("✅ Fallback speech completed")
            except:
                print("❌ All speech methods failed")

    def announce_objects(self, detected_objects):
        """Voice announcement (now using direct/blocking approach)"""
        if not detected_objects:
            return

        # Create announcement message
        if len(detected_objects) == 1:
            message = f"I can see a {detected_objects[0]}"
        elif len(detected_objects) == 2:
            message = f"I can see a {detected_objects[0]} and a {detected_objects[1]}"
        else:
            message = f"I can see {len(detected_objects)} objects"

        # Direct speech (blocking but more reliable)
        self.speak_now(message)

    def process_detections(self, results):
        """Process YOLO detection results with improved filtering"""
        current_time = time.time()
        detected_objects = []

        # Extract high-confidence detections
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf)
                if confidence >= self.confidence_threshold:
                    class_id = int(box.cls)
                    class_name = self.model.names[class_id]

                    # Add confidence info for debugging
                    print(f"🔍 Detected: {class_name} ({confidence:.3f})")
                    detected_objects.append(class_name)

        # Remove duplicates while preserving order
        unique_objects = list(dict.fromkeys(detected_objects))

        # Check if enough time has passed and objects have changed
        current_objects_set = set(unique_objects)
        time_elapsed = current_time - self.last_detection_time

        if (time_elapsed >= self.detection_delay and
                current_objects_set != self.last_announced_objects and
                len(unique_objects) > 0):
            print(f"📢 Announcing change: {unique_objects}")
            self.announce_objects(unique_objects)
            self.last_detection_time = current_time
            self.last_announced_objects = current_objects_set.copy()

        return unique_objects

    def draw_detections(self, frame, results):
        """Draw bounding boxes and labels on frame"""
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf)
                if confidence >= self.confidence_threshold:
                    # Get box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    class_id = int(box.cls)
                    class_name = self.model.names[class_id]

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Draw label with confidence
                    label = f"{class_name}: {confidence:.2f}"
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

                    # Background for label
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                                  (x1 + label_size[0], y1), (0, 255, 0), -1)

                    # Text label
                    cv2.putText(frame, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        return frame

    def run(self):
        """Main detection loop"""
        # Initialize camera
        print("📹 Starting camera...")
        cap = cv2.VideoCapture(0)  # Use default camera

        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return

        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("✅ Camera started successfully!")
        print("\n🎯 Live Detection Active!")
        print("📝 Instructions:")
        print("   - Point camera at objects")
        print("   - Detections announced every 3 seconds")
        print("   - Press 'q' to quit")
        print("-" * 50)

        # Welcome message
        self.speak_now("Live object detection started")

        frame_count = 0
        fps_start_time = time.time()
        fps = 0.0  # Initialize fps variable
        detected_objects = []  # Initialize detected_objects

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error reading from camera")
                    break

                # Flip frame horizontally (mirror effect)
                frame = cv2.flip(frame, 1)

                # Run detection every few frames for performance
                if frame_count % 3 == 0:  # Process every 3rd frame
                    results = self.model.predict(frame, verbose=False, conf=self.confidence_threshold)
                    detected_objects = self.process_detections(results)
                    frame = self.draw_detections(frame, results)

                # Calculate and display FPS
                frame_count += 1
                if frame_count % 30 == 0:  # Update FPS every 30 frames
                    fps_end_time = time.time()
                    fps = 30 / (fps_end_time - fps_start_time)
                    fps_start_time = fps_end_time

                # Add FPS and detection info to frame
                info_text = f"FPS: {fps:.1f} | Objects: {len(detected_objects)}"
                cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Add detection delay info
                time_since_last = time.time() - self.last_detection_time
                if time_since_last < self.detection_delay:
                    remaining = self.detection_delay - time_since_last
                    delay_text = f"Next announcement in: {remaining:.1f}s"
                    cv2.putText(frame, delay_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                # Display frame
                cv2.imshow('Live Object Detection', frame)

                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n👋 Stopping detection...")
                    self.speak_now("Detection stopped")
                    break
                elif key == ord('r'):  # Reset detection delay
                    self.last_detection_time = 0
                    print("🔄 Detection delay reset")

        except KeyboardInterrupt:
            print("\n⏹️ Detection interrupted by user")
            self.speak_now("Detection stopped")

        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Camera and windows closed")


def main():
    """Main function to run the live detector"""
    print("🎯 YOLOv8 Live Object Detection with Voice Announcements")
    print("=" * 60)

    # Configuration - Higher confidence for better accuracy
    model_path = './best.pt'
    confidence_threshold = 0.8  # Increased from 0.6 to 0.8 for better accuracy

    print(f"⚙️ Settings:")
    print(f"   - Model: {model_path}")
    print(f"   - Confidence threshold: {confidence_threshold}")
    print(f"   - Detection delay: 3 seconds")
    print()

    try:
        # Create and run detector
        detector = LiveObjectDetector(model_path, confidence_threshold)
        detector.run()

    except FileNotFoundError:
        print("❌ Error: Model file not found!")
        print(f"   Make sure '{model_path}' exists")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

    print("\n🎉 Thanks for using Live Object Detection!")


if __name__ == "__main__":
    main()