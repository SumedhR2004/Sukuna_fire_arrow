import cv2
import mediapipe as mp
import numpy as np
import threading
import time
from smoothing import LandmarkSmoother

class HandTracker:
    def __init__(self, static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5, use_smoothing=True):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.use_smoothing = use_smoothing
        self.smoother = LandmarkSmoother() if use_smoothing else None
        
        # Threading support
        self.frame = None
        self.results = None
        self.stopped = False
        self.lock = threading.Lock()
        self.hands_data = []

    def start(self):
        """Starts the background thread for hand tracking."""
        threading.Thread(target=self._update, args=(), daemon=True).start()
        return self

    def _adjust_brightness(self, img):
        """Preprocesses image to boost visibility in dark environments."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        avg_v = np.mean(v)
        if avg_v < 80: 
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            v = clahe.apply(v)
            
        final_hsv = cv2.merge((h, s, v))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

    def _update(self):
        """Internal thread loop."""
        while not self.stopped:
            if self.frame is not None:
                # Process the frame
                processed_img = self._adjust_brightness(self.frame)
                img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
                
                results = self.hands.process(img_rgb)
                
                temp_hands_data = []
                if results.multi_hand_landmarks:
                    h, w, _ = self.frame.shape
                    for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                        lm_list = []
                        label = handedness.classification[0].label
                        
                        for id, lm in enumerate(hand_landmarks.landmark):
                            cx, cy, cz = lm.x * w, lm.y * h, lm.z
                            
                            if self.use_smoothing:
                                cx, cy, cz = self.smoother.smooth(label, id, cx, cy, cz)
                            
                            lm_list.append([id, int(cx), int(cy), cz])
                        
                        temp_hands_data.append({
                            'label': label,
                            'lmList': lm_list
                        })
                
                with self.lock:
                    self.hands_data = temp_hands_data
                    self.results = results
            
            time.sleep(0.001)

    def update_frame(self, frame):
        """Sets the latest frame to be processed by the background thread."""
        self.frame = frame

    def get_hands(self):
        """Returns the latest processed hands data."""
        with self.lock:
            return self.hands_data

    def stop(self):
        self.stopped = True

    def find_hands(self, img, draw=True):
        """Original synchronous method (for backward compatibility)."""
        processed_img = self._adjust_brightness(img)
        img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        
        hands_data = []
        if self.results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(self.results.multi_hand_landmarks, self.results.multi_handedness):
                if draw:
                    self.mp_draw.draw_landmarks(img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                h, w, c = img.shape
                lm_list = []
                label = handedness.classification[0].label
                for id, lm in enumerate(hand_landmarks.landmark):
                    cx, cy, cz = lm.x * w, lm.y * h, lm.z
                    if self.use_smoothing:
                        cx, cy, cz = self.smoother.smooth(label, id, cx, cy, cz)
                    lm_list.append([id, int(cx), int(cy), cz])
                
                hands_data.append({'label': label, 'lmList': lm_list})

        return img, hands_data
