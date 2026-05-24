import cv2
import time
import numpy as np
import random
from hand_tracker import HandTracker
from gesture_engine import GestureEngine, FugaState
from vfx_engine import VFXEngine
from particle_system import ParticleSystem

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # High resolution for cinematic feel
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    ret, frame = cap.read()
    if not ret: return
    h, w, _ = frame.shape
    
    # Initialize components with optimized settings
    tracker = HandTracker(max_num_hands=2, use_smoothing=True).start()
    gestures = GestureEngine()
    vfx = VFXEngine(w, h)
    particles = ParticleSystem(max_particles=4000)
    
    pTime = 0
    
    while True:
        success, frame = cap.read()
        if not success: break
        
        frame = cv2.flip(frame, 1)
        original_frame = frame.copy()
        
        # 1. Update Tracking (Async)
        tracker.update_frame(frame)
        hands_data = tracker.get_hands()
        
        # 2. Gestures
        state = gestures.update(hands_data)
        
        # 3. Render VFX to Heatmap
        heatmap = np.zeros((h, w), dtype=np.uint8)
        
        if state == FugaState.IGNITION and len(hands_data) >= 2:
            h1, h2 = hands_data[0], hands_data[1]
            cx = (h1['lmList'][9][1] + h2['lmList'][9][1]) // 2
            cy = (h1['lmList'][9][2] + h2['lmList'][9][2]) // 2
            vfx.draw_liquid_fire(heatmap, cx, cy, 60, intensity=2.0)
            particles.emit(cx, cy, 0, -2, 40, 10, 30, 20, 0, count=10)
            
        elif state == FugaState.DRAWING:
            front, back = gestures.front_hand, gestures.back_hand
            vfx.draw_arrow_vfx(heatmap, front, back, gestures.draw_dist)
            
            xf, yf = front['lmList'][9][1], front['lmList'][9][2]
            xb, yb = back['lmList'][9][1], back['lmList'][9][2]
            
            # Trail backwards sparks
            v_back_x = (xb - xf) * 0.1
            v_back_y = (yb - yf) * 0.1
            particles.emit(xf, yf, v_back_x, v_back_y, 60, 5, 25, 15, 0, speed_multiplier=1.8, count=20)
            particles.emit(xb, yb, 0, 0, 30, 5, 15, 10, 0, count=8)

        # 4. Particle Update & Render (Optimized)
        particles.update()
        particles.draw(heatmap)

        # 5. Composite (Bloom & Distortion)
        warped_frame = vfx.apply_heat_distortion(original_frame, heatmap)
        bloom = vfx.apply_bloom(heatmap)
        
        # Intense glow composition
        boost = 3.5 if state == FugaState.DRAWING else 2.2
        f_bloom = bloom.astype(np.float32) * boost
        blended = np.clip(warped_frame.astype(np.float32) + f_bloom, 0, 255).astype(np.uint8)
        
        # 6. UI & Metrics
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        
        # Shadow text for better visibility
        cv2.putText(blended, f"FPS: {int(fps)}", (22, 52), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 2)
        cv2.putText(blended, f"FPS: {int(fps)}", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        
        state_names = ["IDLE", "IGNITION", "CHARGING ARROW"]
        curr_name = state_names[state] if state < len(state_names) else "IDLE"
        cv2.putText(blended, f"State: {curr_name}", (20, 90), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
        
        cv2.putText(blended, f"Particles: {particles.active_count}", (20, 130), cv2.FONT_HERSHEY_DUPLEX, 0.7, (200, 200, 200), 1)

        cv2.imshow("FUGA - THE FIRE ARROW (OPTIMIZED)", blended)
        if cv2.waitKey(1) & 0xFF == 27: break

    tracker.stop()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
