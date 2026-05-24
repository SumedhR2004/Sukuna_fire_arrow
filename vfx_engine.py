import cv2
import numpy as np
import math
import random

class VFXEngine:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.lut = self._create_fuga_lut()
        
        # Precompute grids for distortion
        self.base_map_x, self.base_map_y = np.meshgrid(np.arange(w), np.arange(h))
        self.base_map_x = self.base_map_x.astype(np.float32)
        self.base_map_y = self.base_map_y.astype(np.float32)
        
    def _create_fuga_lut(self):
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            if i == 0:
                lut[i, 0] = [0, 0, 0]
            elif i < 60:
                r = i / 60.0
                lut[i, 0] = [0, 0, int(180 * r)] # Deep Red
            elif i < 150:
                r = (i - 60) / 90.0
                lut[i, 0] = [0, int(120 * r), 180 + int(75 * r)] # Orange
            elif i < 225:
                r = (i - 150) / 75.0
                lut[i, 0] = [int(150 * r), 120 + int(135 * r), 255] # Yellow -> White
            elif i < 250:
                r = (i - 225) / 25.0
                lut[i, 0] = [255, 255 - int(50 * r), 255] # White -> Slight Purple
            else:
                lut[i, 0] = [255, 255, 255] # Pure White Core
        return lut

    def draw_liquid_fire(self, layer, cx, cy, radius, intensity=1.0):
        pts = []
        num_points = 24
        for i in range(num_points):
            angle = (i / num_points) * 2 * math.pi
            jitter = random.uniform(-0.4, 0.5) * intensity
            r = radius * (1.0 + jitter)
            x = int(cx + math.cos(angle) * r)
            y = int(cy + math.sin(angle) * r)
            pts.append([x, y])
            
        pts = np.array(pts, np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(layer, [pts], 255)

    def draw_arrow_vfx(self, layer, front, back, dist):
        """Draws a sharp, blade-like fire arrow with cursed energy highlights."""
        xf, yf = front['lmList'][9][1], front['lmList'][9][2]
        xb, yb = back['lmList'][9][1], back['lmList'][9][2]
        
        dx = xf - xb
        dy = yf - yb
        angle = math.atan2(dy, dx)
        
        # 1. Back Hand (Nock)
        self.draw_liquid_fire(layer, xb, yb, 30)
        
        # 2. Ultra-Thin Bright Shaft
        cv2.line(layer, (xb, yb), (xf, yf), 255, 12, cv2.LINE_AA)
        cv2.line(layer, (xb, yb), (xf, yf), 255, 3, cv2.LINE_AA)
        
        # 3. The "Blade" Core (Sharp Wedge)
        head_len = 160
        head_width = 70
        tip = (int(xf + math.cos(angle) * head_len), int(yf + math.sin(angle) * head_len))
        
        b1 = (int(xf + math.cos(angle - 1.8) * head_width), int(yf + math.sin(angle - 1.8) * head_width))
        b2 = (int(xf + math.cos(angle + 1.8) * head_width), int(yf + math.sin(angle + 1.8) * head_width))
        
        blade_pts = np.array([tip, b2, (int(xf), int(yf)), b1], np.int32)
        cv2.fillPoly(layer, [blade_pts], 255)
        
        # Sharp tip line
        cv2.line(layer, (int(xf), int(yf)), tip, 255, 5, cv2.LINE_AA)

        # 4. Long Trailing Wisps - Trail BACKWARDS
        num_licks = 25
        for _ in range(num_licks):
            lick_pts = []
            start_off = random.uniform(-head_width, head_width)
            start_x = xf + math.cos(angle + math.pi/2) * start_off
            start_y = yf + math.sin(angle + math.pi/2) * start_off
            lick_pts.append([int(start_x), int(start_y)])
            
            lick_angle = angle + math.pi + random.uniform(-0.8, 0.8)
            lick_len = random.randint(180, 400)
            
            curr_x, curr_y = start_x, start_y
            for _ in range(10): # Reduced steps from 12 to 10
                step = lick_len / 10
                lick_angle += random.uniform(-0.15, 0.15)
                lick_angle += ( (angle + math.pi) - lick_angle) * 0.1
                curr_x += math.cos(lick_angle) * step
                curr_y += math.sin(lick_angle) * step
                lick_pts.append([int(curr_x), int(curr_y)])
            
            pts = np.array(lick_pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(layer, [pts], False, 255, random.randint(3, 15), cv2.LINE_AA)
            
        # 5. Core Explosion
        self.draw_liquid_fire(layer, xf, yf, 85)
        
        # 6. Dense Embers
        for _ in range(40): # Reduced count
            r = random.uniform(-0.5, 1.0)
            sx = xb + dx * r + random.randint(-60, 60)
            sy = yb + dy * r + random.randint(-60, 60)
            cv2.circle(layer, (int(sx), int(sy)), random.randint(1, 3), 255, -1)
            
    def apply_bloom(self, heatmap):
        if np.max(heatmap) == 0:
            return np.zeros((self.h, self.w, 3), dtype=np.uint8)
            
        # Multi-scale bloom is MUCH faster
        # Pass 1: Fine details
        b1 = cv2.GaussianBlur(heatmap, (15, 15), 0)
        
        # Pass 2: Medium (Downscale by 2)
        h2, w2 = self.h // 2, self.w // 2
        small2 = cv2.resize(heatmap, (w2, h2))
        b2 = cv2.GaussianBlur(small2, (25, 25), 0)
        b2 = cv2.resize(b2, (self.w, self.h))
        
        # Pass 3: Large (Downscale by 4)
        h4, w4 = self.h // 4, self.w // 4
        small4 = cv2.resize(heatmap, (w4, h4))
        b3 = cv2.GaussianBlur(small4, (35, 35), 0)
        b3 = cv2.resize(b3, (self.w, self.h))
        
        combined = cv2.addWeighted(b1, 0.5, b2, 0.3, 0)
        combined = cv2.addWeighted(combined, 1.0, b3, 0.2, 0)
        
        colored = cv2.applyColorMap(combined, self.lut)
        return colored

    def apply_heat_distortion(self, frame, heatmap):
        if np.max(heatmap) == 0:
            return frame
            
        # Optimize by downscaling distortion map
        h_small, w_small = self.h // 4, self.w // 4
        distort_map_small = cv2.resize(heatmap, (w_small, h_small))
        distort_map_small = cv2.GaussianBlur(distort_map_small, (15, 15), 0).astype(np.float32) / 255.0
        
        # Upscale back to full resolution
        distort_map = cv2.resize(distort_map_small, (self.w, self.h))
        
        shift = 30.0 
        map_x = self.base_map_x + np.sin(self.base_map_y / 12.0) * distort_map * shift
        map_y = self.base_map_y + np.cos(self.base_map_x / 12.0) * distort_map * shift
        
        return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
