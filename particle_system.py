import numpy as np
import cv2
import random

class ParticleSystem:
    def __init__(self, max_particles=3000):
        self.max_particles = max_particles
        # x, y, vx, vy, life, max_life, color_idx, size
        self.particles = np.zeros((max_particles, 8), dtype=np.float32) 
        self.active_count = 0

    def emit(self, x, y, dx, dy, spread, min_life, max_life, size, color_idx, speed_multiplier=1.0, count=5):
        if self.active_count >= self.max_particles:
            return

        new_count = min(count, self.max_particles - self.active_count)
        idxs = np.arange(self.active_count, self.active_count + new_count)
        
        # Batch initialization for speed
        self.particles[idxs, 0] = x + np.random.uniform(-spread, spread, new_count)
        self.particles[idxs, 1] = y + np.random.uniform(-spread, spread, new_count)
        self.particles[idxs, 2] = (dx + np.random.uniform(-0.5, 0.5, new_count)) * speed_multiplier
        self.particles[idxs, 3] = (dy + np.random.uniform(-0.5, 0.5, new_count)) * speed_multiplier
        
        lives = np.random.uniform(min_life, max_life, new_count)
        self.particles[idxs, 4] = lives # life
        self.particles[idxs, 5] = lives # max_life
        self.particles[idxs, 6] = color_idx
        self.particles[idxs, 7] = size
        
        self.active_count += new_count

    def update(self):
        if self.active_count == 0:
            return

        # Fully vectorized update
        p = self.particles[:self.active_count]
        p[:, 4] -= 1 # life
        p[:, 0] += p[:, 2] # x += vx
        p[:, 1] += p[:, 3] # y += vy
        p[:, 2] *= 0.96 # drag
        p[:, 3] *= 0.96 # drag

        # Remove dead particles
        alive_mask = p[:, 4] > 0
        alive_particles = p[alive_mask]
        num_alive = len(alive_particles)
        
        if num_alive < self.active_count:
            self.particles[:num_alive] = alive_particles
        
        self.active_count = num_alive

    def draw(self, heatmap):
        """Highly optimized particle rendering for the heatmap."""
        if self.active_count == 0:
            return
            
        h, w = heatmap.shape
        p = self.particles[:self.active_count]
        
        # Pre-calculate rendering properties
        life_ratio = p[:, 4] / p[:, 5]
        intensities = (255 * life_ratio).astype(np.uint8)
        sizes = (p[:, 7] * life_ratio).astype(np.int32)
        
        pxs = p[:, 0].astype(np.int32)
        pys = p[:, 1].astype(np.int32)
        
        # Filter particles outside screen
        valid = (pxs >= 0) & (pxs < w) & (pys >= 0) & (pys < h)
        
        # Draw loops are still faster in some cases if we use points for size 1
        # But for variety, we'll use a slightly more optimized circle loop
        for i in np.where(valid)[0]:
            sz = sizes[i]
            if sz <= 1:
                heatmap[pys[i], pxs[i]] = intensities[i]
            else:
                cv2.circle(heatmap, (pxs[i], pys[i]), sz, int(intensities[i]), -1)
