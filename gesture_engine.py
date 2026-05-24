import math

class FugaState:
    IDLE = 0
    IGNITION = 1
    DRAWING = 2
    RELEASED = 3

class GestureEngine:
    def __init__(self):
        self.state = FugaState.IDLE
        self.is_ignited = False
        self.draw_dist = 0
        self.front_hand = None
        self.back_hand = None
        
    def _get_hand_size(self, hand):
        lm = hand['lmList']
        # Distance from wrist to middle finger knuckle
        return math.hypot(lm[9][1] - lm[0][1], lm[9][2] - lm[0][2])

    def _is_fist(self, hand):
        lm = hand['lmList']
        d_tip = math.hypot(lm[12][1] - lm[0][1], lm[12][2] - lm[0][2])
        d_knuckle = math.hypot(lm[9][1] - lm[0][1], lm[9][2] - lm[0][2])
        return d_tip < d_knuckle * 1.5

    def update(self, hands_data):
        if not hands_data or len(hands_data) < 2:
            self.state = FugaState.IDLE
            self.front_hand = None
            self.back_hand = None
            return self.state

        # Sort hands by size: the larger one is the FRONT hand
        h1_size = self._get_hand_size(hands_data[0])
        h2_size = self._get_hand_size(hands_data[1])
        
        if h1_size > h2_size:
            self.front_hand, self.back_hand = hands_data[0], hands_data[1]
        else:
            self.front_hand, self.back_hand = hands_data[1], hands_data[0]
            
        x1, y1 = self.front_hand['lmList'][9][1], self.front_hand['lmList'][9][2]
        x2, y2 = self.back_hand['lmList'][9][1], self.back_hand['lmList'][9][2]
        dist = math.hypot(x2 - x1, y2 - y1)

        # 1. Ignition: Hands close together
        if dist < 120:
            self.is_ignited = True
            self.state = FugaState.IGNITION
            return self.state

        # 2. Drawing: If ignited, look for pulling apart
        if self.is_ignited:
            if dist > 150:
                self.state = FugaState.DRAWING
                self.draw_dist = dist
                return self.state
            
        return self.state
