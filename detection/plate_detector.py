"""
License Plate Detector using EasyOCR.
Wraps the easyocr.Reader and provides filtering for likely license plate strings.
"""

from __future__ import annotations

import re
import numpy as np
from typing import List, Tuple, Optional

try:
    import easyocr
except ImportError:
    easyocr = None

import sys
from pathlib import Path

# Add project root needed for config? 
# (Not strictly needed if we just pass args, but consistent with other modules)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


class PlateDetector:
    """
    Wraps EasyOCR for license plate detection on vehicle crops.
    """

    def __init__(self, languages: List[str] = ["en"], gpu: bool = True):
        if easyocr is None:
            print("Warning: easyocr not installed. Plate detection disabled.")
            self.reader = None
        else:
            print(f"Initializing EasyOCR (languages={languages}, gpu={gpu})...")
            # verbose=False to reduce improved model loading logs
            self.reader = easyocr.Reader(languages, gpu=gpu, verbose=False)

    def detect(self, vehicle_crop: np.ndarray) -> Optional[Tuple[str, float]]:
        """
        Run OCR on a vehicle crop.
        Returns (text, confidence) if a valid plate is found, else None.
        """
        if self.reader is None:
            return None

        # Run OCR
        # detail=1 returns [ [ [x1,y1], [x2,y2], [x3,y3], [x4,y4] ], text, conf ]
        try:
            results = self.reader.readtext(vehicle_crop)
        except Exception as e:
            print(f"OCR Error: {e}")
            return None

        best_text = None
        best_conf = 0.0

        for bbox, text, conf in results:
            # Basic cleaning: remove non-alphanumeric (except spaces? usually plates are compact)
            cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
            
            # Simple heuristic filter for license plates:
            # 1. Length: Most plates are 4-12 chars (e.g., KA01AB1234)
            # 2. Confidence threshold
            if 4 <= len(cleaned) <= 12 and conf > cfg.OCR_CONFIDENCE_THRESHOLD:
                if conf > best_conf:
                    best_conf = conf
                    best_text = cleaned
        
        if best_text:
            return best_text, best_conf
        return None
