from typing import Any
import cv2
import numpy as np


LOW_LIGHT_BRIGHTNESS_THRESHOLD = 45.0
LOW_LIGHT_CONTRAST_BRIGHTNESS_CEILING = 85.0
LOW_CONTRAST_STD_THRESHOLD = 18.0


def analyze_and_preprocess_frame(
    frame: np.ndarray,
    enhance_low_light: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Analyze frame brightness/contrast and apply gentle CLAHE enhancement
    only when genuine low-light conditions are detected, avoiding unnecessary
    CLAHE on well-lit uniform backgrounds.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    is_low_light = brightness < LOW_LIGHT_BRIGHTNESS_THRESHOLD
    is_dim_low_contrast = (
        brightness < LOW_LIGHT_CONTRAST_BRIGHTNESS_CEILING
        and contrast < LOW_CONTRAST_STD_THRESHOLD
    )
    enhanced = False

    processed = frame
    if enhance_low_light and (is_low_light or is_dim_low_contrast):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)
        merged = cv2.merge((cl, a_channel, b_channel))
        processed = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        enhanced = True

    quality = {
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "is_low_light": is_low_light,
        "low_light_enhanced": enhanced,
    }
    return processed, quality
