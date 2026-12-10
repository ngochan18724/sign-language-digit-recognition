from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

from src.config import CONFIDENCE_THRESHOLD, DEFAULT_GESTURE_NAMES, MODEL_PATH
from src.preprocess import extract_roi, preprocess_frame_for_model
