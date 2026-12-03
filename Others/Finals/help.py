pip install opencv-python numpy matplotlib scikit-image scipy PyWavelets Pillow
pip install numpy pandas matplotlib scipy opencv-contrib-python torch torchvision scikit-learn pycolmap open3d kagglehub requests ultralytics tensorflow tensorflow-hub mediapipe==0.10.21 pillow

import cv2
import numpy as np
import matplotlib.pyplot as plt
import scipy
import pywt
from scipy import ndimage
from PIL import Image
from skimage import feature, exposure
from skimage.feature import hog, local_binary_pattern

# Common libraries
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Built-in Python libraries (no pip install required)
import os
import glob
import math
import time
import random
import sqlite3
import subprocess
import shutil
import zipfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

# LAB 7: Transformations, Calibration, SfM and MVS
import pycolmap
import open3d as o3d
import requests
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# LAB 8: R-CNN, Fast R-CNN, Faster R-CNN
import kagglehub
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.ops import roi_pool, nms, batched_nms
from sklearn.svm import LinearSVC
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights
)

from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# LAB 9: YOLO, SSD, RetinaNet, Pose Estimation
from ultralytics import YOLO

import tensorflow as tf
import tensorflow_hub as hub
import mediapipe as mp

from torchvision.models.detection import (
    ssd300_vgg16,
    SSD300_VGG16_Weights,
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights
)

# Additional image handling
from PIL import Image

# NOTES:
# Based on our Lab 7-9 implementations and cheat sheets.
# Original notebooks could not all be reopened for verification.
# Only import libraries required by the particular question.
# Do not install opencv-python alongside opencv-contrib-python.
# Dense MVS additionally requires COLMAP CLI with CUDA support.
# Manual's legacy Keras Faster R-CNN repository requires
# a separate compatible TensorFlow/Keras environment.
----------------------------------------------- LAB 3 -------------------------------------------------------------------------
image = cv2.imread("blueprint.jpg")
h, w = image.shape[:2]

# Three original landmarks
src = np.float32([
    [0, 0],           # Top-left
    [w - 1, 0],       # Top-right
    [0, h - 1]        # Bottom-left
])

# Distorted positions of same landmarks
dst = np.float32([
    [60, 30],
    [w - 80, 90],
    [40, h - 60]
])

# Calculate matrix to distort original image
M_glitch = cv2.getAffineTransform(src, dst)

# Generate distorted image
glitched = cv2.warpAffine(image, M_glitch, (w, h))

# Reverse source and destination to fix distortion
M_fix = cv2.getAffineTransform(dst, src)

# Apply correction to distorted image
fixed = cv2.warpAffine(glitched, M_fix, (w, h))

# Print six unknown parameters
print("a:", M_fix[0, 0])
print("b:", M_fix[0, 1])
print("tx:", M_fix[0, 2])

print("c:", M_fix[1, 0])
print("d:", M_fix[1, 1])
print("ty:", M_fix[1, 2])
# ----------------------------------------------- END LAB 3 -------------------------------------------------------------------------

# ------------------------------------------------ LAB 4 ------------------------------------------------------------------------------

# ==========================================================
# CV LAB 04 - COMPLETE PYTHON CHEAT SHEET
# PART A: MANUAL - FEATURE EXTRACTION
# PART B: TASKS - IMAGE SEGMENTATION
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage import feature, exposure
from skimage.feature import hog


# ==========================================================
# COMMON DISPLAY FUNCTION
# Use this wherever multiple images need to be displayed.
# ==========================================================

def show_images(images, titles):

    plt.figure(figsize=(4 * len(images), 4))

    for i in range(len(images)):

        plt.subplot(1, len(images), i + 1)

        if images[i].ndim == 2:
            plt.imshow(images[i], cmap="gray")
        else:
            # OpenCV BGR to Matplotlib RGB
            plt.imshow(cv2.cvtColor(
                images[i], cv2.COLOR_BGR2RGB
            ))

        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()


# ==========================================================
# PART A: LAB MANUAL CODES
# ==========================================================

# Feature extraction:
# Extract useful information from raw images.
# Reduces dimensionality and computational complexity.
#
# Local features:
# Extracted from specific regions, corners or patches.
# Used for matching and object detection.
#
# Global features:
# Describe the entire image.
# Examples: color and texture histograms.
#
# Histogram-based methods: statistical distributions.
# Filter-based methods: edges, textures and patterns.
# Deep learning features: learned automatically by CNNs.


# ==========================================================
# 1. HOG - HISTOGRAM OF ORIENTED GRADIENTS
# ==========================================================

# HOG describes object shape using gradient orientations.
# Common application: pedestrian detection.
#
# Pipeline:
# 1. Convert to grayscale.
# 2. Calculate gradients.
# 3. Divide image into small cells.
# 4. Calculate orientation histogram for each cell.
# 5. Group cells into blocks and normalize.
# 6. Concatenate histograms into feature vector.

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

hog_features, hog_image = hog(
    gray,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    visualize=True
)

# Improve visualization of HOG image
hog_image_rescaled = exposure.rescale_intensity(
    hog_image, in_range=(0, 10)
)

print("HOG feature vector:", hog_features)
print("Feature vector shape:", hog_features.shape)

show_images(
    [gray, hog_image_rescaled],
    ["Original", "HOG Features"]
)

# REMEMBER:
# pixels_per_cell=(8,8): each cell contains 64 pixels.
# cells_per_block=(2,2): each block contains 4 cells.
# visualize=True returns feature vector AND HOG image.
# Default orientation bins = 9.
# One block contains 2*2*9 = 36 histogram values.
# Block normalization reduces illumination effects.
# HOG feature length depends on image and cell dimensions.
# HOG is particularly useful for shape information.


# ==========================================================
# 2. LBP - LOCAL BINARY PATTERNS
# ==========================================================

# LBP describes local texture by comparing each pixel
# with its surrounding pixels.
#
# Neighbor >= center: assign 1
# Neighbor < center: assign 0
#
# Combine binary values to obtain LBP pattern.
# Histogram of patterns becomes texture feature vector.

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

radius = 1

# Number of surrounding sampling points
n_points = 8 * radius

lbp_image = feature.local_binary_pattern(
    gray,
    n_points,
    radius,
    method="uniform"
)

# Calculate histogram of LBP patterns
hist, _ = np.histogram(
    lbp_image.ravel(),
    bins=np.arange(0, n_points + 3),
    range=(0, n_points + 2)
)

# Normalize histogram so values sum approximately to 1
hist = hist.astype("float")

hist /= hist.sum() + 1e-6

print("LBP feature vector:", hist)

show_images(
    [gray, lbp_image],
    ["Original", "LBP Image"]
)

plt.bar(range(len(hist)), hist)
plt.xlabel("LBP Pattern")
plt.ylabel("Frequency")
plt.title("LBP Histogram")
plt.show()

# REMEMBER:
# radius controls size of neighborhood.
# n_points controls number of neighboring samples.
# radius=1, n_points=8.
# Uniform LBP produces P+2 histogram bins.
# For P=8, histogram contains 10 values.
# ravel() converts image into a 1D array.
# 1e-6 prevents division by zero.
# LBP is useful for texture and face recognition.


# ==========================================================
# 3. HISTOGRAM OF COLOR
# ==========================================================

# Manual explains this concept theoretically.
# This is a short corresponding OpenCV reference.

image = cv2.imread("image.jpg")

# OpenCV channel order: B=0, G=1, R=2

for channel, color in enumerate(["b", "g", "r"]):

    hist = cv2.calcHist(
        [image],       # Input image
        [channel],     # Channel index
        None,          # No mask
        [256],         # Number of bins
        [0, 256]       # Intensity range
    )

    plt.plot(hist, color=color)

plt.title("Color Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.show()

# REMEMBER:
# Color histogram describes distribution of colors.
# Does not describe exact spatial location of pixels.
# Can use RGB or HSV color space.
# It is a global feature.


# ==========================================================
# 4. HED - HISTOGRAM OF EDGE DIRECTIONS
# ==========================================================

# HED captures distribution of edge orientations.
#
# Pipeline:
# Grayscale, smoothing, edge detection,
# gradient orientation, histogram binning.

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

# Optional Gaussian smoothing
smoothed = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect edges
edges = cv2.Canny(smoothed, 50, 150)

# Calculate gradients
gradient_x = cv2.Sobel(
    smoothed, cv2.CV_64F, 1, 0, ksize=3
)

gradient_y = cv2.Sobel(
    smoothed, cv2.CV_64F, 0, 1, ksize=3
)

# Gradient direction in radians
orientation = np.arctan2(gradient_y, gradient_x)

# Convert radians to degrees
orientation = orientation * 180 / np.pi

# Convert negative angles into range 0-360
orientation = orientation % 360

# Histogram containing only actual edge orientations
hist, bin_edges = np.histogram(
    orientation[edges > 0],
    bins=8,
    range=(0, 360)
)

plt.bar(
    bin_edges[:-1], hist,
    width=45, align="edge"
)

plt.xlabel("Edge Direction (Degrees)")
plt.ylabel("Frequency")
plt.title("Histogram of Edge Directions")
plt.show()

print("HED feature vector:", hist)

# REMEMBER:
# HED focuses on edge directions.
# 360 degrees / 8 bins = 45 degrees per bin.
# arctan2(Gy,Gx) calculates gradient direction.
# edges > 0 selects detected edge pixels.
#
# Technical clarification:
# Manual code calculates the orientation histogram
# over the entire image. Selecting edges > 0 makes
# the implementation consistent with HED's definition.


# ==========================================================
# 5. HIG - HISTOGRAM OF INTENSITY GRADIENTS
# ==========================================================

# HIG describes distribution of intensity gradients.
# Useful for object recognition, texture analysis
# and image classification.

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

# Horizontal and vertical gradients
dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

# Gradient magnitude = strength of intensity change
magnitude = np.sqrt(dx**2 + dy**2)

# Gradient orientation = direction of intensity change
orientation = np.arctan2(dy, dx) * 180 / np.pi

# Map orientation into unsigned range 0-180
orientation = orientation % 180

# Calculate orientation histogram
histogram, bins = np.histogram(
    orientation,
    bins=9,
    range=(0, 180)
)

# Normalize histogram
histogram = histogram / max(histogram.sum(), 1)

plt.bar(
    bins[:-1],
    histogram,
    width=20,
    align="edge"
)

plt.xlabel("Gradient Orientation")
plt.ylabel("Frequency")
plt.title("Histogram of Intensity Gradients")
plt.show()

print("HIG feature vector:", histogram)

# REMEMBER:
# Magnitude = sqrt(Gx^2 + Gy^2)
# Orientation = atan2(Gy,Gx)
# 180 degrees / 9 bins = 20 degrees per bin.
# Histogram normalization reduces dependence on
# total number of pixels.
#
# HOG: local cells and normalized blocks.
# HED: orientations of detected edges.
# HIG: distribution of intensity gradients.
# LBP: binary comparison of neighboring pixels.


# ==========================================================
# 6. TEXTURE ENERGY AND CONTRAST HISTOGRAMS
# ==========================================================

# Texture energy measures uniformity/smoothness.
# Manual defines energy using squared pixel values.
#
# Energy = sum(pixel_values^2)
#
# Texture contrast measures local intensity variation.
# Contrast = standard deviation of neighborhood.
#
# High contrast = greater local variation.

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

# Convert before squaring to avoid uint8 overflow
gray_float = gray.astype(np.float32)

neighborhood_size = 3

kernel = np.ones(
    (neighborhood_size, neighborhood_size),
    dtype=np.float32
)

# Local energy: sum of squared intensities
energy = cv2.filter2D(
    gray_float**2, -1, kernel
)

# Calculate local mean
mean = cv2.blur(gray_float, (3, 3))

# Calculate local mean of squared intensities
mean_square = cv2.blur(gray_float**2, (3, 3))

# Variance = E[X^2] - E[X]^2
variance = mean_square - mean**2

# Avoid tiny negative values from floating-point error
contrast = np.sqrt(np.maximum(variance, 0))

# Histograms of energy and contrast
energy_hist, energy_bins = np.histogram(
    energy.ravel(), bins=256
)

contrast_hist, contrast_bins = np.histogram(
    contrast.ravel(), bins=256
)

# Normalize histograms
energy_hist = energy_hist / max(energy_hist.sum(), 1)
contrast_hist = contrast_hist / max(contrast_hist.sum(), 1)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(energy_bins[:-1], energy_hist)
plt.title("Texture Energy Histogram")

plt.subplot(1, 2, 2)
plt.plot(contrast_bins[:-1], contrast_hist)
plt.title("Texture Contrast Histogram")

plt.tight_layout()
plt.show()

# REMEMBER:
# 3x3 neighborhood contains 9 pixels.
# Uniform region has zero local standard deviation.
# High contrast means large intensity variation.
# Texture histograms can be used for classification,
# segmentation and material recognition.
#
# TECHNICAL CORRECTION:
# Manual code for contrast does not correctly calculate
# local standard deviation. The above code implements
# the actual mathematical definition.
# Raw squared-intensity energy also depends on brightness;
# high energy alone does not guarantee complex texture.


# ==========================================================
# 7. FILTERING AND CONVOLUTION
# ==========================================================

# Filtering applies a small matrix called a kernel.
# Kernel slides over the image.
# Multiply corresponding values and sum them.
#
# cv2.filter2D() technically performs correlation.
# True convolution flips the kernel first.
# For symmetric kernels both produce same result.

image = cv2.imread("image.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ----------------------------------------------------------
# 7A. BOX BLUR / MEAN FILTER
# ----------------------------------------------------------

# All neighboring pixels receive equal weight.

kernel = np.ones((3, 3), np.float32) / 9

box_blur = cv2.filter2D(image, -1, kernel)

# -1 means output has same depth as input.
# Divide by 9 because 3x3 kernel contains 9 values.
# Kernel sum = 1, preserves constant-region brightness.
# Larger kernel produces stronger smoothing.


# ----------------------------------------------------------
# 7B. GAUSSIAN BLUR
# ----------------------------------------------------------

# Center pixels receive greater weight.

gaussian_blur = cv2.GaussianBlur(
    image,
    (5, 5),     # Kernel size
    0           # Sigma calculated automatically
)

# Kernel dimensions must be positive odd numbers.
# Larger sigma/kernel generally means stronger smoothing.
# Removes noise but can blur edges.


# ----------------------------------------------------------
# 7C. SOBEL EDGE FILTER
# ----------------------------------------------------------

sobel_x = cv2.Sobel(
    gray, cv2.CV_64F, 1, 0, ksize=3
)

sobel_y = cv2.Sobel(
    gray, cv2.CV_64F, 0, 1, ksize=3
)

# Sobel X detects vertical edges.
# Sobel Y detects horizontal edges.
# CV_64F preserves negative gradients.

sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

sobel_display = cv2.convertScaleAbs(sobel_magnitude)


# ----------------------------------------------------------
# 7D. SCHARR EDGE FILTER
# ----------------------------------------------------------

scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
scharr_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)

# Scharr is another first-derivative gradient operator.
# Uses a fixed 3x3 kernel.
# More accurate rotational gradient approximation
# than the standard 3x3 Sobel operator.


# ----------------------------------------------------------
# 7E. EMBOSSING
# ----------------------------------------------------------

# Produces a raised/3D-like appearance by emphasizing
# differences between neighboring pixels.

kernel = np.array([
    [-2, -1, 0],
    [-1,  1, 1],
    [ 0,  1, 2]
], dtype=np.float32)

embossed = cv2.filter2D(image, -1, kernel)

show_images(
    [image, box_blur, gaussian_blur,
     sobel_display, embossed],
    ["Original", "Box Blur", "Gaussian",
     "Sobel", "Embossed"]
)


# ==========================================================
# 8. CONVOLUTION TYPES
# ==========================================================

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

kernel = np.array([
    [1, 0, -1],
    [2, 0, -2],
    [1, 0, -1]
], dtype=np.float32)

# Output size formula (each spatial dimension):
#
# output = floor((input - kernel + 2*padding)/stride) + 1
#
# Example:
# Input = 5x5, kernel = 3x3
# Valid, stride 1: output = 3x3
# Same, stride 1: output = 5x5
# Full, stride 1: output = 7x7
# Valid, stride 2: output = 2x2


# ----------------------------------------------------------
# 8A. STANDARD FILTERING
# ----------------------------------------------------------

standard = cv2.filter2D(
    gray, cv2.CV_32F, kernel
)

# OpenCV filter2D preserves input spatial dimensions.


# ----------------------------------------------------------
# 8B. VALID CONVOLUTION - NO PADDING
# ----------------------------------------------------------

# Keep only locations where entire kernel fits inside image.

filtered = cv2.filter2D(
    gray, cv2.CV_32F, kernel
)

# Remove one border pixel from each side for 3x3 kernel
valid = filtered[1:-1, 1:-1]

# Input (H,W) becomes (H-2,W-2).


# ----------------------------------------------------------
# 8C. SAME CONVOLUTION - ZERO PADDING
# ----------------------------------------------------------

same = cv2.filter2D(
    gray,
    cv2.CV_32F,
    kernel,
    borderType=cv2.BORDER_CONSTANT
)

# BORDER_CONSTANT uses zero-valued border here.
# Input (H,W) remains (H,W).


# ----------------------------------------------------------
# 8D. VALID CONVOLUTION WITH STRIDE
# ----------------------------------------------------------

stride = 2

# Take every second valid output location
strided = valid[::stride, ::stride]

print("Input shape:", gray.shape)
print("Standard shape:", standard.shape)
print("Valid shape:", valid.shape)
print("Same shape:", same.shape)
print("Strided shape:", strided.shape)

# REMEMBER:
# Valid: no padding, smaller output.
# Same: padding maintains spatial dimensions at stride 1.
# Stride: number of pixels kernel moves at each step.
# Larger stride means smaller output.
#
# TECHNICAL ERRORS IN MANUAL:
# 1. filter2D with BORDER_CONSTANT does not produce
#    valid convolution automatically.
# 2. filter2D has no 'strides' argument.
# 3. BORDER_REFLECT is reflection padding, not zero padding.
# 4. Mathematical full convolution produces a larger
#    output, whereas ordinary filter2D preserves size.
# Corrected valid and stride implementations shown above.


# ==========================================================
# 9. GRADIENT-BASED EDGE DETECTION
# ==========================================================

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

# Calculate first derivatives
gradient_x = cv2.Sobel(
    gray, cv2.CV_64F, 1, 0, ksize=3
)

gradient_y = cv2.Sobel(
    gray, cv2.CV_64F, 0, 1, ksize=3
)

# Calculate edge strength
gradient_magnitude = np.sqrt(
    gradient_x**2 + gradient_y**2
)

# Calculate edge direction
gradient_direction = np.arctan2(
    gradient_y, gradient_x
)

# Threshold magnitude to obtain binary edge map
threshold = 50

edges = (
    gradient_magnitude > threshold
).astype(np.uint8) * 255

show_images(
    [gray, edges],
    ["Original", "Detected Edges"]
)

# Boolean condition returns True/False.
# astype(uint8) converts True/False into 1/0.
# Multiply by 255 to obtain white/black pixels.
#
# Higher threshold detects fewer weak edges.
# Uniform intensity produces zero gradient.
#
# OTHER EDGE DETECTORS IN MANUAL:
# Sobel: first derivative.
# Scharr: first derivative.
# Prewitt: 3x3 directional gradient kernels.
# LoG: Gaussian smoothing followed by Laplacian.
# Marr-Hildreth: detects LoG zero crossings.
# Sobel-Feldman: Sobel operator, directional gradients.
# CNN: learns complex edge patterns from data.


# ==========================================================
# 10. CANNY EDGE DETECTION
# ==========================================================

gray = cv2.imread("image.jpg", cv2.IMREAD_GRAYSCALE)

edges = cv2.Canny(
    gray,
    threshold1=100,    # Low threshold
    threshold2=200     # High threshold
)

show_images(
    [gray, edges],
    ["Original", "Canny Edges"]
)

# CANNY PIPELINE:
# 1. Gaussian smoothing: reduce noise.
# 2. Gradient calculation: magnitude and direction.
# 3. Non-maximum suppression: thin edges.
# 4. Double threshold and hysteresis:
#    Strong edges retained.
#    Weak edges retained if connected to strong edges.
#    Isolated weak edges rejected.
#
# Output: binary image, shape (H,W), dtype uint8.
# Pixel values: 0 or 255.
#
# Higher thresholds may miss genuine edges.
# Lower thresholds may retain unwanted edges.
# Canny was developed by John F. Canny in 1986.


# ==========================================================
# PART B: LAB TASKS 1-10
# ==========================================================


# ==========================================================
# TASK 1: GLOBAL VS ADAPTIVE THRESHOLDING
#
# Compare three global thresholds with adaptive threshold
# on an image having uneven illumination.
# ==========================================================

img = cv2.imread("sudoku.png", cv2.IMREAD_GRAYSCALE)

# Global: same threshold for entire image
_, g1 = cv2.threshold(img, 80, 255, cv2.THRESH_BINARY)

_, g2 = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

_, g3 = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY)

# Adaptive: different threshold for each local neighborhood
adaptive = cv2.adaptiveThreshold(
    img,
    255,                              # Maximum output
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,     # Local weighted mean
    cv2.THRESH_BINARY,                 # Threshold type
    11,                               # Neighborhood size
    2                                 # Constant C
)

show_images(
    [img, g1, g2, g3, adaptive],
    ["Original", "T=80", "T=127", "T=180", "Adaptive"]
)

# REMEMBER:
# THRESH_BINARY:
# pixel > T: 255
# pixel <= T: 0
#
# THRESH_BINARY_INV reverses the output.
#
# threshold() returns TWO values:
# ret = threshold used
# output = thresholded image
#
# adaptiveThreshold() returns ONE image.
#
# Global threshold works well with uniform lighting.
# Adaptive works better with uneven lighting.
# Increasing global threshold produces fewer white pixels.


# ==========================================================
# TASK 2: ADAPTIVE THRESHOLD PARAMETER EXPERIMENT
#
# Compare blockSize values and C values.
# Change one parameter at a time.
# ==========================================================

img = cv2.imread("sudoku.png", cv2.IMREAD_GRAYSCALE)

results = []
titles = []

# Experiment 1: change blockSize, keep C=2

for b in [5, 15, 31]:

    out = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        b,
        2
    )

    results.append(out)
    titles.append("Mean, block=" + str(b))

show_images(results, titles)


# Experiment 2: change C, keep blockSize=15

results = []
titles = []

for c in [2, 5, 10]:

    out = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,
        c
    )

    results.append(out)
    titles.append("Gaussian, C=" + str(c))

show_images(results, titles)

# REMEMBER:
# Local threshold = local mean - C.
#
# MEAN_C: ordinary neighborhood average.
# GAUSSIAN_C: weighted neighborhood average.
# Nearby pixels receive higher weights.
#
# blockSize must be odd and greater than 1.
# Small block: responds to small local changes/noise.
# Large block: considers broader neighborhood.
#
# Increasing C lowers the local threshold.
# With THRESH_BINARY, larger C gives more white pixels.
# With THRESH_BINARY_INV, larger C gives fewer white pixels.
#
# Input must be single-channel uint8 image.


# ==========================================================
# TASK 3: OTSU THRESHOLDING
#
# Automatically calculate threshold.
# Change image contrast and observe new threshold.
# ==========================================================

img = cv2.imread(
    "water_coins.jpg", cv2.IMREAD_GRAYSCALE
)

# Otsu automatically selects threshold
t1, otsu1 = cv2.threshold(
    img,
    0,              # Placeholder threshold
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("Otsu threshold:", t1)

# Modify contrast and brightness
changed = cv2.convertScaleAbs(
    img,
    alpha=1.5,      # Contrast multiplier
    beta=20         # Brightness offset
)

# Apply Otsu again
t2, otsu2 = cv2.threshold(
    changed,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("New Otsu threshold:", t2)

show_images(
    [img, otsu1, changed, otsu2],
    ["Original", "Otsu", "Changed", "New Otsu"]
)

# Compare histograms and selected thresholds
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.hist(img.ravel(), 256, [0, 256])
plt.axvline(t1, color="red")
plt.title("Original Histogram")

plt.subplot(1, 2, 2)
plt.hist(changed.ravel(), 256, [0, 256])
plt.axvline(t2, color="red")
plt.title("Changed Histogram")

plt.tight_layout()
plt.show()

# REMEMBER:
# Otsu is automatic GLOBAL thresholding.
# Maximizes between-class variance.
# Equivalent to minimizing within-class variance.
# Works best with two distinguishable intensity groups
# (bimodal histogram).
#
# The threshold argument 0 is ignored when OTSU is used.
# Returned t1/t2 is the automatically chosen threshold.
#
# convertScaleAbs:
# output = saturate_uint8(abs(alpha*pixel + beta))
#
# alpha changes contrast.
# beta changes brightness.
# Changing histogram may change Otsu threshold.
# Otsu may perform poorly with uneven illumination.


# ==========================================================
# TASK 4: HSV COLOR SEGMENTATION
#
# Extract red objects using restrictive and wider ranges.
# ==========================================================

img = cv2.imread("smarties.png")

# Convert BGR into HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# HSV:
# H = Hue (color), range 0-179 in OpenCV uint8.
# S = Saturation, range 0-255.
# V = Value (brightness), range 0-255.

# Mask 1: restrictive range
tight_low = np.array([0, 200, 200])
tight_high = np.array([5, 255, 255])

mask_tight = cv2.inRange(
    hsv, tight_low, tight_high
)

# Mask 2: wider range
wide_low = np.array([0, 100, 80])
wide_high = np.array([10, 255, 255])

mask_wide = cv2.inRange(
    hsv, wide_low, wide_high
)

# Keep original colors only where mask is white
extracted = cv2.bitwise_and(
    img, img, mask=mask_wide
)

show_images(
    [img, mask_tight, mask_wide, extracted],
    ["Original", "Tight Mask", "Wide Mask", "Extracted Red"]
)

# REMEMBER:
# inRange() returns binary mask of shape (H,W).
# All channels must fall within specified bounds.
# Matching pixels = 255.
# Nonmatching pixels = 0.
#
# bitwise_and() preserves original color where mask != 0.
# HSV separates color from brightness.
# Wider range captures more shades but may add false pixels.
# Restrictive range may miss genuine object pixels.
#
# Red hue wraps around both ends of HSV hue range.
# This task only uses the lower red hue interval,
# as in the original notebook.


# ==========================================================
# TASK 5: CANNY THRESHOLD EXPERIMENT
#
# Keep low threshold fixed, increase high threshold.
# ==========================================================

img = cv2.imread(
    "smarties.png", cv2.IMREAD_GRAYSCALE
)

# Remove noise before detecting edges
blur = cv2.GaussianBlur(img, (5, 5), 0)

e1 = cv2.Canny(blur, 50, 100)
e2 = cv2.Canny(blur, 50, 150)
e3 = cv2.Canny(blur, 50, 250)

show_images(
    [img, e1, e2, e3],
    ["Original", "50/100", "50/150", "50/250"]
)

# REMEMBER:
# Low threshold stays fixed at 50.
# High threshold increases: 100,150,250.
# Higher high threshold means fewer strong edge seeds.
# Some weak edges may disappear because they are
# no longer connected to strong edges.
#
# Canny detects boundaries, not filled object regions.


# ==========================================================
# TASK 6: REGION GROWING
#
# Segment brain image using seed points and
# different intensity similarity thresholds.
# ==========================================================

def region_grow(img, seed, threshold):

    h, w = img.shape

    # Initially every pixel is unselected
    mask = np.zeros((h, w), np.uint8)

    # Seed coordinates are (x,y)
    # Array indexing is [y,x]
    seed_value = int(img[seed[1], seed[0]])

    # Stack stores pixels that need to be processed
    stack = [seed]

    # Include seed in segmented region
    mask[seed[1], seed[0]] = 255

    while stack:

        # Remove last added pixel
        x, y = stack.pop()

        # Four-connected neighbors:
        # left, right, up, down
        for dx, dy in [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]:

            nx = x + dx
            ny = y + dy

            # Check image boundaries and unvisited pixel
            if (
                0 <= nx < w and
                0 <= ny < h and
                mask[ny, nx] == 0
            ):

                # Compare neighbor with ORIGINAL seed value
                difference = abs(
                    int(img[ny, nx]) - seed_value
                )

                # Include pixel if sufficiently similar
                if difference <= threshold:

                    mask[ny, nx] = 255

                    # Continue growing from this pixel
                    stack.append((nx, ny))

    return mask


img = cv2.imread("brain.jpg", cv2.IMREAD_GRAYSCALE)

h, w = img.shape

# Two different starting positions
seed_a = (w // 2, h // 2)
seed_b = (w // 3, h // 3)

# Same seed, different thresholds
r1 = region_grow(img, seed_a, 10)
r2 = region_grow(img, seed_a, 25)
r3 = region_grow(img, seed_a, 40)

# Different seed, same threshold
r4 = region_grow(img, seed_b, 25)

show_images(
    [img, r1, r2, r3, r4],
    ["Original", "A,T=10", "A,T=25", "A,T=40", "B,T=25"]
)

# REMEMBER:
# Region growing is region-based segmentation.
# Starts from a seed and grows into similar neighbors.
#
# Condition:
# abs(neighbor_intensity - seed_intensity) <= threshold
#
# Small threshold: smaller, restrictive region.
# Large threshold: larger region, possible leakage.
# Different seeds may produce different regions.
#
# Output is a connected region.
# Four-connectivity excludes diagonal neighbors.
# Stack.pop() gives depth-first traversal.
#
# Mark pixel before adding to stack to prevent
# repeated processing.
#
# Convert uint8 to int before subtraction.
# Otherwise unsigned subtraction may overflow.
#
# Global threshold checks pixels independently.
# Region growing also requires spatial connectivity.


# ==========================================================
# TASK 7: WATERSHED SEGMENTATION
#
# Separate touching coins using marker-based watershed.
# ==========================================================

img = cv2.imread("water_coins.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# STEP 1: Inverse Otsu thresholding
# Make objects white and background black
_, thresh = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# STEP 2: Remove small noise using opening
kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    kernel,
    iterations=2
)

# Opening = erosion followed by dilation.

# STEP 3: Dilate to obtain expanded foreground region
sure_bg = cv2.dilate(
    opening, kernel, iterations=3
)

# Area outside sure_bg is definite background.
# White area includes objects and uncertain boundaries.

# STEP 4: Distance transform
dist = cv2.distanceTransform(
    opening,
    cv2.DIST_L2,     # Euclidean distance
    5                # Mask size
)

# Distance transform calculates distance of every
# foreground pixel from nearest zero/background pixel.
# Object centers usually have larger distance values.

# STEP 5: Obtain sure foreground (object centers)
_, sure_fg = cv2.threshold(
    dist,
    0.7 * dist.max(),
    255,
    0               # THRESH_BINARY
)

# Distance transform output is float32.
# connectedComponents requires an 8-bit image.
sure_fg = np.uint8(sure_fg)

# STEP 6: Unknown region
unknown = cv2.subtract(sure_bg, sure_fg)

# STEP 7: Assign different labels to foreground blobs
count, markers = cv2.connectedComponents(sure_fg)

# Original connectedComponents labels:
# Background = 0
# Objects = 1,2,3,...

# Shift labels so background becomes 1
markers = markers + 1

# Watershed requires unknown pixels to have label 0
markers[unknown == 255] = 0

print("Initial object markers:", count - 1)

# STEP 8: Apply watershed
markers = cv2.watershed(img, markers)

# Watershed assigns -1 to region boundaries.

# STEP 9: Draw red boundaries
result = img.copy()

result[markers == -1] = [0, 0, 255]

show_images(
    [img, thresh, opening],
    ["Original", "Threshold", "Opening"]
)

show_images(
    [sure_bg, dist, sure_fg, unknown],
    ["Sure BG", "Distance", "Sure FG", "Unknown"]
)

show_images(
    [img, result],
    ["Original", "Watershed"]
)

# REMEMBER:
# Watershed treats image as a topographic surface.
# Regions expand from markers.
# Boundaries form where expanding regions meet.
# Particularly useful for touching objects.
#
# Pipeline:
# Grayscale
# Inverse Otsu
# Opening
# Dilation
# Distance transform
# Sure foreground
# Unknown region
# Connected components
# Marker adjustment
# Watershed
#
# connectedComponents returns:
# count = number of labels INCLUDING background.
# markers = label image, usually int32.
#
# count - 1 = number of foreground components.
# This is initial marker count, not guaranteed coin count.
#
# Watershed input image: 3-channel uint8.
# Marker image: single-channel int32.
#
# Marker values before watershed:
# 0 = unknown.
# 1 = background.
# 2,3,... = object labels.
#
# After watershed:
# -1 = boundary.
#
# [0,0,255] is RED in OpenCV BGR.


# ==========================================================
# TASK 8: WATERSHED DISTANCE THRESHOLD EXPERIMENT
#
# Compare 0.3, 0.5, 0.7 and 0.9 distance multipliers.
# ==========================================================

img = cv2.imread("water_coins.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    thresh, cv2.MORPH_OPEN,
    kernel, iterations=2
)

sure_bg = cv2.dilate(
    opening, kernel, iterations=3
)

dist = cv2.distanceTransform(
    opening, cv2.DIST_L2, 5
)

results = []
titles = []

# Keep preprocessing fixed and change only multiplier

for v in [0.3, 0.5, 0.7, 0.9]:

    # Extract sure foreground
    _, sure_fg = cv2.threshold(
        dist, v * dist.max(), 255, 0
    )

    sure_fg = np.uint8(sure_fg)

    # Calculate unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label foreground markers
    count, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1
    markers[unknown == 255] = 0

    found = count - 1

    # Apply watershed
    markers = cv2.watershed(img, markers)

    # Count actual object labels (exclude -1,0,1)
    regions = np.count_nonzero(
        np.unique(markers) > 1
    )

    # Draw red boundaries
    out = img.copy()
    out[markers == -1] = [0, 0, 255]

    results.append(out)

    titles.append(
        "T=" + str(v) + " | Markers=" + str(found)
    )

    print(
        "Threshold:", v,
        "| Foreground markers:", found,
        "| Separated regions:", regions
    )

show_images(results, titles)

# REMEMBER:
# 0.7 * dist.max() means keep pixels whose distance
# exceeds 70% of maximum distance in the image.
#
# Lower multiplier:
# Larger sure-foreground regions.
# Touching objects may share one marker.
# Possible under-segmentation.
#
# Higher multiplier:
# Smaller sure-foreground regions.
# May separate touching markers.
# Very high value may remove markers of small objects.
#
# Increasing multiplier does NOT guarantee
# increasing number of detected objects.
#
# Under-segmentation:
# Multiple objects merged into one region.
#
# Over-segmentation:
# One object divided into multiple regions.
#
# np.unique(markers) returns distinct region labels.
# Counting labels >1 is safer than subtracting 2
# from the total number of unique labels.


# ==========================================================
# TASK 9: K-MEANS IMAGE SEGMENTATION
#
# Segment color image using K=2,4,6.
# ==========================================================

img = cv2.imread("dog.jpeg")

# Original image shape: (H,W,3)

# Convert image into list of pixels
pixels = img.reshape((-1, 3))

# New shape: (H*W,3)
# Every row represents one BGR pixel.

# OpenCV kmeans requires float32
pixels = np.float32(pixels)

# Stopping criteria
criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    10,             # Maximum iterations
    1.0             # Accuracy/convergence tolerance
)

results = [img]
titles = ["Original"]

for k in [2, 4, 6]:

    compactness, labels, centers = cv2.kmeans(
        pixels,
        k,                          # Number of clusters
        None,                       # Initial labels
        criteria,
        10,                         # Number of attempts
        cv2.KMEANS_RANDOM_CENTERS
    )

    # centers shape: (K,3)
    # labels shape: (H*W,1)

    # Convert cluster colors into uint8
    centers = np.uint8(centers)

    # Replace each pixel with its cluster center
    segmented = centers[labels.flatten()]

    # Restore original image dimensions
    segmented = segmented.reshape(img.shape)

    results.append(segmented)
    titles.append("K=" + str(k))

    print("K:", k)
    print("Cluster colors (BGR):", centers)
    print("Compactness:", compactness)

show_images(results, titles)

# REMEMBER:
# K-means is unsupervised clustering.
# Groups pixels with similar color values.
#
# Steps:
# 1. Initialize K cluster centers.
# 2. Assign each pixel to nearest center.
# 3. Recalculate cluster centers.
# 4. Repeat until stopping condition.
#
# K=2: two representative colors.
# K=4: four representative colors.
# K=6: six representative colors.
#
# Smaller K: simpler segmentation, less detail.
# Larger K: more detail, more color clusters.
#
# K-means minimizes within-cluster squared distance.
#
# Return values:
# compactness = sum of squared distances to centers.
# labels = cluster assigned to every pixel.
# centers = representative cluster colors.
#
# attempts=10 is NOT maximum iterations.
# Attempts means algorithm is run 10 times
# with different initializations.
#
# Maximum iterations is specified inside criteria.
#
# K-means groups colors, not necessarily objects.
# Spatially disconnected pixels can belong to same cluster.
# Random initialization may change results between runs.


# ==========================================================
# TASK 10: COMPARE THREE SEGMENTATION METHODS
#
# Compare Otsu, HSV color segmentation and K-means
# on the same complex color image.
# ==========================================================

img = cv2.imread("smarties.png")

# ----------------------------------------------------------
# METHOD 1: OTSU
# ----------------------------------------------------------

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, m1 = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# Intensity-based segmentation.
# Automatically separates intensity groups.
# Cannot distinguish objects with similar grayscale values.


# ----------------------------------------------------------
# METHOD 2: HSV COLOR THRESHOLDING
# ----------------------------------------------------------

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

lower = np.array([0, 100, 80])
upper = np.array([10, 255, 255])

m2 = cv2.inRange(hsv, lower, upper)

# Selects red pixels within specified range.
# Useful when target color is known.
# Requires appropriate color bounds.


# ----------------------------------------------------------
# METHOD 3: K-MEANS
# ----------------------------------------------------------

pixels = np.float32(img.reshape((-1, 3)))

criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    10,
    1.0
)

_, labels, centers = cv2.kmeans(
    pixels,
    4,              # K=4
    None,
    criteria,
    10,
    cv2.KMEANS_RANDOM_CENTERS
)

centers = np.uint8(centers)

m3 = centers[labels.flatten()].reshape(img.shape)

# Groups multiple similar colors automatically.
# Does not require predefined HSV bounds.

show_images(
    [img, m1, m2, m3],
    ["Original", "Otsu", "HSV Red", "K-means K=4"]
)

# REMEMBER:
# Otsu:
# Based on intensity histogram.
# Automatic global threshold.
# Binary output.
#
# HSV:
# Based on predefined color range.
# Binary output.
# Best when target color is known.
#
# K-means:
# Based on clustering pixel colors.
# Requires K.
# Produces multiple color regions.
# Output shape same as original color image.


# ==========================================================
# LAST-MINUTE SCENARIO-BASED MCQ REVISION
# ==========================================================

# Detect pedestrian shape:
# HOG.
#
# Analyze local texture or facial texture:
# LBP.
#
# Analyze overall color distribution:
# Color histogram.
#
# Analyze edge directions:
# HED.
#
# Analyze intensity gradient distribution:
# HIG.
#
# Measure local texture variation:
# Texture contrast.
#
# Reduce image noise:
# Gaussian or box blur.
#
# Detect vertical edges:
# Sobel X.
#
# Detect horizontal edges:
# Sobel Y.
#
# Detect thin and continuous edges:
# Canny.
#
# Remove small unwanted binary blobs:
# Morphological opening.
#
# Segment image with uniform lighting:
# Global threshold.
#
# Segment image with uneven lighting:
# Adaptive threshold.
#
# Automatically select intensity threshold:
# Otsu.
#
# Extract objects of known color:
# HSV segmentation.
#
# Segment connected region from starting pixel:
# Region growing.
#
# Separate touching objects:
# Watershed.
#
# Group pixels into multiple color categories:
# K-means.
#
# Calculate distance from foreground pixel to background:
# Distance transform.
#
# Assign unique integer labels to connected regions:
# connectedComponents.


# ==========================================================
# IMPORTANT FUNCTIONS AND RETURN VALUES
# ==========================================================

# cv2.threshold():
# Returns threshold value and binary image.

# cv2.adaptiveThreshold():
# Returns binary image only.

# cv2.inRange():
# Returns binary mask.

# cv2.bitwise_and():
# Extracts masked image regions.

# cv2.GaussianBlur():
# Returns smoothed image.

# cv2.Sobel():
# Returns directional gradient response.

# cv2.Scharr():
# Returns directional gradient response.

# cv2.Canny():
# Returns binary edge map.

# cv2.filter2D():
# Applies kernel, preserves spatial dimensions.

# cv2.distanceTransform():
# Returns distance map, normally float32.

# cv2.connectedComponents():
# Returns label count and label image.

# cv2.watershed():
# Returns modified int32 marker image.

# cv2.kmeans():
# Returns compactness, labels and centers.

# cv2.morphologyEx():
# Performs morphological operation.

# cv2.dilate():
# Expands white foreground regions.

# np.histogram():
# Returns histogram counts and bin boundaries.

# np.arctan2(dy,dx):
# Returns gradient angle in radians.

# np.ravel(), flatten():
# Convert arrays into 1D arrays.

# np.reshape():
# Changes array dimensions without changing element count.

# np.unique():
# Returns distinct array values.

# np.zeros():
# Creates array filled with zeros.

# np.ones():
# Creates array filled with ones.


# ==========================================================
# IMPORTANT ARRAY SHAPES AND DATA TYPES
# ==========================================================

# Grayscale image:
# (H,W), uint8.

# Color image:
# (H,W,3), uint8.

# Binary mask:
# (H,W), uint8, usually 0 or 255.

# Sobel with CV_64F:
# (H,W), float64.

# Distance transform:
# (H,W), normally float32.

# Watershed markers:
# (H,W), int32.

# K-means input:
# (H*W,3), float32.

# K-means labels:
# (H*W,1), int32.

# K-means centers:
# (K,3), float32 before conversion.

# LBP uniform histogram:
# P+2 bins.

# HOG feature vector:
# Length depends on image, cells and blocks.


# ==========================================================
# ALL IMPORTANT TASK PARAMETERS
# ==========================================================

# TASK 1:
# Global thresholds = 80,127,180.
# Adaptive Gaussian, blockSize=11, C=2.

# TASK 2:
# Mean blockSize = 5,15,31.
# Fixed C=2.
# Gaussian C = 2,5,10.
# Fixed blockSize=15.

# TASK 3:
# Otsu automatic threshold.
# Contrast alpha=1.5.
# Brightness beta=20.

# TASK 4:
# Tight HSV = [0,200,200] to [5,255,255].
# Wide HSV = [0,100,80] to [10,255,255].

# TASK 5:
# Gaussian kernel=(5,5), sigma=0.
# Canny pairs = (50,100), (50,150), (50,250).

# TASK 6:
# Four-connected region growing.
# Seed A = (w//2,h//2).
# Seed B = (w//3,h//3).
# Thresholds = 10,25,40.

# TASK 7:
# Inverse Otsu.
# Kernel=3x3.
# Opening iterations=2.
# Dilation iterations=3.
# Distance type=DIST_L2.
# Distance mask size=5.
# Foreground multiplier=0.7.

# TASK 8:
# Distance multipliers = 0.3,0.5,0.7,0.9.

# TASK 9:
# K=2,4,6.
# Maximum iterations=10.
# Epsilon=1.0.
# Attempts=10.
# Random centers.

# TASK 10:
# Inverse Otsu.
# HSV red range.
# K-means K=4.


# ==========================================================
# COMMON CODING MISTAKES - DON'T DO THESE
# ==========================================================

# 1. Do not use even adaptive blockSize.
# 2. Do not pass color image into adaptiveThreshold.
# 3. Do not forget THRESH_OTSU flag for automatic threshold.
# 4. Do not confuse threshold() and adaptiveThreshold()
#    return values.
# 5. Do not use uint8 directly for negative subtraction
#    or squaring large pixel values.
# 6. Do not swap image[y,x] with image[x,y].
# 7. Do not confuse HSV hue range with RGB range.
# 8. Do not forget uint8 conversion before
#    connectedComponents(sure_fg).
# 9. Do not forget markers+1 before watershed.
# 10. Do not forget unknown pixels must have label 0.
# 11. Do not convert watershed markers to uint8.
#     Negative boundary label -1 must be preserved.
# 12. Do not pass uint8 pixels directly into cv2.kmeans.
# 13. Do not forget to flatten cluster labels.
# 14. Do not forget to restore original image shape.
# 15. Do not confuse K-means attempts with iterations.
# 16. Do not display BGR directly using Matplotlib.
# 17. Do not pass strides argument into cv2.filter2D.
# 18. Do not assume BORDER_CONSTANT produces valid output.
# 19. Always check if cv2.imread() returned None
#     when an image-loading error occurs.
#
# Required libraries:
# pip install opencv-python numpy matplotlib scikit-image

# ==========================================================
# END OF CV LAB 04 CHEAT SHEET
# ==========================================================

# ------------------------------------------------ END LAB 4 ----------------------------------------------------------------------------

# ------------------------------------------------ LAB 5 ----------------------------------------------------------------------------

# ==========================================================
# CV LAB 05: IMAGE SEGMENTATION
# COMPLETE CODING CHEAT SHEET (TASKS 1-10)
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# TASK 1: GLOBAL VS ADAPTIVE THRESHOLDING
# Question: Apply different global thresholds and adaptive
# thresholding on an image with uneven lighting.
# ==========================================================

img = cv2.imread("sudoku.png", cv2.IMREAD_GRAYSCALE)

# Global thresholding: one threshold for entire image
# Pixels > threshold become 255, otherwise 0

_, g1 = cv2.threshold(img, 80, 255, cv2.THRESH_BINARY)
_, g2 = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
_, g3 = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY)

# Adaptive thresholding: different local thresholds
adaptive = cv2.adaptiveThreshold(
    img,
    255,                          # Maximum output value
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,                           # Neighborhood: 11x11
    2                             # Constant C
)

# REMEMBER:
# Higher global threshold = fewer white pixels.
# Adaptive thresholding works better for uneven lighting.
# Local threshold = weighted local mean - C.


# ==========================================================
# TASK 2: ADAPTIVE THRESHOLDING PARAMETERS
# Question: Experiment with different block sizes and C
# values. Compare Mean and Gaussian thresholding.
# ==========================================================

img = cv2.imread("sudoku.png", cv2.IMREAD_GRAYSCALE)

results = []
titles = []

# Experiment 1: Change block size, keep C fixed
for b in [5, 15, 31]:

    out = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        b, 2
    )

    results.append(out)
    titles.append("Mean, Block = " + str(b))


# Experiment 2: Change C, keep block size fixed
for c in [2, 5, 10]:

    out = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, c
    )

    results.append(out)
    titles.append("Gaussian, C = " + str(c))


# REMEMBER:
# Block size must be odd and greater than 1.
# Small block = more sensitive to local variations.
# Large block = less sensitive to local variations.
# Mean: equal weight to all neighborhood pixels.
# Gaussian: higher weight to nearby pixels.
# Increasing C lowers threshold and produces more white
# pixels when using THRESH_BINARY.


# ==========================================================
# TASK 3: OTSU THRESHOLDING AND CONTRAST
# Question: Apply Otsu, plot histogram, change contrast
# and apply Otsu again. Compare selected thresholds.
# ==========================================================

img = cv2.imread("water_coins.jpg", cv2.IMREAD_GRAYSCALE)

# Otsu automatically calculates optimal global threshold
t1, otsu1 = cv2.threshold(
    img, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("Original threshold:", t1)

# Change contrast and brightness
# Formula: new_pixel = abs(alpha * old_pixel + beta)
changed = cv2.convertScaleAbs(
    img,
    alpha=1.5,       # Contrast
    beta=20          # Brightness
)

# Apply Otsu on modified image
t2, otsu2 = cv2.threshold(
    changed, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("New threshold:", t2)

# Plot original histogram
plt.hist(img.ravel(), 256, [0, 256])

# Vertical red line at selected threshold
plt.axvline(t1, color="red")
plt.show()

# Plot modified histogram
plt.hist(changed.ravel(), 256, [0, 256])
plt.axvline(t2, color="red")
plt.show()

# REMEMBER:
# Otsu maximizes inter-class variance.
# Best suited for bimodal histograms (two peaks).
# Otsu is automatic but GLOBAL, not adaptive.
# First return value = calculated threshold.
# Second return value = binary image.
# ravel() converts image into 1D array.
# convertScaleAbs returns uint8 values within 0-255.
# Notebook results: t1 = 162, t2 = 204.


# ==========================================================
# TASK 4: HSV COLOR-BASED SEGMENTATION
# Question: Extract red objects using tight and wide
# HSV ranges. Compare both masks.
# ==========================================================

img = cv2.imread("smarties.png")

# Convert BGR to HSV color space
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# HSV:
# H = Hue (0-179)
# S = Saturation (0-255)
# V = Brightness (0-255)

# Tight range: accepts limited shades of red
tight_low = np.array([0, 200, 200])
tight_high = np.array([5, 255, 255])

mask_tight = cv2.inRange(hsv, tight_low, tight_high)

# Wide range: accepts more variations of red
wide_low = np.array([0, 100, 80])
wide_high = np.array([10, 255, 255])

mask_wide = cv2.inRange(hsv, wide_low, wide_high)

# Extract selected pixels from original image
extracted = cv2.bitwise_and(img, img, mask=mask_wide)

# REMEMBER:
# inRange returns a single-channel binary mask.
# All 3 HSV channels must satisfy their ranges.
# Mask = 255: Keep original pixel.
# Mask = 0: Make pixel black.
# Tight range may miss shadows and color variations.
# Wide range captures more target pixels.
# Red also occurs near the upper end of the hue range.
# This particular implementation does not capture that.


# ==========================================================
# TASK 5: CANNY HYSTERESIS THRESHOLDING
# Question: Keep low threshold fixed and increase high
# threshold. Compare resulting edge maps.
# ==========================================================

img = cv2.imread("smarties.png", cv2.IMREAD_GRAYSCALE)

# Reduce noise to avoid false edges
blur = cv2.GaussianBlur(img, (5, 5), 0)

# Low threshold fixed at 50
e1 = cv2.Canny(blur, 50, 100)
e2 = cv2.Canny(blur, 50, 150)
e3 = cv2.Canny(blur, 50, 250)

# REMEMBER:
# Canny thresholds operate on gradient strength.
# Above high threshold = strong edge.
# Between thresholds = weak edge.
# Below low threshold = rejected.
# Weak edges connected to strong edges are retained.
# Isolated weak edges are discarded.
# Increasing high threshold generally detects fewer edges.
# (5,5) = Gaussian kernel size.
# 0 = Automatically calculate Gaussian sigma.
# Best result in notebook: 50/150.


# ==========================================================
# TASK 6: REGION GROWING FROM SCRATCH
# Question: Implement region growing and experiment with
# different thresholds and seed points.
# ==========================================================

def region_grow(img, seed, threshold):

    # Get grayscale image dimensions
    h, w = img.shape

    # Empty black mask, same size as original image
    mask = np.zeros((h, w), np.uint8)

    # Seed is (x,y), but image indexing is [y,x]
    seed_value = int(img[seed[1], seed[0]])

    # Stack stores pixels whose neighbors must be explored
    stack = [seed]

    # Accept starting seed pixel
    mask[seed[1], seed[0]] = 255

    # Continue until stack becomes empty
    while stack:

        # Remove last pixel from stack (LIFO)
        x, y = stack.pop()

        # Check four-connected neighbors:
        # Left, right, top and bottom
        for dx, dy in [(-1, 0), (1, 0),
                       (0, -1), (0, 1)]:

            # Coordinates of neighboring pixel
            nx = x + dx
            ny = y + dy

            # Check image boundaries and whether pixel
            # has already been accepted
            if (0 <= nx < w and
                0 <= ny < h and
                mask[ny, nx] == 0):

                # Compare neighbor with ORIGINAL seed value
                # int() prevents uint8 subtraction problems
                if abs(int(img[ny, nx]) -
                       seed_value) <= threshold:

                    # Accept pixel into segmented region
                    mask[ny, nx] = 255

                    # Explore this pixel's neighbors later
                    stack.append((nx, ny))

    return mask


# Load grayscale image
img = cv2.imread("brain.jpg", cv2.IMREAD_GRAYSCALE)

h, w = img.shape

# Two different seed locations
seed_a = (w // 2, h // 2)
seed_b = (w // 3, h // 3)

# Same seed, different thresholds
r1 = region_grow(img, seed_a, 10)
r2 = region_grow(img, seed_a, 25)
r3 = region_grow(img, seed_a, 40)

# Different seed, same threshold
r4 = region_grow(img, seed_b, 25)

# REMEMBER:
# Condition: abs(pixel - seed_value) <= threshold.
# Low threshold = smaller, restrictive region.
# High threshold = larger region, possible leakage.
# Changing seed changes starting location and intensity.
# Stack follows LIFO.
# Only four neighbors, no diagonal neighbors.
# Compare with ORIGINAL seed, not previous neighbor.
# Output: connected binary region of shape (h,w).
# Manual uses < threshold; task uses <= threshold.


# ==========================================================
# TASK 7: WATERSHED SEGMENTATION
# Question: Separate touching coins, generate markers,
# count foreground markers and highlight boundaries.
# ==========================================================

img = cv2.imread("water_coins.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# STEP 1: Inverse Otsu thresholding
# Dark coins become white foreground
_, thresh = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# STEP 2: Remove small noise using opening
# Opening = erosion followed by dilation
kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    kernel,
    iterations=2
)

# STEP 3: Dilate foreground mask
# Remaining black area is definite background
sure_bg = cv2.dilate(
    opening,
    kernel,
    iterations=3
)

# STEP 4: Distance transform
# Each white pixel gets its distance to nearest black pixel
# Coin centers have larger distance values
dist = cv2.distanceTransform(
    opening,
    cv2.DIST_L2,     # Euclidean distance
    5                # Mask size
)

# STEP 5: Sure foreground
# Keep pixels above 70% of maximum distance
# This helps obtain separate coin interiors
_, sure_fg = cv2.threshold(
    dist,
    0.7 * dist.max(),
    255,
    0                # THRESH_BINARY
)

# Convert floating-point result to uint8
sure_fg = np.uint8(sure_fg)

# STEP 6: Unknown region
# Region whose object membership is uncertain
unknown = cv2.subtract(sure_bg, sure_fg)

# STEP 7: Label connected foreground objects
# Returns number of labels and labeled image
count, markers = cv2.connectedComponents(sure_fg)

# Initially background = 0
# Shift labels so background becomes 1
markers = markers + 1

# Reserve label 0 for unknown regions
markers[unknown == 255] = 0

# Count initial foreground markers
print("Foreground markers:", count - 1)

# STEP 8: Apply watershed
# Flood from markers until regions meet
markers = cv2.watershed(img, markers)

# STEP 9: Highlight final boundaries in red (BGR)
result = img.copy()
result[markers == -1] = [0, 0, 255]

# Display final result
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

# REMEMBER:
# Watershed treats image as a topographic surface.
# Best used for separating touching objects.
#
# Marker labels:
# -1 = Final watershed boundary
#  0 = Unknown region before watershed
#  1 = Background
#  2 onwards = Foreground objects
#
# sure_fg must be uint8.
# markers must be int32.
# distance transform produces floating-point values.
# connectedComponents includes background in count.
# count - 1 estimates number of foreground objects.
#
# Manual: kernel 5x5, distance multiplier 0.2.
# Task: kernel 3x3, distance multiplier 0.7.


# ==========================================================
# TASK 8: EFFECT OF DISTANCE THRESHOLD ON WATERSHED
# Question: Repeat watershed with distance multipliers
# 0.3, 0.5, 0.7 and 0.9. Compare marker counts.
# ==========================================================

# Same preprocessing as Task 7

img = cv2.imread("water_coins.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    thresh, cv2.MORPH_OPEN,
    kernel, iterations=2
)

sure_bg = cv2.dilate(
    opening, kernel, iterations=3
)

dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

results = []
titles = []

# Repeat watershed for different distance multipliers
for v in [0.3, 0.5, 0.7, 0.9]:

    # Only this threshold changes in each experiment
    _, sure_fg = cv2.threshold(
        dist, v * dist.max(), 255, 0
    )

    sure_fg = np.uint8(sure_fg)

    # Find uncertain region
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label connected foreground regions
    count, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1
    markers[unknown == 255] = 0

    # Number of initial foreground markers
    found = count - 1

    # Apply watershed
    markers = cv2.watershed(img, markers)

    # Count unique foreground labels only
    # Exclude boundary (-1), unknown (0), background (1)
    regions = len(np.unique(markers[markers > 1]))

    # Highlight boundaries
    out = img.copy()
    out[markers == -1] = [0, 0, 255]

    results.append(
        cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    )

    titles.append("Threshold = " + str(v))

    print("Threshold:", v,
          "Markers:", found,
          "Regions:", regions)

# REMEMBER:
# 0.3 = Larger markers, may merge touching objects.
# 0.5 = Better separation.
# 0.7 = Smaller, reliable object interiors.
# 0.9 = Very small markers, some objects may disappear.
#
# Increasing multiplier decreases sure foreground area.
# Best range in notebook: 0.5-0.7.
#
# Task 8 is basically Task 7 inside a loop.


# ==========================================================
# TASK 9: K-MEANS IMAGE SEGMENTATION
# Question: Apply K-Means using K=2,4,6 and compare
# color simplification and visual details.
# ==========================================================

img = cv2.imread("dog.jpeg")

# Convert image from (H,W,3) into (H*W,3)
# Each row represents one pixel with 3 color values
# -1 automatically calculates number of rows
pixels = img.reshape((-1, 3))

# OpenCV K-Means requires float32 input
pixels = np.float32(pixels)

# Stopping criteria:
# Stop after 10 iterations OR sufficient convergence
criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    10,                 # Maximum iterations
    1.0                 # Epsilon
)

results = []
titles = []

# Experiment with different cluster counts
for k in [2, 4, 6]:

    # K-Means returns compactness, labels and centers
    _, labels, centers = cv2.kmeans(
        pixels,                       # Input pixels
        k,                            # Number of clusters
        None,                         # No initial labels
        criteria,                     # Stopping condition
        10,                           # Number of attempts
        cv2.KMEANS_RANDOM_CENTERS     # Random initialization
    )

    # Convert centroid colors back to uint8
    centers = np.uint8(centers)

    # Replace each pixel with its assigned centroid color
    segmented = centers[labels.flatten()]

    # Restore original image dimensions
    segmented = segmented.reshape(img.shape)

    results.append(
        cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)
    )

    titles.append("K = " + str(k))

    print("Cluster colors:", centers)


# REMEMBER:
# K-Means working:
# 1. Initialize K centroids.
# 2. Assign pixels to nearest centroid.
# 3. Update centroids using mean of assigned pixels.
# 4. Repeat until stopping condition is satisfied.
#
# Compactness = sum of squared distances to centroids.
# Labels = cluster number assigned to each pixel.
# Centers = representative cluster colors.
#
# Array shapes:
# Original image    = (H,W,3)
# pixels            = (H*W,3)
# labels            = (H*W,1)
# labels.flatten()  = (H*W,)
# centers           = (K,3)
# segmented image   = (H,W,3)
#
# K=2: Coarse segmentation, fewer details.
# K=4: Balanced segmentation.
# K=6: More colors and details.
#
# Output contains at most K representative colors.
# Attempts and iterations are DIFFERENT.
# Color-based K-Means ignores spatial location.
#
# Manual criteria: 100 iterations, epsilon=0.2.
# Task criteria: 10 iterations, epsilon=1.0.


# ==========================================================
# TASK 10: COMPARISON OF SEGMENTATION TECHNIQUES
# Question: Apply Otsu, HSV and K-Means on the same
# image. Compare results, assumptions and limitations.
# ==========================================================

img = cv2.imread("smarties.png")

# ---------------- METHOD 1: OTSU ----------------

# Convert to grayscale because Otsu uses intensity
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, m1 = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# Output: Binary intensity-based segmentation


# ---------------- METHOD 2: HSV -----------------

# Convert to HSV because we want specific colors
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Extract red objects using HSV range
m2 = cv2.inRange(
    hsv,
    np.array([0, 100, 80]),
    np.array([10, 255, 255])
)

# Output: Binary color-based segmentation


# ---------------- METHOD 3: K-MEANS -------------

# Reshape and convert image pixels to float32
pixels = np.float32(img.reshape((-1, 3)))

criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    10, 1.0
)

# Divide pixels into 4 color clusters
_, labels, centers = cv2.kmeans(
    pixels, 4, None, criteria,
    10, cv2.KMEANS_RANDOM_CENTERS
)

# Convert centers back to image datatype
centers = np.uint8(centers)

# Replace pixels with centroid colors and restore shape
m3 = centers[labels.flatten()].reshape(img.shape)

# Convert BGR to RGB for Matplotlib
m3 = cv2.cvtColor(m3, cv2.COLOR_BGR2RGB)

# REMEMBER:
#
# OTSU:
# Based on intensity.
# Automatically selects global threshold.
# Cannot distinguish colors with similar intensities.
# Output: Binary mask.
#
# HSV:
# Based on specified color range.
# Best for extracting a particular color.
# May miss shadows, reflections or color variations.
# Output: Binary mask.
#
# K-MEANS:
# Groups pixels based on color similarity.
# Requires K to be specified.
# Ignores spatial location in this implementation.
# Output: Color segmented image.
#
# Best for extracting red Smarties: HSV thresholding.


# ==========================================================
# COMMON DISPLAY CODE
# Use this for displaying multiple grayscale/binary images
# Change images and titles according to the task.
# ==========================================================

# Example:
# images = [img, g1, g2, g3, adaptive]
# titles = ["Original", "80", "127", "180", "Adaptive"]

# Uncomment after defining images and titles:
#
# plt.figure(figsize=(15, 5))
#
# for i in range(len(images)):
#
#     # One row, multiple columns, position i+1
#     plt.subplot(1, len(images), i + 1)
#
#     plt.imshow(images[i], cmap="gray")
#     plt.title(titles[i])
#     plt.axis("off")
#
# plt.tight_layout()
# plt.show()


# Display a grayscale image:
# plt.imshow(gray, cmap="gray")

# Display a BGR color image correctly in Matplotlib:
# plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

# Display using OpenCV:
# cv2.imshow("Result", result)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


# ==========================================================
# LAST-MINUTE THEORY / MCQ REVISION
# ==========================================================

# IMAGE SEGMENTATION:
# Divide image into meaningful, non-overlapping regions
# based on color, intensity or texture.

# WHICH TECHNIQUE TO USE?
#
# Uniform lighting:
# Global thresholding.
#
# Uneven lighting and shadows:
# Adaptive thresholding.
#
# Bimodal histogram:
# Otsu thresholding.
#
# Extract specific colored objects:
# HSV color thresholding.
#
# Detect strong and connected weak edges:
# Canny hysteresis thresholding.
#
# Detect object boundaries:
# Edge detection.
#
# Expand connected region from starting pixel:
# Region growing.
#
# Separate touching objects:
# Watershed segmentation.
#
# Group similar pixel colors:
# K-Means clustering.
#
# Complex segmentation with large datasets:
# Deep learning-based segmentation.
#
# Object tracking and boundary refinement:
# Active contours (Snakes).


# ==========================================================
# IMPORTANT CODING MCQ TRAPS
# ==========================================================

# cv2.threshold():
# Returns threshold value AND binary image.

# cv2.adaptiveThreshold():
# Returns binary image only.

# cv2.inRange():
# Returns single-channel binary mask.

# cv2.Canny():
# Returns binary edge map.

# THRESH_BINARY:
# Pixel > T becomes 255, otherwise 0.

# THRESH_BINARY_INV:
# Pixel > T becomes 0, otherwise 255.

# np.zeros_like():
# Creates zero array of same shape.

# np.ones((3,3), np.uint8):
# Creates 3x3 kernel of ones.

# stack.pop():
# Removes last element (LIFO).

# MORPH_OPEN:
# Erosion followed by dilation.

# DIST_L2:
# Euclidean distance.

# connectedComponents():
# Returns label count (including background) and labels.

# watershed():
# Boundary pixels receive label -1.

# reshape((-1,3)):
# Converts color image into list of 3-channel pixels.

# flatten():
# Converts array into 1D array.

# np.float32():
# Required input datatype for cv2.kmeans().

# np.uint8():
# Standard 8-bit image datatype (0-255).

# cv2.imread():
# Loads color images in BGR format.

# Matplotlib:
# Expects RGB for color images.

# ==========================================================
# END OF LAB 05 CHEAT SHEET
# ==========================================================

# ----------------------------------------------- END LAB 5 -------------------------------------------------------------------------

# ----------------------------------------------- LAB 6 -------------------------------------------------------------------------

# ==========================================================
# CV LAB 06: COMPLETE CODING CHEAT SHEET
# Wavelets, Sobel, Canny, LoG, Hough Transform and SIFT
# Manual Codes + Lab Tasks 1-8
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt


# ==========================================================
# MANUAL CODE 1: SOBEL EDGE DETECTION
# ==========================================================

image = cv2.imread("image.jpeg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Horizontal intensity change: detects vertical edges
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)

# Vertical intensity change: detects horizontal edges
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

# Combine both gradients to calculate total edge strength
magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

# Restrict values to 0-255 and convert to uint8
magnitude = np.uint8(np.clip(magnitude, 0, 255))

# REMEMBER:
# CV_64F preserves negative gradient values.
# 1,0 = first derivative in X direction.
# 0,1 = first derivative in Y direction.
# ksize=3 means 3x3 kernel.
# Uniform intensity region produces zero gradient.
# Gradient magnitude represents edge strength.


# ==========================================================
# MANUAL CODE 2: CANNY EDGE DETECTION
# ==========================================================

image = cv2.imread("image.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Remove noise using 5x5 Gaussian kernel, sigma=1.4
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

# Lower threshold=50, upper threshold=150
edges = cv2.Canny(blurred, 50, 150)

# REMEMBER:
# Canny pipeline:
# 1. Gaussian smoothing
# 2. Gradient calculation
# 3. Non-maximum suppression (thin edges)
# 4. Hysteresis thresholding (connect valid weak edges)
#
# Above high threshold = strong edge.
# Between thresholds = weak edge.
# Below low threshold = rejected.
# Weak edges connected to strong edges are retained.
# Output: binary edge map of shape (H,W).


# ==========================================================
# MANUAL CODE 3: LAPLACIAN OF GAUSSIAN (LoG)
# ==========================================================

image = cv2.imread("image.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 1: Gaussian smoothing
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

# Step 2: Calculate second derivative
laplacian = cv2.Laplacian(blurred, cv2.CV_64F)

# Take absolute values and convert to uint8
laplacian_abs = cv2.convertScaleAbs(laplacian)

# REMEMBER:
# Sobel and Canny use first derivatives.
# Laplacian uses second derivative.
# LoG theoretically detects edges through zero crossings.
# Manual code displays absolute Laplacian response,
# not explicit zero-crossing detection.


# ==========================================================
# MANUAL CODE 4: SIFT FEATURE EXTRACTION
# ==========================================================

image = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Create SIFT detector
sift = cv2.SIFT_create()

# Detect keypoints and calculate descriptors
# None means no mask (process entire image)
keypoints, descriptors = sift.detectAndCompute(gray, None)

# Draw keypoints with their size and orientation
image_keypoints = cv2.drawKeypoints(
    image_rgb, keypoints, None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

print("Number of keypoints:", len(keypoints))

if descriptors is not None:
    print("Descriptor shape:", descriptors.shape)

# REMEMBER:
# SIFT = Scale-Invariant Feature Transform.
# DoG = Difference of Gaussian-blurred images.
# Extrema detection compares 26 neighbors (9+8+9).
# 3D quadratic function refines keypoint location.
# Orientation assignment provides rotation invariance.
# Descriptor size = 4*4*8 = 128.
# Descriptor matrix shape = (N,128), dtype=float32.
# N = number of detected keypoints.
# Euclidean distance is used for descriptor matching.
# RANSAC rejects geometrically inconsistent matches.


# ==========================================================
# TASK 1: COMPUTER SCREEN DETECTION USING HOUGH LINES
#
# Question: Detect monitor screens in a computer lab,
# classify them as ON/OFF and identify missing screens.
# ==========================================================

image = cv2.imread("computer_lab.png")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# STEP 1: Detect edges
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
edges = cv2.Canny(blurred, 50, 150)

h, w = gray.shape

# STEP 2: Standard Hough line transform
lines = cv2.HoughLines(
    edges,
    1,              # Rho resolution: 1 pixel
    np.pi / 180,    # Theta resolution: 1 degree
    60              # Minimum accumulator votes
)

# Output shape: (N,1,2), convert to (N,2)
lines = lines.reshape(-1, 2) if lines is not None else []

print("Total lines:", len(lines))

# STEP 3: Separate horizontal and vertical lines
horizontal = []
vertical = []

for rho, theta in lines:

    angle = np.degrees(theta)

    # Theta is angle of NORMAL, not line itself
    # Theta near 90 degrees means horizontal line
    if abs(angle - 90) < 2:
        if 0 <= int(rho) < h:
            horizontal.append(int(rho))

    # Theta near 0 or 180 means vertical line
    elif angle < 2 or angle > 178:
        if 0 <= int(abs(rho)) < w:
            vertical.append(int(abs(rho)))


# STEP 4: Remove duplicate nearby lines
def remove_same(values):

    result = []

    for v in values:
        same = False

        for r in result:
            if abs(v - r) <= 3:
                same = True

        if not same:
            result.append(v)

    result.sort()
    return result


horizontal = remove_same(horizontal)
vertical = remove_same(vertical)

# STEP 5: Remove long horizontal desk edges
thick_edges = cv2.dilate(
    edges, np.ones((5, 5), np.uint8)
)

# Desk lines cover more than 90% of image width
desk = []

for y in horizontal:
    if (thick_edges[y] > 0).mean() > 0.9:
        desk.append(y)

for y in desk:
    horizontal.remove(y)

print("Horizontal lines:", len(horizontal))
print("Vertical lines:", len(vertical))

# Draw detected horizontal and vertical lines
line_image = image_rgb.copy()

for y in horizontal:
    cv2.line(line_image, (0, y), (w, y), (255, 0, 0), 1)

for x in vertical:
    cv2.line(line_image, (x, 0), (x, h), (0, 255, 0), 1)


# STEP 6: Find rectangular monitor screens

# Dilate edges to tolerate small gaps
edge_check = cv2.dilate(
    edges, np.ones((7, 7), np.uint8)
) > 0

boxes = []

# Select two horizontal lines
for i in range(len(horizontal)):
    for j in range(i + 1, len(horizontal)):

        y1 = horizontal[i]
        y2 = horizontal[j]

        box_h = y2 - y1

        # Reject boxes with unsuitable height
        if box_h < 50 or box_h > 300:
            continue

        # Select two vertical lines
        for a in range(len(vertical)):
            for b in range(a + 1, len(vertical)):

                x1 = vertical[a]
                x2 = vertical[b]

                box_w = x2 - x1

                # Monitor aspect ratio: width / height
                if box_w / box_h < 1.2 or box_w / box_h > 2.2:
                    continue

                # Fraction of edge pixels on each side
                top = edge_check[y1, x1:x2].mean()
                bottom = edge_check[y2, x1:x2].mean()
                left = edge_check[y1:y2, x1].mean()
                right = edge_check[y1:y2, x2].mean()

                # All four sides must have >85% edge support
                if (top > 0.85 and bottom > 0.85 and
                    left > 0.85 and right > 0.85):

                    boxes.append((x1, y1, box_w, box_h))


# STEP 7: Remove nested rectangles
# Avoid detecting inner screen and outer monitor separately

screens = []

for b1 in boxes:

    inside = False

    for b2 in boxes:

        if b1 != b2:

            if (b1[0] >= b2[0] - 3 and
                b1[1] >= b2[1] - 3 and
                b1[0] + b1[2] <= b2[0] + b2[2] + 3 and
                b1[1] + b1[3] <= b2[1] + b2[3] + 3):

                inside = True

    if not inside:
        screens.append(b1)

print("Screens found:", len(screens))


# STEP 8: Group screens into rows

# Sort by vertical position (y-coordinate)
screens.sort(key=lambda s: s[1])

rows = []

for s in screens:

    # Screens within 60 pixels vertically belong to same row
    if len(rows) > 0 and abs(s[1] - rows[-1][0][1]) < 60:
        rows[-1].append(s)
    else:
        rows.append([s])


# STEP 9: Classify ON/OFF using HSV brightness

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

result = image_rgb.copy()

on_count = 0
off_count = 0
missing_count = 0

for r in range(len(rows)):

    row = rows[r]

    # Sort screens from left to right
    row.sort(key=lambda s: s[0])

    for k in range(len(row)):

        x, y, bw, bh = row[k]

        # Extract middle region, ignoring monitor borders
        # HSV channel 2 = Value (brightness)
        middle = hsv[
            y + bh // 6 : y + bh - bh // 6,
            x + bw // 6 : x + bw - bw // 6,
            2
        ]

        brightness = middle.mean()

        if brightness > 80:
            status = "ON"
            color = (0, 255, 0)
            on_count += 1

        else:
            status = "OFF"
            color = (255, 165, 0)
            off_count += 1

        name = "R" + str(r + 1) + "-" + str(k + 1)

        print(name, status, round(brightness, 1))

        cv2.rectangle(
            result, (x, y), (x + bw, y + bh), color, 3
        )

        cv2.putText(
            result, name + " " + status,
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )


    # STEP 10: Detect missing screens using spacing

    centers = []

    for s in row:
        centers.append(s[0] + s[2] / 2)

    # Distance between consecutive screen centers
    gaps = np.diff(centers)

    if len(gaps) == 0:
        continue

    # Typical spacing between monitors
    normal_gap = np.median(gaps)

    if normal_gap <= 0:
        continue

    avg_w = int(np.mean([s[2] for s in row]))
    avg_h = int(np.mean([s[3] for s in row]))
    avg_y = int(np.mean([s[1] for s in row]))

    for k in range(len(gaps)):

        # Double normal gap suggests one missing monitor
        empty = int(round(gaps[k] / normal_gap)) - 1

        for m in range(empty):

            cx = int(centers[k] + normal_gap * (m + 1))

            missing_count += 1

            cv2.rectangle(
                result,
                (cx - avg_w // 2, avg_y),
                (cx + avg_w // 2, avg_y + avg_h),
                (255, 0, 0), 3
            )

            cv2.putText(
                result, "MISSING",
                (cx - avg_w // 2, avg_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 0, 0), 2
            )

print("Screens ON:", on_count)
print("Screens OFF:", off_count)
print("Missing screens:", missing_count)

plt.imshow(result)
plt.axis("off")
plt.show()

# REMEMBER:
# HoughLines returns (rho,theta).
# rho = perpendicular distance from origin.
# theta = angle of line's normal.
# Formula: rho = x*cos(theta) + y*sin(theta).
# Higher voting threshold generally detects fewer lines.
# Dilation helps connect small gaps in boundaries.
# Brightness >80 = ON in this task.
# Missing screen detection assumes regular spacing.
# This is an image-specific heuristic, not a universal
# monitor detector.


# ==========================================================
# TASK 2: LAB ASSET DETECTION USING SIFT + BF + RANSAC
#
# Question: Match database asset tags with the lab image,
# locate PCs, monitors and keyboards, and create inventory.
# ==========================================================

scene = cv2.imread("lab_scene_assets.png")

names = [
    "PC-01", "PC-02", "PC-03", "PC-04",
    "MONITOR", "KEYBOARD"
]

# Load reference images into dictionary
database = {}

for name in names:
    database[name] = cv2.imread(name + ".png")

# STEP 1: Create SIFT detector
sift = cv2.SIFT_create()

# Extract features from scene
scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)

kp_scene, des_scene = sift.detectAndCompute(
    scene_gray, None
)

print("Scene keypoints:", len(kp_scene))

# Extract features from every database image
kp_db = {}
des_db = {}

for name in names:

    gray = cv2.cvtColor(database[name], cv2.COLOR_BGR2GRAY)

    kp, des = sift.detectAndCompute(gray, None)

    kp_db[name] = kp
    des_db[name] = des

    print(name, "keypoints:", len(kp))

# Draw scene keypoints
kp_image = cv2.drawKeypoints(
    scene, kp_scene, None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# STEP 2: Brute Force matcher using Euclidean distance
bf = cv2.BFMatcher(cv2.NORM_L2)


# STEP 3: Function for detecting multiple object instances
def find_object(name, max_count):

    kp1 = kp_db[name]
    des1 = des_db[name]

    h, w = database[name].shape[:2]

    # True = keypoint is available for matching
    available = np.ones(len(kp_scene), bool)

    found = []

    if des1 is None or des_scene is None:
        return found

    for t in range(max_count):

        # Indices of available scene keypoints
        index = np.where(available)[0]

        if len(index) < 2:
            break

        # Find 2 nearest matches for each descriptor
        matches = bf.knnMatch(
            des1, des_scene[index], k=2
        )

        # Lowe's ratio test
        good = []

        for m in matches:

            if len(m) == 2:
                if m[0].distance < 0.75 * m[1].distance:
                    good.append(m[0])

        # Task requires at least 12 good matches
        if len(good) < 12:
            break

        # Source = reference image keypoints
        src_pts = np.float32([
            kp1[m.queryIdx].pt for m in good
        ]).reshape(-1, 1, 2)

        # Destination = scene image keypoints
        # index maps filtered descriptors to original indices
        dst_pts = np.float32([
            kp_scene[index[m.trainIdx]].pt for m in good
        ]).reshape(-1, 1, 2)

        # Estimate 3x3 homography using RANSAC
        M, mask = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, 5.0
        )

        # Require at least 12 geometrically valid matches
        if M is None or mask.sum() < 12:
            break

        # Four corners of reference image
        corners = np.float32([
            [0, 0], [w, 0], [w, h], [0, h]
        ]).reshape(-1, 1, 2)

        # Transform corners into scene coordinates
        box = cv2.perspectiveTransform(
            corners, M
        ).reshape(-1, 2)

        # Reject invalid or very small quadrilaterals
        if not cv2.isContourConvex(box.astype(np.int32)):
            break

        if cv2.contourArea(box) < 1500:
            break

        found.append(box)

        # Expand detected box by 10%
        center = box.mean(axis=0)
        bigger_box = (box - center) * 1.1 + center

        # Remove keypoints inside already detected object
        # This allows detection of another instance
        for k in index:

            if cv2.pointPolygonTest(
                bigger_box.astype(np.float32),
                kp_scene[k].pt,
                False
            ) >= 0:

                available[k] = False

    return found


# STEP 4: Search all database objects

results = {}

for name in names:

    # Each PC tag should appear once
    if name.startswith("PC"):
        results[name] = find_object(name, 1)

    # Multiple monitors and keyboards can exist
    else:
        results[name] = find_object(name, 6)

    print(name, "found:", len(results[name]))


# STEP 5: Visualize matches for PC-02

kp1 = kp_db["PC-02"]
des1 = des_db["PC-02"]

matches = bf.knnMatch(des1, des_scene, k=2)

good = []

for pair in matches:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)

if len(good) >= 4:

    src_pts = np.float32([
        kp1[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst_pts = np.float32([
        kp_scene[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    M, mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, 5.0
    )

    if M is not None:

        # Display only RANSAC inlier matches
        match_image = cv2.drawMatches(
            database["PC-02"], kp1,
            scene, kp_scene,
            good, None,
            matchColor=(0, 255, 0),
            matchesMask=mask.ravel().tolist(),
            flags=2
        )

        plt.imshow(cv2.cvtColor(
            match_image, cv2.COLOR_BGR2RGB
        ))
        plt.axis("off")
        plt.show()


# STEP 6: Draw all detected assets

result = scene.copy()

for name in names:

    if name.startswith("PC"):
        color = (0, 255, 0)

    elif name == "MONITOR":
        color = (255, 200, 0)

    else:
        color = (0, 120, 255)

    for box in results[name]:

        # Draw closed quadrilateral
        cv2.polylines(
            result, [box.astype(np.int32)],
            True, color, 3
        )

        cv2.putText(
            result, name,
            (int(box[0][0]), int(box[0][1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )


# STEP 7: Create inventory

inventory = {}

pc_names = ["PC-01", "PC-02", "PC-03", "PC-04"]

for name in pc_names:

    if len(results[name]) > 0:
        inventory[name] = {
            "MONITOR": 0,
            "KEYBOARD": 0
        }

no_owner = []

# Assign each monitor/keyboard to nearest PC on its right
for item in ["MONITOR", "KEYBOARD"]:

    for box in results[item]:

        item_x = box[:, 0].mean()

        owner = None
        closest = 300

        for pc in inventory:

            tag_x = results[pc][0][:, 0].mean()

            distance = tag_x - item_x

            if distance > 0 and distance < closest:
                closest = distance
                owner = pc

        if owner is None:
            no_owner.append(item)

        else:
            inventory[owner][item] += 1


# Print final inventory
for pc in pc_names:

    if pc not in inventory:
        print(pc, ": not found")

    else:

        monitors = inventory[pc]["MONITOR"]
        keyboards = inventory[pc]["KEYBOARD"]

        status = []

        if monitors == 0:
            status.append("monitor missing")

        if keyboards == 0:
            status.append("keyboard missing")

        print(pc, "Monitors:", monitors,
              "Keyboards:", keyboards,
              "Status:", ", ".join(status) or "ok")

print("Items without PC tag:", no_owner)

plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

# REMEMBER:
# BFMatcher compares descriptors using Euclidean distance.
# knnMatch(k=2) returns two nearest candidates.
# Lowe's ratio test rejects ambiguous matches.
# Smaller ratio threshold = stricter matching.
# queryIdx = reference descriptor index.
# trainIdx = destination descriptor index.
# .pt returns (x,y) keypoint coordinates.
# Homography shape = (3,3).
# Point array shape = (N,1,2).
# Minimum 4 correspondences required for homography.
# This task requires 12 matches and 12 inliers.
# RANSAC threshold = 5 pixels.
# mask contains 1 for inliers and 0 for outliers.
# perspectiveTransform transforms coordinates.
# pointPolygonTest returns:
# Positive = inside, negative = outside, zero = boundary
# when measureDist=False, values are +1, -1 or 0.


# ==========================================================
# TASK 3: WAVELET DENOISING AND ANOMALY DETECTION
#
# Question: Apply DWT to sensor data, remove noise,
# reconstruct signal and detect anomalies using residuals.
# ==========================================================

import pywt

# Generate 1000 normally distributed sensor readings
np.random.seed(0)

sensor_data = np.random.normal(0, 1, 1000)

# STEP 1: Discrete Wavelet Transform
# db4 = Daubechies wavelet
# level=4 means four decomposition levels
coeffs = pywt.wavedec(
    sensor_data, "db4", level=4
)

print("Coefficient arrays:", len(coeffs))

# Output:
# [cA4, cD4, cD3, cD2, cD1]
# cA = approximation coefficients
# cD = detail coefficients

# STEP 2: Estimate noise using finest detail coefficients
sigma = np.median(np.abs(coeffs[-1])) / 0.6745

# Universal threshold
threshold = sigma * np.sqrt(
    2 * np.log(len(sensor_data))
)

print("Threshold:", threshold)

# STEP 3: Apply soft thresholding
# Keep approximation coefficients unchanged
new_coeffs = [coeffs[0]]

# Remove noise from detail coefficients
for c in coeffs[1:]:

    new_coeffs.append(
        pywt.threshold(c, threshold, mode="soft")
    )

# STEP 4: Inverse wavelet transform
denoised = pywt.waverec(new_coeffs, "db4")

# Restore original signal length
denoised = denoised[:len(sensor_data)]

# STEP 5: Calculate residuals
residuals = sensor_data - denoised

# Anomaly threshold = 2 standard deviations
limit = 2 * np.std(residuals)

# Get indices of unusually large residuals
anomalies = np.where(
    np.abs(residuals) > limit
)[0]

print("Anomaly limit:", limit)
print("Anomalies found:", len(anomalies))

# STEP 6: Plot signals and anomalies

plt.figure(figsize=(12, 7))

plt.subplot(2, 1, 1)
plt.plot(sensor_data, label="Sensor Data")
plt.plot(denoised, "--", label="Denoised Signal")
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(residuals, "r", label="Residuals")

plt.scatter(
    anomalies, residuals[anomalies],
    color="g", label="Anomalies", zorder=3
)

plt.legend()
plt.tight_layout()
plt.show()

# REMEMBER:
# wavedec() performs multilevel DWT.
# waverec() performs inverse wavelet reconstruction.
# Level 4 produces 5 coefficient arrays.
# coeffs[0] = approximation (main signal information).
# coeffs[-1] = finest detail coefficients.
#
# Soft threshold:
# abs(c) <= threshold: coefficient becomes zero.
# abs(c) > threshold: magnitude reduced by threshold.
#
# Higher threshold removes more detail/noise.
# Residual = original - reconstructed signal.
# Anomaly condition: abs(residual) > 2*std(residual).
# np.where(...)[0] returns matching indices.
# Flagged anomalies are statistical candidates, not
# confirmed real-world sensor faults.
#
# If pywt is missing:
# pip install PyWavelets


# ==========================================================
# TASK 4: OBJECT DETECTION IN IMAGE AND VIDEO USING SIFT
#
# Question: Locate a reference object in a test image
# and video using SIFT, FLANN and RANSAC homography.
# ==========================================================

reference = cv2.imread("box.png")
test_image = cv2.imread("box_in_scene.png")

sift = cv2.SIFT_create()

# Extract reference features only once
ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

kp1, des1 = sift.detectAndCompute(ref_gray, None)

print("Reference keypoints:", len(kp1))

# FLANN approximate nearest-neighbor matcher
index_params = dict(
    algorithm=1,       # KD-tree algorithm
    trees=5            # Number of KD-trees
)

search_params = dict(
    checks=50          # Search effort
)

flann = cv2.FlannBasedMatcher(
    index_params, search_params
)

# Reference image corners
h, w = ref_gray.shape

corners = np.float32([
    [0, 0], [w, 0], [w, h], [0, h]
]).reshape(-1, 1, 2)


# Function works for both image and video frame
def find_object(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    kp2, des2 = sift.detectAndCompute(gray, None)

    output = frame.copy()

    found = False
    inliers = 0
    good = []

    # Check that enough descriptors exist
    if des1 is not None and des2 is not None and len(kp2) > 2:

        matches = flann.knnMatch(des1, des2, k=2)

        # Lowe's ratio test (stricter than Task 2)
        for m in matches:

            if len(m) == 2:
                if m[0].distance < 0.7 * m[1].distance:
                    good.append(m[0])

        # Require at least 10 good matches
        if len(good) >= 10:

            src_pts = np.float32([
                kp1[m.queryIdx].pt for m in good
            ]).reshape(-1, 1, 2)

            dst_pts = np.float32([
                kp2[m.trainIdx].pt for m in good
            ]).reshape(-1, 1, 2)

            # Estimate homography
            M, mask = cv2.findHomography(
                src_pts, dst_pts, cv2.RANSAC, 5.0
            )

            if M is not None:

                # Count geometrically correct matches
                inliers = int(mask.sum())

                # Map reference corners onto current frame
                box = cv2.perspectiveTransform(corners, M)

                if inliers >= 10 and cv2.isContourConvex(
                    np.int32(box)
                ):

                    found = True

                    cv2.polylines(
                        output, [np.int32(box)],
                        True, (0, 255, 0), 3
                    )

    # Display detection status
    if found:

        cv2.putText(
            output, "Found " + str(inliers),
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

    else:

        cv2.putText(
            output, "Not Found",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255), 2
        )

    return output, found, inliers, kp2, good


# STEP 1: Test on image
result, found, inliers, kp2, good = find_object(test_image)

print("Good matches:", len(good))
print("Inliers:", inliers)

# Visualize ratio-test matches
match_image = cv2.drawMatches(
    reference, kp1, result, kp2,
    good, None, flags=2
)

plt.imshow(cv2.cvtColor(match_image, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# STEP 2: Apply same function on video frames

cap = cv2.VideoCapture("test_video.mp4")

# Read video properties
fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    "result_video.mp4",
    fourcc, fps, (width, height)
)

frame_no = 0
found_count = 0
inliers_list = []
saved_frames = {}

while True:

    # ret indicates whether frame was read successfully
    ret, frame = cap.read()

    if not ret:
        break

    # Detect object independently in every frame
    result, found, inliers, kp2, good = find_object(frame)

    out.write(result)

    inliers_list.append(inliers)

    if found:
        found_count += 1

    if frame_no in [0, 30, 60, 75, 95, 120, 149]:
        saved_frames[frame_no] = result

    frame_no += 1

# Release video resources
cap.release()
out.release()

print("Total frames:", frame_no)
print("Object found in:", found_count, "frames")

# Plot inlier count across frames
plt.plot(inliers_list)

# Minimum required inliers
plt.axhline(10, color="r", linestyle="--")

plt.title("Inliers per Frame")
plt.show()

# REMEMBER:
# FLANN = Fast Library for Approximate Nearest Neighbors.
# BF searches descriptors directly.
# FLANN uses approximate nearest-neighbor search.
# algorithm=1 means KD-tree.
# More checks generally improve search accuracy but
# increase computation.
# Lowe ratio = 0.7.
# RANSAC threshold = 5.0.
# Minimum accepted good matches/inliers = 10.
# Reference features calculated once to save computation.
# This performs frame-by-frame detection, not a separate
# temporal tracking algorithm.
# VideoWriter size is (width,height), NOT (height,width).


# ==========================================================
# TASK 5: PANORAMA STITCHING USING SIFT AND HOMOGRAPHY
#
# Question: Stitch three overlapping images, compare
# simple stitching and weighted blending, crop borders.
# ==========================================================

img1 = cv2.imread("boat1.jpg")
img2 = cv2.imread("boat2.jpg")
img3 = cv2.imread("boat3.jpg")

# Resize images for faster processing
img1 = cv2.resize(img1, (1000, 667))
img2 = cv2.resize(img2, (1000, 667))
img3 = cv2.resize(img3, (1000, 667))

images = [img1, img2, img3]

# STEP 1: Extract SIFT features
sift = cv2.SIFT_create()

keypoints = []
descriptors = []

for img in images:

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kp, des = sift.detectAndCompute(gray, None)

    keypoints.append(kp)
    descriptors.append(des)

    print("Keypoints:", len(kp))

bf = cv2.BFMatcher()


# STEP 2: Find homography from image a to image b
def get_homography(a, b):

    matches = bf.knnMatch(
        descriptors[a], descriptors[b], k=2
    )

    good = []

    # Lowe's ratio test
    for pair in matches:

        if len(pair) == 2:
            m, n = pair

            if m.distance < 0.75 * n.distance:
                good.append(m)

    src_pts = np.float32([
        keypoints[a][m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst_pts = np.float32([
        keypoints[b][m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    # RANSAC reprojection threshold = 4 pixels
    H, mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, 4.0
    )

    print("Good matches:", len(good))
    print("Inliers:", int(mask.sum()))

    return H, good, mask


# STEP 3: Use middle image as reference/base

# Image 1 mapped onto Image 2
H1, good1, mask1 = get_homography(0, 1)

# Image 3 mapped onto Image 2
H3, good3, mask3 = get_homography(2, 1)

# Middle image needs no transformation
H2 = np.eye(3)

H_list = [H1, H2, H3]

# Display inlier matches between image 1 and image 2
match_image = cv2.drawMatches(
    img1, keypoints[0],
    img2, keypoints[1],
    good1, None,
    matchColor=(0, 255, 0),
    matchesMask=mask1.ravel().tolist(),
    flags=2
)


# STEP 4: Calculate final panorama dimensions

all_corners = []

for i in range(3):

    h, w = images[i].shape[:2]

    corners = np.float32([
        [0, 0], [w, 0], [w, h], [0, h]
    ]).reshape(-1, 1, 2)

    # Find where corners move after transformation
    moved = cv2.perspectiveTransform(
        corners, H_list[i]
    )

    all_corners.append(moved)

# Combine corners of all 3 images
all_corners = np.concatenate(all_corners)

# Find extreme transformed coordinates
x_min, y_min = np.floor(
    all_corners.min(axis=0).ravel()
).astype(int)

x_max, y_max = np.ceil(
    all_corners.max(axis=0).ravel()
).astype(int)

# Translation matrix shifts negative coordinates
# into the positive panorama canvas
T = np.array([
    [1, 0, -x_min],
    [0, 1, -y_min],
    [0, 0, 1]
], dtype=float)

pano_w = x_max - x_min
pano_h = y_max - y_min

print("Panorama size:", pano_w, pano_h)


# STEP 5: Warp all images into same canvas

warped = []
weights = []

for i in range(3):

    # First apply homography, then translation
    img_warp = cv2.warpPerspective(
        images[i],
        T @ H_list[i],
        (pano_w, pano_h)
    )

    # Create mask identifying valid image region
    mask = cv2.warpPerspective(
        np.ones(images[i].shape[:2], np.uint8),
        T @ H_list[i],
        (pano_w, pano_h),
        flags=cv2.INTER_NEAREST
    )

    # Pixels far from image boundary receive higher weight
    weight = cv2.distanceTransform(
        mask, cv2.DIST_L2, 5
    )

    warped.append(img_warp.astype(np.float32))
    weights.append(weight)


# STEP 6: Simple stitching without blending

simple = np.zeros(
    (pano_h, pano_w, 3), np.uint8
)

for img_warp in warped:

    # Find non-black pixels
    filled = img_warp.sum(axis=2) > 0

    # Later images overwrite previous images
    simple[filled] = img_warp[filled].astype(np.uint8)


# STEP 7: Weighted blending

total_weight = weights[0] + weights[1] + weights[2]

# Prevent division by zero
total_weight[total_weight == 0] = 1

panorama = np.zeros(
    (pano_h, pano_w, 3), np.float32
)

for i in range(3):

    # Convert weight shape (H,W) into (H,W,1)
    # so same weight is applied to all 3 color channels
    panorama += warped[i] * weights[i][:, :, None]

# Weighted average of overlapping images
panorama = panorama / total_weight[:, :, None]

panorama = panorama.astype(np.uint8)


# STEP 8: Crop black borders

filled = (weights[0] + weights[1] + weights[2]) > 0

# Keep rows having more than 98% valid pixels
rows = np.where(filled.mean(axis=1) > 0.98)[0]

final = panorama

if len(rows) > 0:

    # Keep columns having more than 98% valid pixels
    cols = np.where(
        filled[rows[0]:rows[-1] + 1].mean(axis=0) > 0.98
    )[0]

    if len(cols) > 0:

        final = panorama[
            rows[0]:rows[-1] + 1,
            cols[0]:cols[-1] + 1
        ]

# Save final panorama
cv2.imwrite("panorama.jpg", final)

# Compare results
plt.figure(figsize=(18, 11))

plt.subplot(3, 1, 1)
plt.imshow(cv2.cvtColor(simple, cv2.COLOR_BGR2RGB))
plt.title("Without Blending")
plt.axis("off")

plt.subplot(3, 1, 2)
plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
plt.title("With Blending")
plt.axis("off")

plt.subplot(3, 1, 3)
plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
plt.title("Final Panorama")
plt.axis("off")

plt.tight_layout()
plt.show()

# REMEMBER:
# Homography maps corresponding points between images.
# Middle image uses identity matrix np.eye(3).
# perspectiveTransform transforms POINTS.
# warpPerspective transforms entire IMAGE.
# T @ H = apply homography first, translation second.
# Translation prevents negative coordinates being cropped.
# Distance transform gives higher weight to interior pixels.
# Simple stitching may produce visible seams.
# Weighted blending produces smoother transitions.
# Blending formula:
# Result = sum(weight_i * image_i) / sum(weight_i).
# float32 prevents overflow during weighted calculations.
# [:,:,None] adds a channel dimension for broadcasting.
# Simple non-black mask may incorrectly skip real black pixels.
# Cropping uses an image-specific 98% validity rule.


# ==========================================================
# TASK 6: ROAD LANE DETECTION USING HOUGH LINES
#
# Question: Detect road lanes in images and video using
# Canny, ROI masking and probabilistic Hough transform.
# ==========================================================

# STEP 1: Function to combine multiple line segments
# into one left lane and one right lane

def average_lines(lines, h):

    # Top endpoint of final lane
    top = int(0.62 * h)

    left_x = []
    left_y = []

    right_x = []
    right_y = []

    for x1, y1, x2, y2 in lines:

        # Avoid division by zero for vertical lines
        if x1 == x2:
            continue

        # Slope of line segment
        slope = (y2 - y1) / (x2 - x1)

        # Left lane: negative slope
        if slope < -0.5:

            left_x += [x1, x2]
            left_y += [y1, y2]

        # Right lane: positive slope
        elif slope > 0.5:

            right_x += [x1, x2]
            right_y += [y1, y2]

    left_line = None
    right_line = None

    # Fit line using all left-lane endpoints
    if len(left_x) > 0:

        # Fit x = a*y + b
        a, b = np.polyfit(left_y, left_x, 1)

        left_line = (
            int(a * h + b), h,
            int(a * top + b), top
        )

    # Fit line using all right-lane endpoints
    if len(right_x) > 0:

        a, b = np.polyfit(right_y, right_x, 1)

        right_line = (
            int(a * h + b), h,
            int(a * top + b), top
        )

    return left_line, right_line


# STEP 2: Draw final lane lines and green road region

def draw_lanes(image, left_line, right_line):

    # Empty color image
    layer = np.zeros_like(image)

    # Fill area between lanes if both are available
    if left_line is not None and right_line is not None:

        points = np.array([[
            (left_line[0], left_line[1]),
            (left_line[2], left_line[3]),
            (right_line[2], right_line[3]),
            (right_line[0], right_line[1])
        ]], np.int32)

        cv2.fillPoly(layer, points, (0, 70, 0))

    # Draw red lane lines on top of filled region
    if left_line is not None:

        cv2.line(
            layer,
            (left_line[0], left_line[1]),
            (left_line[2], left_line[3]),
            (0, 0, 255), 12
        )

    if right_line is not None:

        cv2.line(
            layer,
            (right_line[0], right_line[1]),
            (right_line[2], right_line[3]),
            (0, 0, 255), 12
        )

    # Overlay lane layer on original image
    return cv2.addWeighted(image, 1, layer, 0.6, 0)


# STEP 3: Complete lane detection pipeline

def lane_detection(image):

    h, w = image.shape[:2]

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Gaussian blur (sigma automatically calculated)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect road edges
    edges = cv2.Canny(blurred, 50, 150)

    # Trapezoidal region of interest
    roi_points = np.array([[
        (int(0.05 * w), h),
        (int(0.45 * w), int(0.6 * h)),
        (int(0.55 * w), int(0.6 * h)),
        (int(0.97 * w), h)
    ]], np.int32)

    # Black mask of same dimensions as edge map
    mask = np.zeros_like(edges)

    # Make road region white
    cv2.fillPoly(mask, roi_points, 255)

    # Keep edges only inside road region
    roi_edges = cv2.bitwise_and(edges, mask)

    # Probabilistic Hough line transform
    lines = cv2.HoughLinesP(
        roi_edges,
        2,                 # Rho resolution
        np.pi / 180,       # Theta resolution
        40,                # Voting threshold
        minLineLength=30,  # Minimum segment length
        maxLineGap=150     # Maximum gap to connect
    )

    # No detected lines
    if lines is None:
        return image, None, None

    # Shape (N,1,4) becomes (N,4)
    lines = lines.reshape(-1, 4)

    # Combine detected segments into final lanes
    left_line, right_line = average_lines(lines, h)

    result = draw_lanes(image, left_line, right_line)

    return result, left_line, right_line


# STEP 4: Test on all three road images

files = [
    "solidWhiteCurve.jpg",
    "solidWhiteRight.jpg",
    "solidYellowLeft.jpg"
]

plt.figure(figsize=(18, 10))

for i in range(3):

    img = cv2.imread(files[i])

    result, left_line, right_line = lane_detection(img)

    print("Left lane:", left_line)
    print("Right lane:", right_line)

    plt.subplot(2, 3, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(files[i])
    plt.axis("off")

    plt.subplot(2, 3, i + 4)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("Detected Lanes")
    plt.axis("off")

plt.tight_layout()
plt.show()


# STEP 5: Apply lane detection on video

cap = cv2.VideoCapture("solidWhiteRight.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    "lanes_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (width, height)
)

frame_count = 0
both_found = 0
saved_frames = []

while True:

    ret, frame = cap.read()

    if not ret:
        break

    result, left_line, right_line = lane_detection(frame)

    out.write(result)

    frame_count += 1

    if left_line is not None and right_line is not None:
        both_found += 1

    if frame_count in [1, 60, 120, 200]:
        saved_frames.append(result)

cap.release()
out.release()

print("Total frames:", frame_count)
print("Both lanes found in:", both_found, "frames")

# REMEMBER:
# ROI = Region of Interest.
# ROI removes irrelevant edges outside the road.
# HoughLines returns (rho,theta).
# HoughLinesP returns (x1,y1,x2,y2).
# HoughLinesP detects finite line segments.
# minLineLength: reject short segments.
# maxLineGap: maximum gap between connected segments.
# Left lane slope < -0.5.
# Right lane slope > 0.5.
# Nearly horizontal lines are ignored.
# np.polyfit(y,x,1) fits x = a*y + b.
# Degree 1 means straight-line fitting.
# addWeighted formula:
# result = image*1 + layer*0.6 + 0.
# This implementation approximates lanes as straight lines,
# even when the actual road is curved.


# ==========================================================
# TASK 7: COIN DETECTION USING HOUGH CIRCLE TRANSFORM
#
# Question: Detect and count coins, classify small/big
# coins, test different param2 values and another image.
# ==========================================================

image = cv2.imread("coins.png")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Median blur reduces noise and internal coin details
blurred = cv2.medianBlur(gray, 5)

# Canny edges for visualization only
edges = cv2.Canny(blurred, 50, 100)

# STEP 1: Detect circles

circles = cv2.HoughCircles(
    blurred,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=25,
    param1=100,
    param2=30,
    minRadius=12,
    maxRadius=40
)

# HoughCircles takes blurred GRAYSCALE image,
# not the separately calculated Canny edge map.

result = image_rgb.copy()
count = 0

if circles is not None:

    # Shape (1,N,3) becomes (N,3)
    # Each circle contains (center_x,center_y,radius)
    circles = np.round(circles[0]).astype(int)

    for x, y, r in circles:

        count += 1

        # Draw circle boundary
        cv2.circle(result, (x, y), r, (0, 255, 0), 2)

        # Draw center
        cv2.circle(result, (x, y), 2, (255, 0, 0), 3)

        # Label coin number
        cv2.putText(
            result, str(count),
            (x - 8, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 0, 255), 2
        )

print("Total coins:", count)

plt.imshow(result)
plt.axis("off")
plt.show()


# STEP 2: Classify small and big coins using radius

small = 0
big = 0

size_result = image_rgb.copy()

if circles is not None and len(circles) > 0:

    # Extract third column (radius)
    radius = circles[:, 2]

    # Midpoint between minimum and maximum radius
    middle = (radius.min() + radius.max()) / 2

    for x, y, r in circles:

        if r < middle:

            small += 1

            cv2.circle(
                size_result, (x, y), r, (0, 200, 255), 2
            )

        else:

            big += 1

            cv2.circle(
                size_result, (x, y), r, (255, 0, 0), 2
            )

    plt.hist(radius, bins=15)
    plt.title("Radius of Coins")
    plt.show()

print("Small coins:", small)
print("Big coins:", big)


# STEP 3: Experiment with different param2 values

values = [15, 30, 50]

plt.figure(figsize=(16, 4))

for i in range(3):

    c = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=25,
        param1=100,
        param2=values[i],
        minRadius=12,
        maxRadius=40
    )

    temp = image_rgb.copy()
    n = 0

    if c is not None:

        for x, y, r in np.round(c[0]).astype(int):

            cv2.circle(
                temp, (x, y), r, (0, 255, 0), 2
            )

            n += 1

    plt.subplot(1, 3, i + 1)
    plt.imshow(temp)
    plt.title("param2=" + str(values[i]) +
              ", found=" + str(n))
    plt.axis("off")

plt.tight_layout()
plt.show()


# STEP 4: Apply Hough circles to second image

image2 = cv2.imread("smarties.png")

gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

blurred2 = cv2.medianBlur(gray2, 5)

circles2 = cv2.HoughCircles(
    blurred2,
    cv2.HOUGH_GRADIENT,
    dp=1,
    minDist=30,
    param1=100,
    param2=30,
    minRadius=15,
    maxRadius=50
)

result2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)

count2 = 0

if circles2 is not None:

    for x, y, r in np.round(circles2[0]).astype(int):

        count2 += 1

        cv2.circle(result2, (x, y), r, (0, 255, 0), 2)
        cv2.circle(result2, (x, y), 2, (255, 0, 0), 3)

print("Total in second image:", count2)

plt.imshow(result2)
plt.axis("off")
plt.show()

# REMEMBER:
# Circle equation: (x-a)^2 + (y-b)^2 = r^2.
# Circle parameters: center (a,b) and radius r.
# dp = inverse ratio of accumulator resolution
# to image resolution.
# dp=1 means same resolution.
# Larger dp means lower accumulator resolution.
# minDist = minimum distance between circle centers.
# Small minDist may produce duplicate circles.
# Large minDist may miss nearby circles.
# param1 = upper internal Canny threshold.
# Lower internal Canny threshold is half of param1.
# param2 = circle-center accumulator threshold.
# Lower param2 generally detects more circles,
# including false detections.
# Higher param2 may miss real circles.
# minRadius/maxRadius restrict allowed circle sizes.
# Small/big classification here uses radius midpoint,
# not actual physical coin denominations.


# ==========================================================
# TASK 8: SECURITY ZONE AND INTRUSION DETECTION
#
# Question: Detect moving/new objects in video using
# background subtraction and boundary detection.
# Trigger alarm when an object enters a security zone.
# ==========================================================

video_path = "vtest.avi"

# Use 0 instead of filename for webcam

# Polygon coordinates of security zone
zone = np.array([
    [360, 385],
    [560, 405],
    [610, 525],
    [330, 525]
], np.int32)


# STEP 1: Read first frame and visualize security zone

cap = cv2.VideoCapture(video_path)

ret, first_frame = cap.read()

cap.release()

if ret:

    zone_image = first_frame.copy()

    cv2.polylines(
        zone_image, [zone], True, (0, 0, 255), 2
    )

    cv2.putText(
        zone_image, "SECURITY ZONE",
        (330, 375),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 0, 255), 2
    )

    plt.imshow(cv2.cvtColor(
        zone_image, cv2.COLOR_BGR2RGB
    ))

    plt.axis("off")
    plt.show()


# STEP 2: Simulate an abandoned bag
# Artificial bag is inserted from frame 450 onward

def add_bag(frame):

    x, y = 375, 445

    # Filled rectangle represents bag body
    cv2.rectangle(
        frame, (x, y), (x + 38, y + 30),
        (25, 35, 70), -1
    )

    # Bag outline
    cv2.rectangle(
        frame, (x, y), (x + 38, y + 30),
        (10, 15, 30), 2
    )

    # Bag handle
    cv2.rectangle(
        frame, (x + 12, y - 8), (x + 26, y),
        (10, 15, 30), 2
    )

    return frame


# STEP 3: Open video and create output writer

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    "security_result.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps, (width, height)
)

# Create binary security zone mask
zone_mask = np.zeros((height, width), np.uint8)

cv2.fillPoly(zone_mask, [zone], 255)


# STEP 4: Create background subtractor

bg = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=40,
    detectShadows=True
)

# MOG2 separates foreground objects from background

# Small kernel removes noise
kernel_small = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (3, 3)
)

# Larger kernel fills gaps
kernel_big = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (9, 9)
)

frame_no = 0
alarm_frames = 0
alarm_on = False
alarm_list = []
saved_frames = {}


# STEP 5: Process video frame by frame

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Simulate stationary bag from frame 450
    if frame_no >= 450:
        frame = add_bag(frame)

    # First 60 frames: learn background
    if frame_no < 60:

        fg_mask = bg.apply(frame)

    else:

        # Very slow background learning
        # Prevent stationary bag from quickly becoming
        # part of background
        fg_mask = bg.apply(frame, learningRate=0.0001)

    # MOG2 mask values:
    # 0 = background
    # 127 = shadow
    # 255 = foreground

    # Remove shadows and keep actual foreground
    _, fg_mask = cv2.threshold(
        fg_mask, 200, 255, cv2.THRESH_BINARY
    )


    # STEP 6: Clean foreground mask

    # Opening = erosion followed by dilation
    # Removes small unwanted blobs
    fg_mask = cv2.morphologyEx(
        fg_mask, cv2.MORPH_OPEN, kernel_small
    )

    # Closing = dilation followed by erosion
    # Fills small holes
    fg_mask = cv2.morphologyEx(
        fg_mask, cv2.MORPH_CLOSE, kernel_big
    )

    # Expand and connect foreground regions
    fg_mask = cv2.dilate(
        fg_mask, None, iterations=2
    )


    # STEP 7: Boundary detection using contours

    contours, _ = cv2.findContours(
        fg_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = frame.copy()

    objects_in_zone = 0

    # Ignore detections during background warm-up
    if frame_no >= 60:

        for c in contours:

            # Ignore small noise regions
            if cv2.contourArea(c) < 350:
                continue

            # Bounding rectangle of foreground object
            x, y, w, h = cv2.boundingRect(c)

            # Bottom center point of object
            foot = (x + w // 2, y + h)

            # Check if bottom center is inside security zone
            foot_inside = cv2.pointPolygonTest(
                zone, foot, False
            ) >= 0


            # STEP 8: Calculate object-zone overlap

            # Extract foreground pixels inside bounding box
            obj = fg_mask[y:y + h, x:x + w]

            # Extract pixels that also belong to zone
            obj_in_zone = cv2.bitwise_and(
                obj,
                zone_mask[y:y + h, x:x + w]
            )

            # Fraction of foreground pixels inside zone
            # max(1,...) prevents division by zero
            overlap = (
                np.count_nonzero(obj_in_zone) /
                max(1, np.count_nonzero(obj))
            )

            # Intrusion if foot is inside OR overlap >30%
            if foot_inside or overlap > 0.3:

                color = (0, 0, 255)
                objects_in_zone += 1

            else:

                color = (0, 255, 0)

            # Draw actual object boundary
            cv2.drawContours(
                result, [c], -1, color, 2
            )

            # Draw bounding rectangle
            cv2.rectangle(
                result, (x, y), (x + w, y + h),
                color, 1
            )


    # STEP 9: Trigger alarm

    if objects_in_zone > 0:

        alarm_frames += 1

        # Red security zone
        cv2.polylines(
            result, [zone], True, (0, 0, 255), 3
        )

        # Red alarm banner
        cv2.rectangle(
            result, (0, 0), (width, 45),
            (0, 0, 255), -1
        )

        cv2.putText(
            result, "ALARM! Object in security zone",
            (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (255, 255, 255), 2
        )

        # Print only when alarm changes from OFF to ON
        if not alarm_on:

            print(
                "Alarm started at frame", frame_no,
                "Time:", round(frame_no / fps, 1), "sec"
            )

        alarm_on = True

    else:

        # No object inside security zone
        cv2.polylines(
            result, [zone], True, (0, 200, 255), 2
        )

        cv2.putText(
            result, "Clear", (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 200, 0), 2
        )

        if alarm_on:
            print("Alarm stopped at frame", frame_no)

        alarm_on = False


    # STEP 10: Save results

    alarm_list.append(objects_in_zone)

    out.write(result)

    # Save selected frames and foreground masks
    if frame_no in [200, 455, 560, 610]:

        saved_frames[frame_no] = (
            result.copy(), fg_mask.copy()
        )

    frame_no += 1


cap.release()
out.release()

print("Total frames:", frame_no)
print("Frames with alarm:", alarm_frames)


# STEP 11: Display saved frames and masks

plt.figure(figsize=(18, 8))

i = 1

for f in saved_frames:

    plt.subplot(2, 4, i)

    plt.imshow(cv2.cvtColor(
        saved_frames[f][0], cv2.COLOR_BGR2RGB
    ))

    plt.title("Frame " + str(f))
    plt.axis("off")

    plt.subplot(2, 4, i + 4)
    plt.imshow(saved_frames[f][1], cmap="gray")
    plt.title("Mask")
    plt.axis("off")

    i += 1

plt.tight_layout()
plt.show()


# STEP 12: Plot objects detected inside zone

plt.figure(figsize=(14, 4))

plt.plot(alarm_list, color="red")

# Frame where simulated bag was introduced
plt.axvline(
    450, color="black",
    linestyle="--", label="Bag placed"
)

plt.title("Objects in Zone per Frame")
plt.xlabel("Frame")
plt.legend()
plt.show()

# REMEMBER:
# MOG2 = Mixture of Gaussians background subtraction.
# history=300 controls background model history.
# varThreshold=40 controls foreground sensitivity.
# Larger varThreshold generally makes detection less sensitive.
# detectShadows=True marks shadows as 127.
# Threshold=200 removes shadow pixels.
# First 60 frames used for background learning.
# learningRate=0.0001 means very slow adaptation.
# Stationary objects can eventually become background.
# Opening removes noise.
# Closing fills holes.
# RETR_EXTERNAL retrieves outermost contours only.
# CHAIN_APPROX_SIMPLE compresses redundant contour points.
# contourArea() returns contour area.
# boundingRect() returns (x,y,w,h).
# drawContours(...,-1,...) draws all supplied contours.
# pointPolygonTest(...,False) tests point location.
# >=0 includes points on polygon boundary.
# Intrusion = foot inside OR foreground overlap >30%.
# Alarm triggers for any accepted object in zone.
# Frame time = frame_number / fps.
# Bag is simulated, not an actual detected bag class.
# This detects foreground regions, not object identities.


# ==========================================================
# COMMON DISPLAY CODE
# ==========================================================

# Display grayscale or binary image:
# plt.imshow(gray, cmap="gray")
# plt.axis("off")
# plt.show()

# Display BGR color image in Matplotlib:
# plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
# plt.axis("off")
# plt.show()

# If image is already RGB, do not convert again.

# Display multiple images:
#
# images = [image_rgb, gray, blurred, edges]
# titles = ["Original", "Gray", "Blurred", "Edges"]
#
# plt.figure(figsize=(12,8))
#
# for i in range(len(images)):
#     plt.subplot(2,2,i+1)
#     plt.imshow(images[i], cmap="gray")
#     plt.title(titles[i])
#     plt.axis("off")
#
# plt.tight_layout()
# plt.show()


# ==========================================================
# LAST-MINUTE THEORY AND MCQ REVISION
# ==========================================================

# ---------------- WAVELETS ----------------
#
# CWT: continuous scaling and translation.
# Morlet wavelet: oscillatory signal analysis.
#
# DWT: discrete scaling and translation.
# Families: Haar, Daubechies, Symlet.
# Applications: compression, denoising, feature extraction.
#
# WPT: extension of DWT with flexible subband decomposition.
#
# Inverse wavelet transform: signal/image reconstruction.
#
# Wavelets are useful for non-stationary signals.


# ---------------- EDGE DETECTION ----------------
#
# Sobel X kernel:
# [-1, 0, 1]
# [-2, 0, 2]
# [-1, 0, 1]
#
# Sobel Y kernel:
# [-1,-2,-1]
# [ 0, 0, 0]
# [ 1, 2, 1]
#
# Magnitude = sqrt(Gx^2 + Gy^2).
#
# Sobel: first derivative, directional gradients.
# Canny: thin, accurate and continuous edges.
# LoG: second derivative and zero crossings.
#
# Gaussian smoothing reduces noise.
# NMS thins edges.
# Hysteresis connects valid weak edges.


# ---------------- HOUGH TRANSFORM ----------------
#
# Introduced by Paul Hough in 1962.
#
# Main steps:
# 1. Parameter space
# 2. Voting
# 3. Peak detection
# 4. Back-transformation
#
# Manual line equation: y = m*x + b.
# OpenCV line equation: rho = x*cos(theta) + y*sin(theta).
#
# Line parameter space = 2D.
# Circle parameter space = 3D.
#
# HoughLines: infinite line parameters (rho,theta).
# HoughLinesP: finite segments (x1,y1,x2,y2).
# HoughCircles: (x,y,radius).
#
# Higher accumulator threshold generally means
# fewer accepted detections.


# ---------------- SIFT ----------------
#
# 1. Scale-space extrema detection using DoG.
# 2. Keypoint localization using 3D quadratic fitting.
# 3. Orientation assignment.
# 4. Descriptor generation.
# 5. Keypoint matching.
# 6. Outlier rejection using RANSAC.
# 7. Homography estimation.
#
# Extrema comparison = 26 neighbors.
# Descriptor = 4*4*8 = 128 values.
# Descriptor matrix = (N,128).
# SIFT descriptors are normally float32.
#
# Scale invariance: scale-space detection.
# Rotation invariance: orientation assignment.
#
# BFMatcher: direct descriptor comparison.
# FLANN: approximate nearest-neighbor matching.
# Lowe ratio test: reject ambiguous descriptor matches.
# RANSAC: reject geometrically inconsistent matches.
#
# Homography: 3x3 matrix.
# Minimum correspondences: 4 non-collinear point pairs.
# RANSAC mask: 1=inlier, 0=outlier.


# ==========================================================
# IMPORTANT FUNCTION DIFFERENCES
# ==========================================================

# cv2.Sobel():
# First-order directional gradients.

# cv2.Laplacian():
# Second-order derivative response.

# cv2.Canny():
# Binary edge map.

# cv2.HoughLines():
# Returns line parameters (rho,theta).

# cv2.HoughLinesP():
# Returns segment endpoints (x1,y1,x2,y2).

# cv2.HoughCircles():
# Returns circle center and radius.

# cv2.SIFT_create():
# Creates SIFT feature detector.

# sift.detectAndCompute():
# Returns keypoints and descriptors.

# bf.knnMatch(...,k=2):
# Finds two nearest descriptor matches.

# cv2.findHomography():
# Returns transformation matrix and inlier mask.

# cv2.perspectiveTransform():
# Transforms point coordinates.

# cv2.warpPerspective():
# Transforms entire image.

# cv2.fillPoly():
# Fills polygon region.

# cv2.polylines():
# Draws polygon outline.

# cv2.pointPolygonTest():
# Checks whether point is inside/outside polygon.

# cv2.findContours():
# Extracts object boundaries.

# cv2.boundingRect():
# Returns x,y,width,height.

# cv2.distanceTransform():
# Distance to nearest zero pixel.

# cv2.addWeighted():
# Combines two images using weighted addition.

# pywt.wavedec():
# Multilevel discrete wavelet decomposition.

# pywt.waverec():
# Inverse wavelet reconstruction.

# np.diff():
# Difference between consecutive array values.

# np.median():
# Median value.

# np.polyfit(...,1):
# Fits a straight line.

# np.eye(3):
# Creates 3x3 identity matrix.

# np.count_nonzero():
# Counts nonzero array elements.

# np.where(condition)[0]:
# Returns indices for a 1D condition.

# cap.read():
# Returns success flag and video frame.

# out.write(frame):
# Writes processed frame into output video.

# cap.release(), out.release():
# Release video resources.


# ==========================================================
# IMPORTANT TASK PARAMETERS
# ==========================================================

# TASK 1:
# Canny = 50,150
# Hough votes = 60
# Angle tolerance = 2 degrees
# Duplicate line tolerance = 3 pixels
# Monitor aspect ratio = 1.2-2.2
# Edge support >85%
# ON brightness >80
# Row grouping distance <60 pixels

# TASK 2:
# BFMatcher with NORM_L2
# Lowe ratio = 0.75
# Minimum matches/inliers = 12
# RANSAC threshold = 5
# Minimum box area = 1500
# Expanded box factor = 1.1
# PC ownership distance <300

# TASK 3:
# Wavelet = db4
# Levels = 4
# Readings = 1000
# Soft thresholding
# Anomaly threshold = 2*standard deviation

# TASK 4:
# FLANN algorithm=1, trees=5, checks=50
# Lowe ratio = 0.7
# Minimum matches/inliers = 10
# RANSAC threshold = 5

# TASK 5:
# Resize = (1000,667)
# Lowe ratio = 0.75
# RANSAC threshold = 4
# Middle image = reference
# Crop validity threshold = 98%

# TASK 6:
# Canny = 50,150
# Hough rho resolution = 2
# Hough votes = 40
# minLineLength = 30
# maxLineGap = 150
# Left slope < -0.5
# Right slope > 0.5

# TASK 7:
# Median blur = 5
# dp = 1.2
# minDist = 25
# param1 = 100
# param2 = 30
# Radius range = 12-40
# Experiment param2 = 15,30,50

# TASK 8:
# MOG2 history = 300
# varThreshold = 40
# Warm-up = 60 frames
# learningRate = 0.0001
# Shadow removal threshold = 200
# Opening kernel = 3x3
# Closing kernel = 9x9
# Minimum contour area = 350
# Intrusion overlap >30%
# Simulated bag starts at frame 450

# ==========================================================
# END OF CV LAB 06 CHEAT SHEET
# ==========================================================

# ----------------------------------------------- END LAB 6 -------------------------------------------------------------------------

# ----------------------------------------------- LAB 7 -------------------------------------------------------------------------

# =====================================================================
#                  COMPUTER VISION LAB 7 - CHEAT SHEET
# =====================================================================
#
# CONTENTS (Use Ctrl + F to search):
#
# Q1(a) - 2D Translation, Rotation, Scaling, Shearing
# Q1(b) - 3D Cube Rotation and Translation
# Q1(c) - Homogeneous Coordinates
# Q1(d) - Affine Transformation and Straight Lines
# Q1(e) - Projective Transformation / Tilted Page Correction
# Q2    - Forward and Inverse Perspective Transformation
# EXTRA - 3D World to 2D Pixel Projection
# Q3    - Checkerboard Camera Calibration
# Q3    - Reprojection Error
# Q3    - Save and Load Camera Parameters
# Q3    - Static Image Undistortion
# Q3    - Live Webcam Undistortion
# Q4    - COLMAP / Structure from Motion (SfM)
# Q4    - Feature Extraction and Feature Matching
# Q4    - Camera Poses and Sparse Point Cloud
# Q4    - Dense MVS Reconstruction
# Q4    - Poisson Mesh Reconstruction
#
# NOTE:
# Run the common imports first.
# Execute only the section required in the exam.
# Change image paths, coordinates and parameters as required.
# Optional sections can be skipped unless specifically asked.
#
# =====================================================================


# =====================================================================
# SECTION 0: COMMON IMPORTS AND HELPER FUNCTIONS
# =====================================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import urllib.request


# ---------------------------------------------------------------------
# OPTIONAL: DOWNLOAD SAMPLE IMAGES
# Skip downloading if the image is already provided in the exam.
# ---------------------------------------------------------------------

def download(name, folder="images"):

    # Create folder if it does not exist
    os.makedirs(folder, exist_ok=True)

    # Create local image path
    path = os.path.join(folder, name)

    # OpenCV official sample images
    base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"

    # Download only if image does not already exist
    if not os.path.exists(path):
        urllib.request.urlretrieve(base + name, path)

    return path


# Example:
# path = download("building.jpg")
# img = cv2.imread(path)


# ---------------------------------------------------------------------
# HELPER FUNCTION: DISPLAY MULTIPLE IMAGES
# Reuse this function instead of writing many plt.subplot() statements.
# Images should be RGB or grayscale.
# ---------------------------------------------------------------------

def show(images, titles, size=(15, 5)):

    plt.figure(figsize=size)

    for i in range(len(images)):

        # One row, multiple columns
        plt.subplot(1, len(images), i+1)

        plt.imshow(images[i], cmap="gray")
        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# BASIC IMAGE LOADING SYNTAX
# ---------------------------------------------------------------------

# img = cv2.imread("image.jpg")
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# h, w = img.shape[:2]

# OpenCV reads images in BGR format.
# Matplotlib displays images in RGB format.
# img.shape returns (height, width, channels).
# OpenCV output size is specified as (width, height).


# =====================================================================
# Q1(a): 2D IMAGE TRANSFORMATIONS
# Translation, Rotation, Scaling and Shearing
# =====================================================================

# Load image
img = cv2.imread(download("building.jpg"))

# If image is provided in exam:
# img = cv2.imread("image.jpg")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Get image dimensions
h, w = img.shape[:2]


# ---------------------------------------------------------------------
# 1. TRANSLATION: Move image along X and Y directions
# ---------------------------------------------------------------------

tx, ty = 100, 60

# tx = horizontal movement
# ty = vertical movement
# Positive tx moves right.
# Positive ty moves down.

# Translation matrix (2x3)
T = np.float32([
    [1, 0, tx],
    [0, 1, ty]
])

# warpAffine(image, matrix, output_size)
translated = cv2.warpAffine(img, T, (w, h))


# ---------------------------------------------------------------------
# 2. ROTATION: Rotate image around a center
# ---------------------------------------------------------------------

center = (w/2, h/2)
angle = 30
scale = 1.0

# Positive angle = counterclockwise rotation
# Negative angle = clockwise rotation
# Scale 1.0 = original size

# Returns a 2x3 rotation matrix
R = cv2.getRotationMatrix2D(center, angle, scale)

# Apply rotation
rotated = cv2.warpAffine(img, R, (w, h))


# ---------------------------------------------------------------------
# 3. SCALING: Increase or decrease image dimensions
# ---------------------------------------------------------------------

sx, sy = 0.5, 1.2

# sx = horizontal scaling factor
# sy = vertical scaling factor
# Factor > 1 enlarges image.
# Factor < 1 shrinks image.

# Scaling matrix
S = np.float32([
    [sx, 0, 0],
    [0, sy, 0]
])

# Calculate new image dimensions
new_size = (int(w*sx), int(h*sy))

# Apply scaling
scaled = cv2.warpAffine(img, S, new_size)

# Alternative simple resizing:
# scaled = cv2.resize(img, None, fx=sx, fy=sy)


# ---------------------------------------------------------------------
# 4. SHEARING: Slant or tilt image shape
# ---------------------------------------------------------------------

k = 0.3

# Horizontal shear:
# x_new = x + k*y
# y_new = y

Sh = np.float32([
    [1, k, 0],
    [0, 1, 0]
])

# Increase output width to accommodate positive shear
sheared = cv2.warpAffine(img, Sh, (int(w+k*h), h))

# OPTIONAL: Vertical shear matrix
# Sh = np.float32([[1, 0, 0], [k, 1, 0]])
# sheared = cv2.warpAffine(img, Sh, (w, int(h+k*w)))


# ---------------------------------------------------------------------
# DISPLAY ALL TRANSFORMATIONS
# ---------------------------------------------------------------------

show(
    [img, translated, rotated, scaled, sheared],
    ["Original", "Translation", "Rotation", "Scaling", "Shearing"],
    size=(20, 5)
)

# OPTIONAL: Print transformation matrices
print("Translation:\n", T)
print("Rotation:\n", R)
print("Scaling:\n", S)
print("Shearing:\n", Sh)

# OBSERVATIONS:
# Translation changes position.
# Rotation changes orientation.
# Scaling changes size and possibly proportions.
# Shearing changes shape.
# All above use 2x3 affine matrices in OpenCV.
# A fixed output canvas may crop transformed parts of an image.


# =====================================================================
# Q1(b): 3D TRANSFORMATION OF A CUBE
# Rotation by 45 degrees around X, Y and Z axes, then translation
# =====================================================================

# Define 8 vertices (corners) of a cube.
# Every vertex contains (x, y, z).

cube = np.array([
    [-1, -1, -1],
    [ 1, -1, -1],
    [ 1,  1, -1],
    [-1,  1, -1],
    [-1, -1,  1],
    [ 1, -1,  1],
    [ 1,  1,  1],
    [-1,  1,  1]
], dtype=float)


# ---------------------------------------------------------------------
# 1. ROTATION AROUND X-AXIS
# X remains unchanged; Y and Z change.
# ---------------------------------------------------------------------

def rotation_x(deg):

    # NumPy trigonometric functions require radians
    t = np.radians(deg)

    # 4x4 homogeneous rotation matrix
    return np.array([
        [1, 0, 0, 0],
        [0, np.cos(t), -np.sin(t), 0],
        [0, np.sin(t),  np.cos(t), 0],
        [0, 0, 0, 1]
    ])


# ---------------------------------------------------------------------
# 2. ROTATION AROUND Y-AXIS
# Y remains unchanged; X and Z change.
# ---------------------------------------------------------------------

def rotation_y(deg):

    t = np.radians(deg)

    return np.array([
        [np.cos(t), 0, np.sin(t), 0],
        [0, 1, 0, 0],
        [-np.sin(t), 0, np.cos(t), 0],
        [0, 0, 0, 1]
    ])


# ---------------------------------------------------------------------
# 3. ROTATION AROUND Z-AXIS
# Z remains unchanged; X and Y change.
# ---------------------------------------------------------------------

def rotation_z(deg):

    t = np.radians(deg)

    return np.array([
        [np.cos(t), -np.sin(t), 0, 0],
        [np.sin(t),  np.cos(t), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])


# ---------------------------------------------------------------------
# 4. TRANSLATION ALONG X, Y AND Z
# ---------------------------------------------------------------------

def translation(tx, ty, tz):

    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ])


# ---------------------------------------------------------------------
# OPTIONAL: 3D SCALING
# Use if scaling a 3D object is asked.
# ---------------------------------------------------------------------

def scaling(sx, sy, sz):

    return np.array([
        [sx, 0, 0, 0],
        [0, sy, 0, 0],
        [0, 0, sz, 0],
        [0, 0, 0, 1]
    ])


# ---------------------------------------------------------------------
# 5. APPLY TRANSFORMATION TO 3D POINTS
# ---------------------------------------------------------------------

def transform(points, M):

    # Create one extra coordinate for every point
    ones = np.ones((len(points), 1))

    # Convert (x,y,z) into (x,y,z,1)
    homo = np.hstack([points, ones])

    # Apply 4x4 transformation matrix
    # Transpose converts points from Nx4 to 4xN
    out = (M @ homo.T).T

    # Return only X, Y and Z coordinates
    # Last coordinate remains 1 for these affine transforms
    return out[:, :3]


# ---------------------------------------------------------------------
# SHORT VERSION: ONLY COMBINED TRANSFORMATION REQUIRED
# Use this if only transformed coordinates are asked.
# ---------------------------------------------------------------------

# Rightmost matrix is applied first:
# Rotate X, then Y, then Z, then translate.

M = (
    translation(2, 1, 1.5)
    @ rotation_z(45)
    @ rotation_y(45)
    @ rotation_x(45)
)

result = transform(cube, M)

print("Original cube:\n", cube)
print("Transformed cube:\n", result)


# ---------------------------------------------------------------------
# DISPLAY ALL TRANSFORMATIONS USING SIMPLE 3D SCATTER PLOTS
# No need to define cube faces if only displaying vertices.
# ---------------------------------------------------------------------

transforms = {
    "Rotate X": rotation_x(45),
    "Rotate Y": rotation_y(45),
    "Rotate Z": rotation_z(45),
    "Translation": translation(2, 1, 1.5),

    # Combined rotation and translation
    "Combined": (
        translation(2, 1, 1.5)
        @ rotation_z(45)
        @ rotation_y(45)
        @ rotation_x(45)
    )
}

fig = plt.figure(figsize=(20, 5))

# Loop through each transformation
for i, (title, M) in enumerate(transforms.items(), start=1):

    # Apply transformation to cube
    result = transform(cube, M)

    # Create 3D subplot: 1 row, 5 columns
    ax = fig.add_subplot(1, 5, i, projection="3d")

    # Original cube corners in grey
    # .T separates X, Y and Z coordinates
    # * unpacks them into separate arguments
    ax.scatter(*cube.T, color="grey")

    # Transformed cube corners in orange
    ax.scatter(*result.T, color="orange")

    # Keep same limits for easy comparison
    ax.set_xlim(-3, 4)
    ax.set_ylim(-3, 4)
    ax.set_zlim(-3, 4)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_title(title)

plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# OPTIONAL: DRAW COMPLETE CUBE WITH SIX FACES
# Use this instead of scatter plots if solid cube visualization is asked.
# ---------------------------------------------------------------------

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Each face contains indices of its four vertices.
# These are indices, not coordinates.

faces = [
    [0, 1, 2, 3],  # Bottom
    [4, 5, 6, 7],  # Top
    [0, 1, 5, 4],  # Front
    [2, 3, 7, 6],  # Back
    [1, 2, 6, 5],  # Right
    [0, 3, 7, 4]   # Left
]


def draw_cube(ax, pts, color, alpha):

    # Get the four corner coordinates of every face
    polygons = [pts[f] for f in faces]

    # Draw all six faces on a 3D axis
    # alpha = transparency
    ax.add_collection3d(
        Poly3DCollection(
            polygons,
            facecolors=color,
            edgecolors="k",
            alpha=alpha
        )
    )


# Display complete original and transformed cubes
fig = plt.figure(figsize=(20, 5))

for i, (title, M) in enumerate(transforms.items(), start=1):

    ax = fig.add_subplot(1, 5, i, projection="3d")

    # Original cube
    draw_cube(ax, cube, "lightgrey", 0.15)

    # Transformed cube
    draw_cube(ax, transform(cube, M), "orange", 0.6)

    ax.set_xlim(-3, 4)
    ax.set_ylim(-3, 4)
    ax.set_zlim(-3, 4)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)

plt.tight_layout()
plt.show()

# REMEMBER:
# 3D homogeneous transformations use 4x4 matrices.
# Rotation and translation preserve size and shape.
# Matrix multiplication order matters.
# Rightmost transformation is applied first.


# =====================================================================
# Q1(c): HOMOGENEOUS COORDINATES
# =====================================================================

# ---------------------------------------------------------------------
# 1. Convert 2D Cartesian point into homogeneous coordinates
# ---------------------------------------------------------------------

p = np.array([3, 2])

# Append an extra coordinate equal to 1
p_h = np.append(p, 1)

print("Homogeneous point:", p_h)

# Output: [3, 2, 1]


# ---------------------------------------------------------------------
# 2. Convert homogeneous coordinates back to Cartesian
# ---------------------------------------------------------------------

# Divide first two coordinates by last coordinate
cartesian = p_h[:2] / p_h[2]

print("Cartesian:", cartesian)

# Output: [3, 2]


# Different homogeneous representations of the same point
same = np.array([6, 4, 2])

print(same[:2] / same[2])

# Output: [3, 2]


# ---------------------------------------------------------------------
# 3. Translation using homogeneous coordinates
# ---------------------------------------------------------------------

# Move X by 5 and Y by -1
T = np.array([
    [1, 0, 5],
    [0, 1, -1],
    [0, 0, 1]
])

result = T @ p_h

print("Translated point:", result[:2])

# Output: [8, 1]


# ---------------------------------------------------------------------
# 4. Why ordinary 2x2 matrices cannot perform translation
# ---------------------------------------------------------------------

A = np.array([
    [2, 1],
    [0, 3]
])

origin = np.array([0, 0])

print(A @ origin)

# Output: [0, 0]
# A linear 2x2 matrix always maps the origin to itself.
# Therefore it cannot perform nonzero translation.


# ---------------------------------------------------------------------
# 5. Combine rotation and translation
# ---------------------------------------------------------------------

# 90-degree counterclockwise Cartesian rotation
R = np.array([
    [0, -1, 0],
    [1,  0, 0],
    [0,  0, 1]
])

# First rotate, then translate
M = T @ R

result = M @ p_h

print("Combined result:", result[:2])

# Output: [3, 2]

# THEORY ANSWER:
# Homogeneous coordinates add an extra dimension.
# They allow translation to be represented using matrix multiplication.
# Multiple transformations can be combined into one matrix.
# They also allow perspective division and points at infinity.
#
# 2D: (x,y) becomes (x,y,1), using a 3x3 matrix.
# 3D: (x,y,z) becomes (x,y,z,1), using a 4x4 matrix.
#
# General homogeneous point: (x,y,w)
# Cartesian point: (x/w,y/w), provided w is not zero.
# w=0 represents a point at infinity in projective geometry.


# =====================================================================
# Q1(d): AFFINE TRANSFORMATION
# =====================================================================

# ---------------------------------------------------------------------
# VERSION 1: DIRECT AFFINE TRANSFORMATION WITHOUT REFERENCE LINES
# Use when only applying affine transformation is asked.
# ---------------------------------------------------------------------

img = cv2.imread(download("building.jpg"))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]

# Select 3 non-collinear source points
# Top-left, top-right, bottom-left
src = np.float32([
    [0, 0],
    [w-1, 0],
    [0, h-1]
])

# Define new positions of these points.
# Example values for a sufficiently large image.
# Change according to the exam question.
dst = np.float32([
    [60, 80],
    [w-120, 30],
    [150, h-60]
])

# Calculate 2x3 affine matrix using 3 point pairs
A = cv2.getAffineTransform(src, dst)

# Apply affine transformation to original image
affine = cv2.warpAffine(img, A, (w, h))

show([img, affine], ["Original", "Affine Transformed"])

print("Affine matrix:\n", np.round(A, 3))


# ---------------------------------------------------------------------
# VERSION 2: AFFINE TRANSFORMATION WITH REFERENCE LINES
# Draw straight lines to check whether they remain straight
# and parallel after affine transformation.
# Optional if only applying affine transformation.
# ---------------------------------------------------------------------

lined = img.copy()

# Draw red vertical lines every 80 pixels
for x in range(0, w, 80):
    cv2.line(lined, (x, 0), (x, h-1), (255, 0, 0), 2)

# Draw green horizontal lines every 80 pixels
for y in range(0, h, 80):
    cv2.line(lined, (0, y), (w-1, y), (0, 255, 0), 2)

# Draw yellow diagonal line from top-left to bottom-right
cv2.line(lined, (0, 0), (w-1, h-1), (255, 255, 0), 3)

# cv2.line(image, start_point, end_point, color, thickness)
# Colors above are RGB because image was converted to RGB.

# Apply previously calculated affine matrix
affine = cv2.warpAffine(lined, A, (w, h))

show(
    [lined, affine],
    ["Original with lines", "After affine transformation"]
)


# ---------------------------------------------------------------------
# OPTIONAL: MATHEMATICALLY VERIFY AFFINE PROPERTIES
# ---------------------------------------------------------------------

def apply_affine(M, pts):

    # Add homogeneous coordinate equal to 1
    pts_h = np.hstack([
        pts, np.ones((len(pts), 1))
    ])

    # Apply 2x3 affine matrix
    return (M @ pts_h.T).T


# 1. Verify straightness / collinearity

# Three points lying on a straight line
pts = np.array([
    [0, 0],
    [50, 50],
    [100, 100]
])

a, b, c = apply_affine(A, pts)

# Calculate two vectors along transformed line
v1 = b-a
v2 = c-a

# 2D cross product
cross = v1[0]*v2[1] - v1[1]*v2[0]

# Cross product approximately zero means collinear
print("Straightness preserved:", np.isclose(cross, 0))


# 2. Verify distance ratio along same line

original_ratio = (
    np.linalg.norm(pts[1]-pts[0]) /
    np.linalg.norm(pts[2]-pts[1])
)

new_ratio = (
    np.linalg.norm(b-a) /
    np.linalg.norm(c-b)
)

print("Ratio preserved:", np.isclose(original_ratio, new_ratio))


# 3. Verify parallelism

# Two horizontal parallel lines
line1 = np.array([[0, 0], [100, 0]])
line2 = np.array([[0, 50], [100, 50]])

p1, p2 = apply_affine(A, line1)
q1, q2 = apply_affine(A, line2)

v1 = p2-p1
v2 = q2-q1

# Cross product of direction vectors
cross = v1[0]*v2[1] - v1[1]*v2[0]

print("Parallelism preserved:", np.isclose(cross, 0))

# OBSERVATION:
# A non-degenerate affine transformation preserves:
# - Straight lines
# - Parallel lines
# - Collinearity
# - Distance ratios along the same line
#
# It does not necessarily preserve:
# - Angles
# - Absolute distances
# - Original shape
#
# A rectangle may become a parallelogram.


# =====================================================================
# Q1(e): PROJECTIVE TRANSFORMATION / HOMOGRAPHY
# Correct a tilted book, document or page.
# =====================================================================

# ---------------------------------------------------------------------
# VERSION 1: FOUR CORNER COORDINATES ALREADY PROVIDED
# Shortest exam version.
# Skip automatic corner detection if coordinates are given.
# ---------------------------------------------------------------------

page = cv2.imread(download("sudoku.png"))
page = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)

# Source points: four corners of tilted page
# Order: Top-left, Top-right, Bottom-right, Bottom-left
# These are example coordinates from the sudoku task.
# Replace them for a different image.

src = np.float32([
    [73, 84],
    [492, 69],
    [520, 522],
    [34, 516]
])

# Required output dimensions
out_w, out_h = 450, 450

# Destination points: a perfect rectangle
dst = np.float32([
    [0, 0],
    [out_w-1, 0],
    [out_w-1, out_h-1],
    [0, out_h-1]
])

# Calculate 3x3 homography using 4 point pairs
H = cv2.getPerspectiveTransform(src, dst)

# Apply perspective correction
flat = cv2.warpPerspective(page, H, (out_w, out_h))

show([page, flat], ["Tilted Page", "Corrected Page"])

print("Homography:\n", H)

# OPTIONAL: Save corrected image
cv2.imwrite(
    "corrected.jpg",
    cv2.cvtColor(flat, cv2.COLOR_RGB2BGR)
)


# ---------------------------------------------------------------------
# VERSION 2: AUTOMATIC CORNER DETECTION
# Use when corner coordinates are NOT provided.
# ---------------------------------------------------------------------

# STEP 1: Load tilted image
page = cv2.imread(download("sudoku.png"))
page = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)


# STEP 2: Convert to grayscale
# Contour detection requires a suitable single-channel binary image.
gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)


# STEP 3: Remove noise using Gaussian blur
# (5,5) = kernel size
# 0 = automatically calculate sigma
blur = cv2.GaussianBlur(gray, (5, 5), 0)


# STEP 4: Convert image into binary image
# Adaptive threshold handles uneven lighting.
# THRESH_BINARY_INV makes dark lines white.
# 255 = maximum output pixel value
# 11 = local neighbourhood size
# 2 = constant subtracted from local weighted mean

thresh = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    11,
    2
)


# STEP 5: Detect outer boundaries
# RETR_EXTERNAL = only outer contours
# CHAIN_APPROX_SIMPLE = compress unnecessary contour points

contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# STEP 6: Select largest contour
# Assume largest contour represents the document.
assert len(contours) > 0, "No contours detected"

biggest = max(contours, key=cv2.contourArea)


# STEP 7: Simplify contour to obtain four corners

# Calculate perimeter of closed contour
perimeter = cv2.arcLength(biggest, True)

# Approximate contour as polygon
# 0.02 * perimeter = allowed approximation error
# True = closed polygon

corners = cv2.approxPolyDP(
    biggest,
    0.02*perimeter,
    True
).reshape(-1, 2)

# Ensure exactly four corners are detected
assert len(corners) == 4, "Could not find four corners"


# STEP 8: Arrange corners in correct order
# TL, TR, BR, BL

def order_corners(pts):

    # Sum of X and Y coordinates
    s = pts.sum(axis=1)

    # Difference between Y and X
    d = np.diff(pts, axis=1)[:, 0]

    return np.float32([
        pts[np.argmin(s)],  # Top-left: minimum x+y
        pts[np.argmin(d)],  # Top-right: minimum y-x
        pts[np.argmax(s)],  # Bottom-right: maximum x+y
        pts[np.argmax(d)]   # Bottom-left: maximum y-x
    ])


src = order_corners(corners)

tl, tr, br, bl = src

print("Detected corners:\n", src)


# STEP 9: Calculate output width and height

# Width = maximum of top and bottom edge lengths
out_w = int(max(
    np.linalg.norm(tr-tl),
    np.linalg.norm(br-bl)
))

# Height = maximum of left and right edge lengths
out_h = int(max(
    np.linalg.norm(bl-tl),
    np.linalg.norm(br-tr)
))


# STEP 10: Define destination rectangle

dst = np.float32([
    [0, 0],
    [out_w-1, 0],
    [out_w-1, out_h-1],
    [0, out_h-1]
])


# STEP 11: Calculate 3x3 homography
H = cv2.getPerspectiveTransform(src, dst)


# STEP 12: Apply perspective transformation
flat = cv2.warpPerspective(page, H, (out_w, out_h))


# STEP 13: OPTIONAL - Mark detected corners and boundary
# Skip if only corrected image is required.

marked = page.copy()

# Draw red outline around document
# True means closed polygon
cv2.polylines(
    marked,
    [src.astype(np.int32)],
    True,
    (255, 0, 0),
    3
)

# Draw blue dots at four corners
# 8 = radius
# -1 = filled circle
for x, y in src.astype(int):
    cv2.circle(marked, (x, y), 8, (0, 0, 255), -1)


# STEP 14: Display results

show(
    [marked, flat],
    ["Detected Page", "Corrected Page"]
)

print("Homography matrix:\n", np.round(H, 4))

# If optional marking was skipped:
# show([page, flat], ["Original", "Corrected"])

# IMPORTANT:
# Largest contour selection assumes the page is the largest object.
# Sum/difference corner ordering is a simple heuristic.
# Automatic detection may fail for difficult images.
#
# AFFINE:
# 3 corresponding point pairs
# 2x3 OpenCV matrix
# getAffineTransform()
# warpAffine()
#
# PROJECTIVE:
# 4 corresponding point pairs
# 3x3 homography matrix
# getPerspectiveTransform()
# warpPerspective()
#
# Both preserve straight lines under valid transformations.
# Projective transformation does not always preserve parallelism.


# =====================================================================
# Q2: FORWARD AND INVERSE PERSPECTIVE TRANSFORMATION
# Based on Lab 7 manual's perspective transformation function.
# =====================================================================

# ---------------------------------------------------------------------
# STEP 1: Define reusable perspective transformation function
# ---------------------------------------------------------------------

def apply_perspective_transform(
    original_img,
    h_dim,
    w_dim,
    source_points,
    dest_points,
    title
):

    # Calculate 3x3 homography matrix
    M = cv2.getPerspectiveTransform(
        source_points,
        dest_points
    )

    # Apply homography to image
    img_transformed = cv2.warpPerspective(
        original_img,
        M,
        (w_dim, h_dim)
    )

    # OPTIONAL: Save transformed image
    cv2.imwrite(
        title + ".jpg",
        cv2.cvtColor(img_transformed, cv2.COLOR_RGB2BGR)
    )

    print(title)
    print("Homography matrix:\n", M)

    # Return image and matrix for further processing
    return img_transformed, M


# ---------------------------------------------------------------------
# STEP 2: Load original image
# Manual uses monalisa.jpg.
# Original task uses starry_night.jpg.
# ---------------------------------------------------------------------

img = cv2.imread(download("starry_night.jpg"))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]


# ---------------------------------------------------------------------
# STEP 3: Define original rectangular points
# ---------------------------------------------------------------------

pts1 = np.float32([
    [0, 0],
    [w-1, 0],
    [w-1, h-1],
    [0, h-1]
])


# ---------------------------------------------------------------------
# STEP 4: Define tilted points
# ---------------------------------------------------------------------

# Move top corners inwards and downwards
offset_x = w // 5
offset_y = h // 4

pts2_tilted = np.float32([
    [offset_x, offset_y],
    [w-1-offset_x, offset_y],
    [w-1, h-1],
    [0, h-1]
])

# Top-left moves right and down.
# Top-right moves left and down.
# Bottom corners remain unchanged.


# ---------------------------------------------------------------------
# STEP 5: FORWARD TRANSFORMATION
# Straight image becomes tilted.
# This is the original manual's operation.
# ---------------------------------------------------------------------

tilted, M_forward = apply_perspective_transform(
    img,
    h,
    w,
    pts1,
    pts2_tilted,
    "Tilted"
)


# ---------------------------------------------------------------------
# STEP 6: INVERSE TRANSFORMATION
# Tilted image becomes straight.
# Simply swap source and destination points.
# ---------------------------------------------------------------------

corrected, M_inverse = apply_perspective_transform(
    tilted,
    h,
    w,
    pts2_tilted,
    pts1,
    "Corrected"
)


# STEP 7: Display all three images

show(
    [img, tilted, corrected],
    ["Original", "Tilted", "Corrected"]
)


# ---------------------------------------------------------------------
# OPTIONAL: Verify inverse homography mathematically
# ---------------------------------------------------------------------

# Calculate mathematical inverse of forward matrix
inv = np.linalg.inv(M_forward)

# Normalize homography so bottom-right element becomes 1
# Homography matrices are equivalent up to nonzero scale.
inv = inv / inv[2, 2]

# Check approximate equality
print(np.allclose(inv, M_inverse, atol=1e-6))

# Expected: True for this example.


# ---------------------------------------------------------------------
# OPTIONAL: Calculate mean pixel difference
# ---------------------------------------------------------------------

# Convert uint8 to int before subtraction to avoid overflow
difference = np.abs(
    img.astype(int) - corrected.astype(int)
)

print("Mean pixel difference:", difference.mean())

# Corrected image may not be exactly identical to original.
# Interpolation and resampling can cause information loss.


# ---------------------------------------------------------------------
# ALTERNATIVE: Reverse transformation using inverse matrix directly
# ---------------------------------------------------------------------

H_inv = np.linalg.inv(M_forward)

corrected = cv2.warpPerspective(tilted, H_inv, (w, h))

show([tilted, corrected], ["Tilted", "Corrected"])


# ---------------------------------------------------------------------
# OPTIONAL: Apply same function to a real tilted page
# ---------------------------------------------------------------------

page = cv2.imread(download("sudoku.png"))
page = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)

src = np.float32([
    [73, 84],
    [492, 69],
    [520, 522],
    [34, 516]
])

out_w, out_h = 450, 450

dst = np.float32([
    [0, 0],
    [out_w-1, 0],
    [out_w-1, out_h-1],
    [0, out_h-1]
])

flat, H = apply_perspective_transform(
    page,
    out_h,
    out_w,
    src,
    dst,
    "Corrected Sudoku"
)

show([page, flat], ["Tilted Sudoku", "Corrected Sudoku"])

# REMEMBER:
# Q1(e): Correct an already tilted page.
# Q2: Demonstrate forward and inverse transformation.
# Same homography functions are used in both.


# =====================================================================
# EXTRA MANUAL CONCEPT: 3D WORLD TO 2D IMAGE PROJECTION
# Pinhole camera model
# =====================================================================

# Formula:
# lambda * x = K @ [R|t] @ X_world
#
# K = intrinsic matrix (3x3)
# R = rotation matrix (3x3)
# t = translation vector (3x1)
# [R|t] = extrinsic matrix (3x4)
# P = projection matrix (3x4)
# X_world = homogeneous world point (4x1)

# Example camera intrinsics
fx, fy = 800, 800
cx, cy = 320, 240

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=float)

# Identity rotation: no rotation
R = np.eye(3)

# Zero translation
t = np.array([
    [0],
    [0],
    [0]
], dtype=float)

# Combine rotation and translation
extrinsic = np.hstack([R, t])

# Calculate 3x4 projection matrix
P = K @ extrinsic

# 3D world point in homogeneous coordinates
X_world = np.array([2, 1, 5, 1])

# Project into homogeneous image coordinates
x = P @ X_world

# Perspective division
# Divide first two coordinates by depth
u = x[0] / x[2]
v = x[1] / x[2]

print("Pixel coordinates:", u, v)

# Output: (640, 400)
# This example assumes nonzero positive camera depth.


# ---------------------------------------------------------------------
# ALTERNATIVE: Use cv2.projectPoints()
# ---------------------------------------------------------------------

# Non-homogeneous 3D object point
object_points = np.float32([[2, 1, 5]])

# Rotation vector and translation vector
rvec = np.zeros((3, 1))
tvec = np.zeros((3, 1))

# Zero distortion
dist = np.zeros((5, 1))

# Project 3D point into image
image_points, jacobian = cv2.projectPoints(
    object_points,
    rvec,
    tvec,
    K,
    dist
)

print(image_points.reshape(-1, 2))


# ---------------------------------------------------------------------
# EXTRA: NORMALIZED IMAGE COORDINATES AND LENS DISTORTION
# Based on radial and tangential equations in the manual.
# ---------------------------------------------------------------------

# Pixel point in homogeneous form
pixel = np.array([400, 300, 1])

# Convert pixel into normalized camera coordinates
normalized = np.linalg.inv(K) @ pixel

x, y = normalized[:2] / normalized[2]

# Example distortion coefficients
k1, k2, k3 = -0.2, 0.05, 0.0
p1, p2 = 0.001, 0.001

# Squared radial distance from optical center
r2 = x*x + y*y

# Radial distortion factor
radial = 1 + k1*r2 + k2*r2**2 + k3*r2**3

# Combine radial and tangential distortion
x_dist = (
    x*radial
    + 2*p1*x*y
    + p2*(r2 + 2*x*x)
)

y_dist = (
    y*radial
    + p1*(r2 + 2*y*y)
    + 2*p2*x*y
)

# Convert distorted normalized coordinates back to pixels
distorted_pixel = K @ np.array([x_dist, y_dist, 1])

print("Distorted pixel:", distorted_pixel[:2])

# Standard OpenCV distortion coefficient order:
# [k1, k2, p1, p2, k3]
#
# k = radial distortion coefficients
# p = tangential distortion coefficients


# =====================================================================
# Q3: CAMERA CALIBRATION USING CHECKERBOARD
# Calibrate once, save parameters, reuse for undistortion.
# =====================================================================

# ---------------------------------------------------------------------
# OPTIONAL: DOWNLOAD SAMPLE CHECKERBOARD IMAGES
# Use for static calibration practice only.
# Do not use sample-camera calibration on your own webcam.
# ---------------------------------------------------------------------

for i in range(1, 15):

    # Skip left10.jpg because original dataset does not contain it
    if i == 10:
        continue

    name = f"left{i:02d}.jpg"

    download(name, folder="sample_calib_images")

# For actual webcam calibration:
# Capture around 15-30 checkerboard images from your own camera.
# Use different orientations, positions and distances.
# Avoid blurry images.
# Store them in calib_images/.


# ---------------------------------------------------------------------
# STEP 1: DEFINE CHECKERBOARD AND TERMINATION CRITERIA
# ---------------------------------------------------------------------

# Number of INNER corners, not number of squares
CHECKERBOARD = (6, 9)

# Total inner corners = 6*9 = 54

# Stop corner refinement when:
# Maximum iterations = 30
# OR required accuracy = 0.001 is reached

criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


# ---------------------------------------------------------------------
# STEP 2: CREATE KNOWN 3D CHECKERBOARD POINTS
# ---------------------------------------------------------------------

# List of known real-world 3D points for each image
objpoints = []

# List of detected 2D image points for each image
imgpoints = []

# Create 54 points containing X, Y and Z coordinates
objp = np.zeros(
    (CHECKERBOARD[0]*CHECKERBOARD[1], 3),
    np.float32
)

# Fill X and Y coordinates using a regular grid
# Z remains zero because checkerboard is flat.

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

# Generated points:
# [0,0,0], [1,0,0], [2,0,0], ..., [5,8,0]

# OPTIONAL: Use actual square size in millimeters
# square_size = 25
# objp = objp * square_size

# Otherwise translation is measured in checkerboard square units.


# ---------------------------------------------------------------------
# STEP 3: LOAD ALL CHECKERBOARD IMAGES
# ---------------------------------------------------------------------

# Actual calibration images from your own camera
images = sorted(glob.glob("calib_images/*.jpg"))

# For static sample-image practice instead:
# images = sorted(glob.glob("sample_calib_images/*.jpg"))

# Store image dimensions
image_size = None

# Store images where detection succeeded
valid_images = []

# OPTIONAL: Store images with detected corners for display
drawn_images = []


# ---------------------------------------------------------------------
# STEP 4: DETECT AND REFINE CHECKERBOARD CORNERS
# ---------------------------------------------------------------------

for fname in images:

    # Read checkerboard image
    img = cv2.imread(fname)

    # Skip unreadable images
    if img is None:
        continue

    # Convert image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect checkerboard inner corners
    # ret = True if all required corners are found
    # corners = detected 2D image coordinates

    ret, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        flags=(
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_FAST_CHECK +
            cv2.CALIB_CB_NORMALIZE_IMAGE
        )
    )

    # Only use images with successful detection
    if ret:

        # Save image size in (width,height) format
        if image_size is None:
            image_size = gray.shape[::-1]

        # All calibration images must have same dimensions
        assert image_size == gray.shape[::-1]

        # Refine detected corners to subpixel accuracy
        #
        # (11,11) = half-size of search window
        # (-1,-1) = no dead region
        # criteria = stopping conditions

        corners2 = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        # Store known 3D points
        objpoints.append(objp)

        # Store refined 2D image points
        imgpoints.append(corners2)

        valid_images.append(fname)

        # OPTIONAL: Draw detected checkerboard corners
        drawn = cv2.drawChessboardCorners(
            img.copy(),
            CHECKERBOARD,
            corners2,
            ret
        )

        drawn_images.append(
            cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)
        )


# Make sure enough successful detections are available.
# Three is a basic safeguard, not a recommended calibration dataset size.
assert len(objpoints) >= 3, "Need more valid checkerboard images"

print("Successful detections:", len(objpoints))


# OPTIONAL: Display first three successful detections
show(
    drawn_images[:3],
    ["Detected corners"] * len(drawn_images[:3])
)

# Manual's alternative display:
# cv2.imshow("Corners", drawn)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


# ---------------------------------------------------------------------
# STEP 5: CALIBRATE CAMERA
# Most important function in Q3.
# ---------------------------------------------------------------------

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,       # Known real-world 3D points
    imgpoints,       # Detected 2D image points
    image_size,      # Image width and height
    None,            # Initial camera matrix
    None             # Initial distortion coefficients
)

# Returned values:
# ret   = RMS reprojection error
# mtx   = intrinsic camera matrix K (3x3)
# dist  = distortion coefficients
# rvecs = rotation vectors for each calibration image
# tvecs = translation vectors for each calibration image

print("Camera matrix:\n", mtx)
print("Distortion coefficients:\n", dist)
print("Rotation vectors:\n", rvecs)
print("Translation vectors:\n", tvecs)
print("RMS reprojection error:", ret)


# ---------------------------------------------------------------------
# EXTRACT INTRINSIC PARAMETERS
# ---------------------------------------------------------------------

fx = mtx[0, 0]
fy = mtx[1, 1]

cx = mtx[0, 2]
cy = mtx[1, 2]

print("fx:", fx)
print("fy:", fy)
print("cx:", cx)
print("cy:", cy)

# fx, fy = focal lengths in pixels
# cx, cy = principal point coordinates
#
# Camera matrix:
# [[fx, 0, cx],
#  [0, fy, cy],
#  [0,  0,  1]]
#
# Principal point is usually near image center.
# It is not necessarily exactly at the center.
#
# Distortion order:
# [k1, k2, p1, p2, k3]

print("Distortion:", dist.ravel())


# ---------------------------------------------------------------------
# OPTIONAL: CONVERT ROTATION VECTOR INTO ROTATION MATRIX
# ---------------------------------------------------------------------

# Rotation vector from first calibration image
rvec = rvecs[0]

# Rodrigues converts rotation vector into 3x3 rotation matrix
R, _ = cv2.Rodrigues(rvec)

print("Rotation matrix:\n", R)

# Construct extrinsic matrix [R|t]
extrinsic = np.hstack([R, tvecs[0]])

# Construct projection matrix
P = mtx @ extrinsic

print("Projection matrix:\n", P)


# =====================================================================
# Q3: REPROJECTION ERROR
# Compare actual detected 2D points with predicted 2D points.
# =====================================================================

errors = []

for i in range(len(objpoints)):

    # Project known 3D checkerboard points back into image
    projected, _ = cv2.projectPoints(
        objpoints[i],
        rvecs[i],
        tvecs[i],
        mtx,
        dist
    )

    # Convert arrays to shape (number_of_points, 2)
    actual = imgpoints[i].reshape(-1, 2)
    predicted = projected.reshape(-1, 2)

    # Calculate Euclidean distance for every point
    error = np.linalg.norm(
        actual-predicted,
        axis=1
    )

    # Store all point errors
    errors.extend(error)

# Mean Euclidean reprojection error
mean_error = np.mean(errors)

# Root mean squared reprojection error
rms_error = np.sqrt(np.mean(np.array(errors)**2))

print("Mean reprojection error:", mean_error)
print("Calculated RMS error:", rms_error)
print("OpenCV RMS error:", ret)

# Lower error means better agreement with detected points.
# Around 0.5-1 pixel or lower is generally considered good,
# depending on resolution and application.
#
# Mean error and RMS error are different metrics.


# =====================================================================
# Q3: SAVE AND LOAD CAMERA CALIBRATION PARAMETERS
# =====================================================================

# Save calibration parameters to a NumPy .npz file
# This avoids recalibrating for every image or frame.

np.savez(
    "calibration.npz",
    mtx=mtx,
    dist=dist,
    rvecs=rvecs,
    tvecs=tvecs,
    size=image_size
)

# If using downloaded sample calibration images, preferably save
# them separately as sample_calibration.npz.


# Load saved calibration parameters
data = np.load("calibration.npz")

mtx = data["mtx"]
dist = data["dist"]

# Original calibration resolution
calib_size = tuple(data["size"])

print("Loaded camera matrix:\n", mtx)
print("Loaded distortion:\n", dist)


# =====================================================================
# Q3: STATIC IMAGE UNDISTORTION
# Remove lens distortion from a single image.
# =====================================================================

# Read an image from the calibrated camera
img = cv2.imread(valid_images[0])

h, w = img.shape[:2]

# Check image resolution matches calibration resolution
assert (w, h) == calib_size


# ---------------------------------------------------------------------
# VERSION 1: Basic undistortion
# ---------------------------------------------------------------------

fixed = cv2.undistort(img, mtx, dist)

# Parameters:
# img = distorted image
# mtx = intrinsic camera matrix
# dist = distortion coefficients


# ---------------------------------------------------------------------
# VERSION 2: Undistortion with optimized camera matrix
# Use when reducing black borders or retaining field of view.
# ---------------------------------------------------------------------

new_mtx, roi = cv2.getOptimalNewCameraMatrix(
    mtx,
    dist,
    (w, h),
    0,
    (w, h)
)

# alpha=0 prioritizes valid pixels and reduces black borders.
# alpha=1 retains full original field of view,
# but may introduce black borders.
#
# roi = valid region of interest

fixed = cv2.undistort(
    img,
    mtx,
    dist,
    None,
    new_mtx
)

# OPTIONAL: Crop valid region of interest
# x, y, roi_w, roi_h = roi
# fixed = fixed[y:y+roi_h, x:x+roi_w]

# Display original and corrected images
show(
    [
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB)
    ],
    ["Distorted", "Undistorted"]
)


# =====================================================================
# Q3: LIVE WEBCAM UNDISTORTION
# MAIN LAB TASK: Calibrate once and undistort every incoming frame.
# =====================================================================

# IMPORTANT:
# Calibration must come from the same camera and lens.
# Use compatible resolution and camera settings.
# Downloaded sample checkerboard images cannot calibrate your webcam.
#
# Run this section in a local Python environment.
# cv2.imshow() and webcam access may not work directly in Colab.


# Load saved camera parameters
data = np.load("calibration.npz")

mtx = data["mtx"]
dist = data["dist"]
calib_size = tuple(data["size"])


# Open default webcam
# 0 = default camera
# 1 = second camera, if available
cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Webcam could not be opened")

else:

    try:

        # Read first frame to determine dimensions
        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Could not read webcam frame")

        h, w = frame.shape[:2]

        # Check webcam resolution
        assert (w, h) == calib_size, "Calibration resolution mismatch"

        # OPTIONAL: Calculate optimized camera matrix once
        new_mtx, roi = cv2.getOptimalNewCameraMatrix(
            mtx, dist, (w, h), 0, (w, h)
        )

        # Process every incoming frame
        while True:

            ret, frame = cap.read()

            # Stop if frame is unavailable
            if not ret:
                break

            # Remove lens distortion
            fixed = cv2.undistort(
                frame,
                mtx,
                dist,
                None,
                new_mtx
            )

            # Simpler alternative:
            # fixed = cv2.undistort(frame, mtx, dist)

            # Display original and corrected frames
            cv2.imshow("Original", frame)
            cv2.imshow("Undistorted", fixed)

            # OPTIONAL: Display both frames side by side
            # combined = np.hstack([frame, fixed])
            # cv2.imshow("Original | Corrected", combined)

            # Wait 1 millisecond for key press
            key = cv2.waitKey(1) & 0xFF

            # Press q to stop webcam
            if key == ord("q"):
                break

            # OPTIONAL: Press s to save screenshot
            if key == ord("s"):
                cv2.imwrite("undistorted_frame.jpg", fixed)

    finally:

        # Release camera resources
        cap.release()

        # Close all OpenCV windows
        cv2.destroyAllWindows()

# IMPORTANT:
# findChessboardCorners() returns Boolean ret.
# calibrateCamera() returns RMS error as ret.
# cap.read() returns Boolean ret and frame.
#
# Calibrate only once for fixed camera configuration.
# Undistort every frame.
# Do not calculate calibration again inside webcam loop.


# =====================================================================
# Q3: OPTIONAL FALLBACK WHEN WEBCAM IS UNAVAILABLE
# Treat each image as a video frame.
# =====================================================================

import time

times = []

# Load calibration parameters
data = np.load("calibration.npz")

mtx = data["mtx"]
dist = data["dist"]

w, h = tuple(data["size"])

# Calculate optimized matrix once
new_mtx, _ = cv2.getOptimalNewCameraMatrix(
    mtx, dist, (w, h), 0, (w, h)
)

for path in valid_images:

    frame = cv2.imread(path)

    if frame is None:
        continue

    # Start timer
    start = time.perf_counter()

    # Undistort image
    fixed = cv2.undistort(
        frame, mtx, dist, None, new_mtx
    )

    # Calculate processing time
    elapsed = time.perf_counter() - start

    times.append(elapsed)

    # Display first three examples only
    if len(times) <= 3:

        show(
            [
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB)
            ],
            ["Original", "Undistorted"]
        )

# OPTIONAL: Calculate average processing time and estimated FPS
if times:

    avg_time = np.mean(times)

    print("Average time (ms):", avg_time*1000)
    print("Estimated processing FPS:", 1/max(avg_time, 1e-6))

# This measures undistortion processing speed only.
# It is not necessarily actual webcam FPS.


# =====================================================================
# Q4: COLMAP - 3D RECONSTRUCTION
# Structure from Motion (SfM) and Multi-View Stereo (MVS)
# =====================================================================

# INSTALLATION:
# Run in terminal:
# pip install pycolmap open3d
#
# Or in Jupyter:
# %pip install pycolmap open3d
#
# Dense MVS additionally requires a compatible COLMAP installation
# with CUDA support for PatchMatch stereo.
#
# MAIN PIPELINE:
# 1. Collect overlapping images.
# 2. Extract SIFT features.
# 3. Match features across images.
# 4. Estimate camera poses.
# 5. Triangulate 3D points.
# 6. Perform bundle adjustment.
# 7. Generate sparse point cloud (SfM).
# 8. Generate dense point cloud (MVS).
# 9. Generate surface mesh.


# ---------------------------------------------------------------------
# STEP 0: IMPORT REQUIRED LIBRARIES
# ---------------------------------------------------------------------

import pycolmap
import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import urllib.request


# ---------------------------------------------------------------------
# OPTIONAL: DOWNLOAD SCEAUX CASTLE DATASET
# Skip if overlapping images are already provided.
# ---------------------------------------------------------------------

IMAGE_DIR = "castle_images"

os.makedirs(IMAGE_DIR, exist_ok=True)

# Original dataset from openMVG image dataset repository
base = (
    "https://raw.githubusercontent.com/"
    "openMVG/ImageDataset_SceauxCastle/master/images/"
)

# Download 11 images from different viewpoints
for i in range(7100, 7111):

    name = f"100_{i}.JPG"

    path = os.path.join(IMAGE_DIR, name)

    if not os.path.exists(path):

        urllib.request.urlretrieve(base + name, path)

    # OPTIONAL: Resize large images for faster processing
    img = cv2.imread(path)

    if img is None:
        continue

    h, w = img.shape[:2]

    # Resize longest side to 1200 pixels
    scale = 1200 / max(h, w)

    if scale < 1:

        img = cv2.resize(
            img,
            (int(w*scale), int(h*scale)),
            interpolation=cv2.INTER_AREA
        )

        cv2.imwrite(path, img)

# Good reconstruction images should have:
# - Multiple viewpoints of same object
# - Sufficient overlap
# - Good lighting
# - Distinctive textured features
# - Minimal motion blur


# ---------------------------------------------------------------------
# STEP 1: DEFINE INPUT AND OUTPUT PATHS
# ---------------------------------------------------------------------

# Folder containing overlapping images
IMAGE_DIR = "castle_images"

# Folder for reconstruction results
# Use a fresh folder for each new reconstruction.
WORK_DIR = "colmap_output"

os.makedirs(WORK_DIR, exist_ok=True)

# Database stores features and feature matches
DATABASE = os.path.join(WORK_DIR, "database.db")

# Folder for sparse reconstruction
SPARSE_DIR = os.path.join(WORK_DIR, "sparse")

os.makedirs(SPARSE_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# STEP 2: FEATURE EXTRACTION USING SIFT
# ---------------------------------------------------------------------

pycolmap.extract_features(
    DATABASE,
    IMAGE_DIR
)

# Detects SIFT keypoints and descriptors in all images.
# SIFT descriptors normally contain 128 values.
# Features are stored in COLMAP database.


# ---------------------------------------------------------------------
# STEP 3: FEATURE MATCHING
# ---------------------------------------------------------------------

pycolmap.match_exhaustive(DATABASE)

# Exhaustive matching compares every possible image pair.
# Also performs geometric verification.
#
# Number of image pairs = N*(N-1)/2
# For 11 images: 11*10/2 = 55 pairs.


# ---------------------------------------------------------------------
# STEP 4: INCREMENTAL STRUCTURE FROM MOTION (SfM)
# ---------------------------------------------------------------------

reconstructions = pycolmap.incremental_mapping(
    DATABASE,
    IMAGE_DIR,
    SPARSE_DIR
)

# Performs:
# - Initial image pair selection
# - Camera pose estimation
# - Image registration
# - Triangulation of 3D points
# - Outlier filtering
# - Bundle adjustment

assert len(reconstructions) > 0, "No reconstruction found"

# Select reconstruction with most registered images
rec = max(
    reconstructions.values(),
    key=lambda r: r.num_reg_images()
)

# Simpler version if only one model exists:
# rec = reconstructions[0]

print(rec.summary())

# SfM OUTPUT:
# Camera intrinsics
# Camera poses / extrinsics
# Sparse 3D point cloud


# ---------------------------------------------------------------------
# STEP 5: DISPLAY CAMERA POSES
# ---------------------------------------------------------------------

for image in rec.images.values():

    # Camera position in world coordinates
    center = image.projection_center()

    print("Image:", image.name)
    print("Camera center:", center)

# projection_center() gives camera position in world coordinates.
# It is not simply the translation vector t.
# For X_camera = R @ X_world + t:
# Camera center = -R.T @ t


# ---------------------------------------------------------------------
# OPTIONAL: DISPLAY CAMERA INTRINSICS
# ---------------------------------------------------------------------

for camera in rec.cameras.values():

    print("Camera model:", camera.model)
    print("Camera parameters:", camera.params)

# Camera parameter order depends on the selected camera model.


# ---------------------------------------------------------------------
# OPTIONAL: VIEW EXTRACTED FEATURES WITHOUT DATABASE DECODING
# Standalone SIFT visualization for exam.
# ---------------------------------------------------------------------

paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.JPG")))

if paths:

    img = cv2.imread(paths[0])

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Create SIFT detector
    sift = cv2.SIFT_create()

    # Detect keypoints and calculate descriptors
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    # Draw detected keypoints
    marked = cv2.drawKeypoints(
        img,
        keypoints,
        None,
        color=(0, 255, 0)
    )

    print("Number of keypoints:", len(keypoints))

    show(
        [cv2.cvtColor(marked, cv2.COLOR_BGR2RGB)],
        ["SIFT Features"]
    )

# NOTE:
# This standalone OpenCV example visualizes SIFT features.
# These are not necessarily the exact keypoints stored by COLMAP.


# ---------------------------------------------------------------------
# OPTIONAL: READ ACTUAL COLMAP FEATURE COUNTS FROM DATABASE
# Only use if database inspection is explicitly asked.
# Not required for normal reconstruction.
# ---------------------------------------------------------------------

import sqlite3

with sqlite3.connect(DATABASE) as conn:

    # Read image names and corresponding keypoint counts
    rows = conn.execute(
        """
        SELECT images.name, keypoints.rows
        FROM images
        JOIN keypoints
        ON images.image_id = keypoints.image_id
        """
    ).fetchall()

    for name, count in rows:
        print(name, count)


# =====================================================================
# Q4: SPARSE POINT CLOUD GENERATION AND VISUALIZATION
# =====================================================================

# ---------------------------------------------------------------------
# VERSION 1: Extract reconstructed points directly
# ---------------------------------------------------------------------

# Extract XYZ coordinates of reconstructed 3D points
points = np.array([
    p.xyz for p in rec.points3D.values()
])

# Extract RGB colors and normalize to range 0-1
colors = np.array([
    p.color for p in rec.points3D.values()
]) / 255.0

# Extract camera positions
centers = np.array([
    image.projection_center()
    for image in rec.images.values()
])

# Display reconstructed points and camera positions
fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(111, projection="3d")

# Plot reconstructed 3D points
ax.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=colors,
    s=1
)

# Plot camera positions as red triangles
ax.scatter(
    centers[:, 0],
    centers[:, 1],
    centers[:, 2],
    color="red",
    marker="^",
    s=50,
    label="Cameras"
)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("Sparse 3D Point Cloud")
ax.legend()

plt.show()


# ---------------------------------------------------------------------
# VERSION 2: Export and load point cloud using Open3D
# ---------------------------------------------------------------------

PLY_POINTS = os.path.join(WORK_DIR, "point_cloud.ply")

# Export reconstructed points as PLY file
rec.export_PLY(PLY_POINTS)

# Load PLY file into Open3D
pcd = o3d.io.read_point_cloud(PLY_POINTS)

# Display point cloud interactively
# Requires a supported graphical environment.
o3d.visualization.draw_geometries([pcd])


# ---------------------------------------------------------------------
# OPTIONAL: Simple Matplotlib point cloud display
# Use if Open3D interactive window is unavailable.
# ---------------------------------------------------------------------

points = np.asarray(pcd.points)

fig = plt.figure()

ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    s=1
)

plt.title("3D Point Cloud")
plt.show()


# =====================================================================
# Q4: DENSE MVS RECONSTRUCTION
# ADDITIONAL IMPLEMENTATION - NOT IN ORIGINAL SPARSE NOTEBOOK
# =====================================================================

# SfM produces sparse 3D points and camera poses.
# MVS uses known camera poses and overlapping images
# to estimate dense scene geometry.
#
# Dense reconstruction steps:
# 1. Undistort images using sparse reconstruction.
# 2. Estimate depth and normal maps using PatchMatch stereo.
# 3. Fuse depth maps into a dense point cloud.
#
# Requirements:
# - Installed COLMAP command-line application
# - CUDA-enabled COLMAP build for PatchMatch stereo
# - Compatible NVIDIA GPU
# - Successful sparse reconstruction
#
# The following Python code executes COLMAP terminal commands.
# This avoids depending on version-specific PyCOLMAP MVS APIs.


import subprocess

# Create folder for selected sparse model
MODEL_DIR = os.path.join(WORK_DIR, "selected_model")

os.makedirs(MODEL_DIR, exist_ok=True)

# Save selected sparse reconstruction
rec.write(MODEL_DIR)

# Dense reconstruction workspace
DENSE_DIR = os.path.join(WORK_DIR, "dense")

os.makedirs(DENSE_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# DENSE STEP 1: IMAGE UNDISTORTION
# ---------------------------------------------------------------------

subprocess.run([
    "colmap",
    "image_undistorter",

    "--image_path", IMAGE_DIR,

    "--input_path", MODEL_DIR,

    "--output_path", DENSE_DIR,

    "--output_type", "COLMAP"

], check=True)

# Undistorts images using estimated camera parameters.
# Prepares images and camera models for dense stereo matching.
#
# check=True raises an error if the command fails.


# ---------------------------------------------------------------------
# DENSE STEP 2: PATCHMATCH STEREO
# ---------------------------------------------------------------------

subprocess.run([
    "colmap",
    "patch_match_stereo",

    "--workspace_path", DENSE_DIR,

    "--workspace_format", "COLMAP",

    "--PatchMatchStereo.geom_consistency", "true"

], check=True)

# Estimates depth maps and surface normals.
# Uses multiple overlapping images.
# Geometric consistency checks improve reliability.
# Normally requires CUDA-enabled COLMAP.


# ---------------------------------------------------------------------
# DENSE STEP 3: STEREO FUSION
# ---------------------------------------------------------------------

DENSE_PLY = os.path.join(DENSE_DIR, "fused.ply")

subprocess.run([
    "colmap",
    "stereo_fusion",

    "--workspace_path", DENSE_DIR,

    "--workspace_format", "COLMAP",

    "--input_type", "geometric",

    "--output_path", DENSE_PLY

], check=True)

# Combines estimated depth maps from multiple views.
# Output: dense 3D point cloud in fused.ply.


# ---------------------------------------------------------------------
# DENSE STEP 4: LOAD AND DISPLAY DENSE POINT CLOUD
# ---------------------------------------------------------------------

dense_pcd = o3d.io.read_point_cloud(DENSE_PLY)

print("Dense points:", len(dense_pcd.points))

o3d.visualization.draw_geometries([dense_pcd])


# ---------------------------------------------------------------------
# OPTIONAL: COLMAP GUI METHOD (THEORY / PRACTICAL)
# ---------------------------------------------------------------------

# 1. Open COLMAP application.
# 2. Select Reconstruction > Automatic Reconstruction.
# 3. Choose workspace folder.
# 4. Choose image folder.
# 5. Enable sparse and dense reconstruction as needed.
# 6. Start reconstruction.
# 7. View sparse point cloud, dense point cloud and mesh.
#
# Dense reconstruction requires suitable hardware and software.


# =====================================================================
# Q4: MESH GENERATION USING OPEN3D / POISSON RECONSTRUCTION
# =====================================================================

# Point cloud = individual 3D points.
# Mesh = connected vertices and triangular surfaces.
#
# Poisson reconstruction estimates a continuous surface
# from points and consistently oriented normal vectors.


# ---------------------------------------------------------------------
# STEP 1: LOAD POINT CLOUD
# ---------------------------------------------------------------------

# Prefer dense point cloud if MVS has been completed:
# pcd = o3d.io.read_point_cloud(DENSE_PLY)

# Original lab task uses sparse point cloud:
pcd = o3d.io.read_point_cloud(PLY_POINTS)

# Sparse point cloud meshing is an approximate surface reconstruction.
# It is NOT dense MVS.


# ---------------------------------------------------------------------
# STEP 2: REMOVE NOISY POINTS
# ---------------------------------------------------------------------

pcd, indices = pcd.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=2.0
)

# nb_neighbors = number of neighbouring points considered
# std_ratio = threshold controlling outlier removal
# Smaller std_ratio generally removes more points.


# ---------------------------------------------------------------------
# STEP 3: ESTIMATE SURFACE NORMALS
# ---------------------------------------------------------------------

pcd.estimate_normals(
    o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.5,
        max_nn=30
    )
)

# Normal vector describes local surface orientation.
# radius = neighbourhood search radius
# max_nn = maximum neighbouring points
# Radius should be adjusted according to point cloud scale.

# Simpler alternative:
# pcd.estimate_normals()


# ---------------------------------------------------------------------
# STEP 4: ORIENT NORMALS CONSISTENTLY
# ---------------------------------------------------------------------

pcd.orient_normals_consistent_tangent_plane(15)

# 15 = number of neighbours used for orientation consistency.
# Poisson reconstruction requires consistently oriented normals.


# ---------------------------------------------------------------------
# STEP 5: GENERATE POISSON MESH
# ---------------------------------------------------------------------

mesh, densities = (
    o3d.geometry.TriangleMesh
    .create_from_point_cloud_poisson(
        pcd,
        depth=8
    )
)

# depth controls reconstruction detail.
# Higher depth allows finer details but requires more computation.
#
# mesh = reconstructed triangular surface
# densities = estimated support density at mesh vertices


# ---------------------------------------------------------------------
# OPTIONAL: REMOVE LOW-DENSITY MESH VERTICES
# Removes weakly supported surface regions.
# ---------------------------------------------------------------------

densities = np.asarray(densities)

# Calculate bottom 10% density threshold
threshold = np.quantile(densities, 0.1)

# Remove vertices with density below threshold
mesh.remove_vertices_by_mask(densities < threshold)


# ---------------------------------------------------------------------
# STEP 6: CALCULATE MESH NORMALS
# ---------------------------------------------------------------------

mesh.compute_vertex_normals()

# Used for correct surface shading during visualization.


# ---------------------------------------------------------------------
# STEP 7: SAVE AND DISPLAY MESH
# ---------------------------------------------------------------------

MESH_PATH = os.path.join(WORK_DIR, "mesh.ply")

# Save mesh to PLY file
o3d.io.write_triangle_mesh(MESH_PATH, mesh)

# Display mesh interactively
o3d.visualization.draw_geometries([mesh])


# ---------------------------------------------------------------------
# OPTIONAL: DISPLAY MESH USING MATPLOTLIB
# Use when Open3D interactive window is unavailable.
# ---------------------------------------------------------------------

vertices = np.asarray(mesh.vertices)
triangles = np.asarray(mesh.triangles)

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(111, projection="3d")

ax.plot_trisurf(
    vertices[:, 0],
    vertices[:, 1],
    vertices[:, 2],
    triangles=triangles
)

plt.title("Reconstructed 3D Mesh")
plt.show()


# ---------------------------------------------------------------------
# ALTERNATIVE: COLMAP POISSON MESHER FOR DENSE POINT CLOUD
# Use if dense MVS has already produced fused.ply.
# ---------------------------------------------------------------------

subprocess.run([
    "colmap",
    "poisson_mesher",

    "--input_path", DENSE_PLY,

    "--output_path",
    os.path.join(DENSE_DIR, "meshed-poisson.ply")

], check=True)


# =====================================================================
# FINAL EXAM QUICK REFERENCE - IMPORTANT FUNCTIONS
# =====================================================================

# 2D TRANSFORMATIONS:
#
# cv2.warpAffine(img, M, (w,h))
# Applies a 2x3 affine transformation.
#
# cv2.getRotationMatrix2D(center, angle, scale)
# Returns 2x3 rotation matrix.
#
# cv2.resize(img, None, fx=sx, fy=sy)
# Resizes image.


# 3D TRANSFORMATIONS:
#
# np.radians(deg)
# Converts degrees to radians.
#
# np.hstack([points, ones])
# Adds homogeneous coordinate.
#
# M @ points.T
# Performs matrix multiplication.
#
# ax.scatter(*points.T)
# Displays 3D point coordinates.
#
# Poly3DCollection()
# Draws polygon faces of 3D objects.


# AFFINE TRANSFORMATION:
#
# cv2.getAffineTransform(src, dst)
# Uses 3 point pairs and returns 2x3 matrix.
#
# cv2.warpAffine()
# Applies affine transformation.
#
# cv2.line()
# Draws reference lines.


# PROJECTIVE TRANSFORMATION:
#
# cv2.getPerspectiveTransform(src, dst)
# Uses 4 point pairs and returns 3x3 homography.
#
# cv2.warpPerspective()
# Applies homography.
#
# np.linalg.inv(H)
# Calculates inverse homography.
#
# Swapping src and dst reverses perspective transformation.


# AUTOMATIC DOCUMENT CORRECTION:
#
# cv2.cvtColor()          - Convert to grayscale
# cv2.GaussianBlur()      - Reduce noise
# cv2.adaptiveThreshold() - Convert to binary image
# cv2.findContours()      - Find object boundaries
# cv2.contourArea()       - Calculate contour area
# cv2.arcLength()         - Calculate perimeter
# cv2.approxPolyDP()      - Simplify polygon
# np.linalg.norm()        - Calculate edge length
# cv2.polylines()         - Draw boundary
# cv2.circle()            - Mark corners


# CAMERA CALIBRATION:
#
# np.mgrid                  - Generate regular grid coordinates
# cv2.findChessboardCorners - Detect checkerboard inner corners
# cv2.cornerSubPix          - Refine corner accuracy
# cv2.drawChessboardCorners - Display detected corners
# cv2.calibrateCamera       - Calculate camera parameters
# cv2.projectPoints         - Project 3D points into 2D
# cv2.Rodrigues             - Rotation vector/matrix conversion
# np.savez                  - Save calibration parameters
# np.load                   - Load calibration parameters
# cv2.undistort             - Remove lens distortion
# cv2.getOptimalNewCameraMatrix - Optimize corrected camera matrix


# LIVE WEBCAM:
#
# cv2.VideoCapture(0)     - Open default camera
# cap.read()              - Read next frame
# cv2.imshow()           - Display frame
# cv2.waitKey(1)          - Check key press
# cap.release()           - Release camera
# cv2.destroyAllWindows() - Close windows


# COLMAP / SFM:
#
# pycolmap.extract_features()    - Detect SIFT features
# pycolmap.match_exhaustive()    - Match image pairs
# pycolmap.incremental_mapping() - Estimate poses and sparse points
# image.projection_center()      - Camera position in world coordinates
# rec.export_PLY()               - Export sparse point cloud


# DENSE MVS:
#
# colmap image_undistorter  - Prepare undistorted images
# colmap patch_match_stereo - Estimate depth and normal maps
# colmap stereo_fusion      - Generate dense point cloud


# MESH RECONSTRUCTION:
#
# o3d.io.read_point_cloud()
# Load point cloud.
#
# pcd.remove_statistical_outlier()
# Remove noisy points.
#
# pcd.estimate_normals()
# Estimate surface normals.
#
# pcd.orient_normals_consistent_tangent_plane()
# Make normal orientations consistent.
#
# TriangleMesh.create_from_point_cloud_poisson()
# Generate surface mesh.
#
# mesh.compute_vertex_normals()
# Calculate normals for mesh shading.
#
# o3d.io.write_triangle_mesh()
# Save mesh.
#
# o3d.visualization.draw_geometries()
# Display 3D geometry.


# =====================================================================
# MOST IMPORTANT MCQ TRAPS
# =====================================================================

# 1. Affine uses 3 point pairs; homography uses 4 point pairs.
#
# 2. Affine OpenCV matrix is 2x3; homography is 3x3.
#
# 3. 3D homogeneous transformation matrix is 4x4.
#
# 4. Camera intrinsic matrix K is 3x3.
#
# 5. Extrinsic matrix [R|t] is 3x4.
#
# 6. Camera projection matrix P = K[R|t] is 3x4.
#
# 7. Rightmost transformation matrix is applied first.
#
# 8. Checkerboard (6,9) means 54 inner corners,
#    not 54 squares.
#
# 9. Checkerboard world points have Z=0 because board is flat.
#
# 10. objpoints = known 3D points.
#     imgpoints = detected 2D points.
#
# 11. cornerSubPix improves accuracy of detected corners.
#
# 12. calibrateCamera returns RMS error, K, distortion,
#     rotation vectors and translation vectors.
#
# 13. Distortion order: [k1,k2,p1,p2,k3].
#
# 14. Radial distortion uses k coefficients.
#     Tangential distortion uses p coefficients.
#
# 15. Lower reprojection error generally means better calibration fit.
#
# 16. Calibrate once, undistort every frame.
#
# 17. SfM estimates camera poses and sparse geometry.
#
# 18. MVS estimates dense geometry using camera poses.
#
# 19. Point cloud contains individual 3D points.
#     Mesh contains connected vertices and faces.
#
# 20. Sparse point cloud meshing is NOT dense MVS.
#
# 21. Bundle adjustment jointly refines camera parameters/poses
#     and reconstructed 3D points to minimize reprojection error.
#
# 22. Triangulation estimates a 3D point from corresponding
#     observations in multiple images.
#
# 23. OpenCV output size = (width,height).
#     NumPy image shape = (height,width,channels).
#
# 24. cv2.waitKey(0) waits indefinitely.
#     cv2.waitKey(1) is suitable for video loops.
#
# 25. OpenCV reads BGR; Matplotlib displays RGB.
#
# =====================================================================
#                         END OF LAB 7
# =====================================================================
# ----------------------------------------------- LAB 8 -------------------------------------------------------------------------
# ============================================================
#             COMPUTER VISION LAB 08 - CHEAT SHEET
#       R-CNN | FAST R-CNN | FASTER R-CNN | OBJECT DETECTION
# ============================================================

# ACTUAL LAB TASK:
# Implement R-CNN using a dataset OTHER THAN BCCD.
# Dataset used: Fruit Images for Object Detection (Kaggle).
# Fast R-CNN and Faster R-CNN are additional exam preparation.

# R-CNN:
# Selective Search -> Crop -> Resize -> CNN per region
# -> SVM -> Bounding Box Regression -> NMS

# Fast R-CNN:
# Selective Search + CNN once per image -> Shared Feature Map
# -> RoI Pooling -> FC -> Classification + Regression -> NMS

# Faster R-CNN:
# CNN -> Shared Feature Map -> RPN -> RoI Pooling/Align
# -> Classification + Regression -> NMS

# INSTALL LIBRARIES (run in terminal only once):
# pip install opencv-contrib-python torch torchvision
# pip install scikit-learn matplotlib pandas kagglehub

# Selective Search requires opencv-contrib-python.
# Plain opencv-python does not provide this functionality.


# ============================================================
# 01. IMPORTS AND SETTINGS
# ============================================================

import os
import glob
import time
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from torchvision.ops import roi_pool, batched_nms

from sklearn.svm import LinearSVC
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Dataset and training settings
NUM_TRAIN_IMAGES = 60      # None means use all training images
NUM_TEST_IMAGES = 20       # None means use all testing images
IMG_SIZE = 400             # Resize images to 400 x 400
NUM_PROPOSALS = 300        # Maximum proposals per image

FAST_EPOCHS = 8
FASTER_EPOCHS = 5
BATCH_SIZE = 4

SCORE_THRESHOLD = 0.5      # Minimum detection probability
NMS_THRESHOLD = 0.3        # Overlap threshold for duplicate removal

# Background MUST be class 0
CLASSES = ['background', 'apple', 'banana', 'orange']
NUM_CLASSES = len(CLASSES)  # 4 classes including background

# Use GPU if available, otherwise CPU
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Reproducible random sampling
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

print("Device:", DEVICE)


# ============================================================
# 02. DATASET DOWNLOAD AND PREPROCESSING
# ============================================================

# Dataset: Fruit Images for Object Detection
# Original dataset: 240 training images, 60 testing images.
# Each JPG image has a corresponding Pascal VOC XML file.
# XML contains object class and bounding box coordinates.

# ---------------- A. DOWNLOAD DATASET ----------------

# OPTIONAL: Skip downloading if dataset is already available.
# Enter local dataset path below if downloaded.

DATA_DIR = ''

if DATA_DIR == '':
    import kagglehub

    DATA_DIR = kagglehub.dataset_download(
        'mbkinaci/fruit-images-for-object-detection'
    )

TRAIN_DIR = os.path.join(DATA_DIR, 'train_zip', 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test_zip', 'test')


# ---------------- B. READ XML ANNOTATIONS ----------------

# Example XML:
# <object>
#     <name>apple</name>
#     <bndbox>
#         <xmin>58</xmin>
#         <ymin>168</ymin>
#         <xmax>186</xmax>
#         <ymax>296</ymax>
#     </bndbox>
# </object>

def read_xml(xml_path):

    # Read the XML document
    root = ET.parse(xml_path).getroot()

    boxes = []
    labels = []

    # Each object represents one fruit
    for obj in root.findall('object'):

        # Get fruit name and bounding box
        name = obj.find('name').text
        b = obj.find('bndbox')

        # Bounding box format: [xmin, ymin, xmax, ymax]
        boxes.append([
            float(b.find('xmin').text),
            float(b.find('ymin').text),
            float(b.find('xmax').text),
            float(b.find('ymax').text)
        ])

        # Convert class name into class number
        # apple = 1, banana = 2, orange = 3
        labels.append(CLASSES.index(name))

    return boxes, labels


# ---------------- C. LOAD AND RESIZE IMAGES ----------------

def load_folder(folder, max_images):

    # Find all XML annotation files
    xml_files = sorted(
        glob.glob(os.path.join(folder, '*.xml'))
    )

    # Mix images from different classes
    random.shuffle(xml_files)

    # Limit number of images for faster training
    if max_images is not None:
        xml_files = xml_files[:max_images]

    data = []

    for xml_path in xml_files:

        # JPG and XML have the same filename
        img = cv2.imread(xml_path.replace('.xml', '.jpg'))

        boxes, labels = read_xml(xml_path)

        # Skip missing images or images without objects
        if img is None or len(boxes) == 0:
            continue

        # OpenCV loads BGR; convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Original image dimensions
        h, w = img.shape[:2]

        # Resize image
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # IMPORTANT:
        # If image size changes, box coordinates must also change.
        # x coordinates scale according to width.
        # y coordinates scale according to height.

        scale = np.array([
            IMG_SIZE / w,
            IMG_SIZE / h,
            IMG_SIZE / w,
            IMG_SIZE / h
        ])

        boxes = np.array(boxes) * scale

        # Keep coordinates inside image boundaries
        boxes = boxes.clip(0, IMG_SIZE - 1)

        # Remove invalid boxes (extra safety check)
        valid = (
            (boxes[:, 2] > boxes[:, 0]) &
            (boxes[:, 3] > boxes[:, 1])
        )

        boxes = boxes[valid]
        labels = np.array(labels)[valid]

        if len(boxes) == 0:
            continue

        # Store image and its ground-truth annotations
        data.append({
            'image': img,
            'boxes': boxes.astype(np.float32),
            'labels': labels.astype(np.int64)
        })

    return data


# Load training and testing data separately
train_data = load_folder(TRAIN_DIR, NUM_TRAIN_IMAGES)
test_data = load_folder(TEST_DIR, NUM_TEST_IMAGES)

assert len(train_data) > 0, "No training images found"
assert len(test_data) > 0, "No testing images found"

print("Training images:", len(train_data))
print("Testing images:", len(test_data))

# Each sample contains:
# image  : (400, 400, 3)
# boxes  : (N, 4)
# labels : (N,)
# N = number of objects in that image


# ---------------- D. DATASET STATISTICS (OPTIONAL) ----------------

counts = [0, 0, 0, 0]

for sample in train_data:
    for label in sample['labels']:
        counts[label] += 1

print("Objects per class:", dict(zip(CLASSES, counts)))


# ============================================================
# 03. DRAW BOUNDING BOXES / VISUALIZE DETECTIONS
# ============================================================

# Used for ground-truth boxes and predicted boxes of ALL models.

def draw_boxes(ax, image, boxes, labels,
               scores=None, title=''):

    ax.imshow(image)

    for i in range(len(boxes)):

        x1, y1, x2, y2 = boxes[i]

        # Rectangle requires:
        # top-left coordinate, width, height
        rectangle = patches.Rectangle(
            (x1, y1),
            x2 - x1,             # width
            y2 - y1,             # height
            fill=False,
            color='lime',
            linewidth=2
        )

        ax.add_patch(rectangle)

        # Convert class number into class name
        text = CLASSES[int(labels[i])]

        # Add detection score if provided
        if scores is not None:
            text += ' %.2f' % scores[i]

        # Display class name above bounding box
        ax.text(
            x1, y1 - 3, text,
            color='black',
            backgroundcolor='lime',
            fontsize=8
        )

    ax.set_title(title)
    ax.axis('off')


# Display a training image with ground-truth boxes
sample = train_data[0]

fig, ax = plt.subplots(figsize=(6, 6))

draw_boxes(
    ax,
    sample['image'],
    sample['boxes'],
    sample['labels'],
    title='Ground Truth'
)

plt.show()


# Helper to display predictions from any model
def show_predictions(predictions, data, title):

    n = min(4, len(data), len(predictions))

    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
    axes = np.atleast_1d(axes)

    for i in range(n):

        p = predictions[i]

        draw_boxes(
            axes[i],
            data[i]['image'],
            p['boxes'],
            p['labels'],
            p['scores'],
            title=title
        )

    plt.tight_layout()
    plt.show()


# ============================================================
# 04. INTERSECTION OVER UNION (IoU)
# ============================================================

# IoU measures overlap between two bounding boxes.
#
# IoU = Intersection Area / Union Area
# Union = Area A + Area B - Intersection
#
# IoU = 0: No overlap
# IoU = 1: Identical boxes
#
# Used for:
# 1. Positive/negative proposal labelling
# 2. Non-Maximum Suppression
# 3. Evaluating object detections

# Compare ONE box against MANY boxes.
# Input: box (4,), boxes (N, 4)
# Output: N IoU values

def compute_iou(box, boxes):

    # Intersection rectangle coordinates
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])

    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    # Intersection area
    # maximum(0, ...) prevents negative dimensions
    overlap = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    # Area of first box
    area_box = (
        (box[2] - box[0]) *
        (box[3] - box[1])
    )

    # Areas of remaining boxes
    area_boxes = (
        (boxes[:, 2] - boxes[:, 0]) *
        (boxes[:, 3] - boxes[:, 1])
    )

    union = area_box + area_boxes - overlap

    # Small value prevents division by zero
    return overlap / (union + 1e-6)


# Example
box = np.array([0, 0, 10, 10])

boxes = np.array([
    [0, 0, 10, 10],
    [5, 5, 15, 15],
    [20, 20, 30, 30]
])

print("IoU:", compute_iou(box, boxes))

# Expected approximately: [1.0, 0.1429, 0.0]


# ============================================================
# 05. SELECTIVE SEARCH - REGION PROPOSAL GENERATION
# ============================================================

# Selective Search generates possible object locations.
# It groups similar regions based on color, texture, size, etc.
#
# It does NOT classify objects.
# It is NOT a trainable neural network.
#
# Used in R-CNN and Fast R-CNN.
# Faster R-CNN replaces it with RPN.
#
# Original R-CNN: approximately 2000 proposals per image.
# This implementation: maximum 300 proposals for faster execution.

cv2.setNumThreads(4)


def selective_search(image, max_boxes=NUM_PROPOSALS):

    # Create Selective Search object
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()

    # Provide input image in BGR format
    ss.setBaseImage(
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )

    # Fast mode generates proposals more quickly
    ss.switchToSelectiveSearchFast()

    # Alternative: ss.switchToSelectiveSearchQuality()
    # Quality mode is slower.

    # Generate region proposals
    rects = ss.process()

    # Output format of process(): (x, y, width, height)
    boxes = []

    for x, y, w, h in rects:

        # Ignore very small regions
        if w >= 20 and h >= 20:

            # Convert xywh to xyxy format
            boxes.append([x, y, x + w, y + h])

        # Stop after required number of proposals
        if len(boxes) == max_boxes:
            break

    # reshape ensures empty output still has shape (0, 4)
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


# ---------------- DISPLAY REGION PROPOSALS ----------------

image = train_data[0]['image']
proposals = selective_search(image)

print("Number of proposals:", len(proposals))

# Display first 50 proposals (optional)
example_props = proposals[:50]

fig, ax = plt.subplots(figsize=(6, 6))

draw_boxes(
    ax,
    image,
    example_props,
    np.zeros(len(example_props), dtype=int),
    title='Selective Search Proposals'
)

plt.show()


# ---------------- PRECOMPUTE TRAINING PROPOSALS ----------------

# Generate proposals once and reuse them in R-CNN and Fast R-CNN.
# This avoids running Selective Search during every training epoch.

for sample in train_data:

    sample['proposals'] = selective_search(sample['image'])


# ============================================================
# 06. POSITIVE AND NEGATIVE PROPOSAL SAMPLING
# ============================================================

# During training, compare proposals with ground-truth boxes.
#
# Positive proposal: contains an object.
# Negative proposal: treated as background.
#
# R-CNN notebook settings:
# IoU >= 0.5         : positive
# IoU < 0.3          : negative
# 0.3 <= IoU < 0.5   : ignored
# Maximum 8 positives and 16 negatives per image.
#
# Fast R-CNN notebook settings:
# IoU >= 0.5         : positive
# IoU < 0.5          : negative
# Maximum 16 positives and 48 negatives per image.
#
# These are simplified notebook settings, not universal rules.


def sample_proposals(proposals, gt_boxes, gt_labels,
                     num_pos, num_neg, neg_iou):

    # Add ground-truth boxes to proposals.
    # This helps ensure positive training samples exist.
    boxes = np.vstack([gt_boxes, proposals])

    # Calculate IoU between each proposal and each GT box
    # Shape: (number of proposals, number of GT boxes)
    ious = np.stack([
        compute_iou(gt, boxes)
        for gt in gt_boxes
    ], axis=1)

    # Maximum IoU for each proposal
    best_iou = ious.max(axis=1)

    # Index of best matching ground-truth box
    best_gt = ious.argmax(axis=1)

    # Find positive and negative proposal indices
    pos = np.where(best_iou >= 0.5)[0]
    neg = np.where(best_iou < neg_iou)[0]

    # Randomly select a limited number of samples
    pos = np.random.permutation(pos)[:num_pos]
    neg = np.random.permutation(neg)[:num_neg]

    # Combine selected positive and negative indices
    keep = np.concatenate([pos, neg])

    # Initially assign background class 0
    labels = np.zeros(len(keep), dtype=np.int64)

    # Assign actual fruit classes to positive proposals
    labels[:len(pos)] = gt_labels[best_gt[pos]]

    # Find corresponding ground-truth box for each proposal
    matched_gt = gt_boxes[best_gt[keep]]

    return boxes[keep], labels, matched_gt


# Example: R-CNN proposal sampling
sample = train_data[0]

boxes, labels, matched_gt = sample_proposals(
    sample['proposals'],
    sample['boxes'],
    sample['labels'],
    num_pos=8,
    num_neg=16,
    neg_iou=0.3
)

# boxes      : selected region proposals
# labels     : fruit class or background
# matched_gt : corresponding ground-truth boxes


# ============================================================
# 07. BOUNDING BOX REGRESSION - ENCODE AND DECODE
# ============================================================

# Region proposals may not perfectly cover objects.
# Bounding box regression improves their position and size.
#
# Four predicted corrections:
# tx = horizontal center correction
# ty = vertical center correction
# tw = width correction
# th = height correction
#
# p = proposal
# g = ground truth
#
# tx = (gx - px) / pw
# ty = (gy - py) / ph
# tw = log(gw / pw)
# th = log(gh / ph)
#
# Regression is trained on FOREGROUND proposals only.
# Background does not have an object box to refine.


# Convert corner coordinates into center coordinates and size
def to_center(boxes):

    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    cx = boxes[:, 0] + w / 2
    cy = boxes[:, 1] + h / 2

    return cx, cy, w, h


# ---------------- ENCODING: USED DURING TRAINING ----------------

# Calculate corrections needed to turn proposal into GT box.
def encode_boxes(proposals, gt):

    px, py, pw, ph = to_center(proposals)
    gx, gy, gw, gh = to_center(gt)

    tx = (gx - px) / pw
    ty = (gy - py) / ph

    tw = np.log(gw / pw)
    th = np.log(gh / ph)

    # Output shape: (N, 4)
    return np.stack([tx, ty, tw, th], axis=1)


# ---------------- DECODING: USED DURING TESTING ----------------

# Apply predicted corrections to original proposals.
def decode_boxes(proposals, deltas):

    px, py, pw, ph = to_center(proposals)

    # Correct center position
    cx = px + deltas[:, 0] * pw
    cy = py + deltas[:, 1] * ph

    # Correct width and height
    # exp reverses log used during encoding
    w = pw * np.exp(deltas[:, 2])
    h = ph * np.exp(deltas[:, 3])

    # Convert back into corner coordinates
    boxes = np.stack([
        cx - w / 2,
        cy - h / 2,
        cx + w / 2,
        cy + h / 2
    ], axis=1)

    # Keep boxes inside image boundaries
    return boxes.clip(0, IMG_SIZE - 1)


# MEMORY TRICK:
# Encode = calculate required correction.
# Decode = apply predicted correction.


# ============================================================
# 08. NON-MAXIMUM SUPPRESSION (NMS)
# ============================================================

# Problem: Model may detect the same object multiple times.
#
# NMS:
# 1. Select highest-scoring bounding box.
# 2. Remove lower-scoring boxes with excessive IoU.
# 3. Repeat for remaining boxes.
#
# Lower NMS threshold = more aggressive suppression.
# Higher NMS threshold = more overlapping boxes retained.
#
# Class-wise NMS compares boxes belonging to the SAME class.
# An apple box does not suppress a banana box.


def class_wise_nms(boxes, scores, labels):

    # Handle empty detections
    if len(boxes) == 0:
        return boxes, scores, labels

    # Remove invalid or collapsed boxes before NMS
    valid = (
        np.isfinite(boxes).all(axis=1) &
        (boxes[:, 2] > boxes[:, 0]) &
        (boxes[:, 3] > boxes[:, 1])
    )

    boxes = boxes[valid]
    scores = scores[valid]
    labels = labels[valid]

    if len(boxes) == 0:
        return boxes, scores, labels

    # batched_nms arguments:
    # boxes         : (N, 4), xyxy format
    # scores        : (N,), detection scores
    # labels        : (N,), class IDs
    # iou_threshold : overlap threshold

    keep = batched_nms(
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.int64),
        NMS_THRESHOLD
    ).numpy()

    # Returns indices of retained boxes
    return boxes[keep], scores[keep], labels[keep]


# Helper: return correctly shaped empty detections
def empty_detection():

    return {
        'boxes': np.zeros((0, 4), dtype=np.float32),
        'labels': np.zeros(0, dtype=np.int64),
        'scores': np.zeros(0, dtype=np.float32)
    }


# ============================================================
# 09. CNN FEATURE EXTRACTION - PRETRAINED RESNET-18
# ============================================================

# Original R-CNN uses AlexNet.
# This simplified implementation uses pretrained ResNet-18.
#
# Remove final classification layer because:
# CNN extracts features.
# SVM performs object classification separately.

resnet = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT
)

# Replace final FC layer with identity operation
resnet.fc = nn.Identity()

# Move to device and use evaluation mode
resnet = resnet.to(DEVICE).eval()

# ResNet-18 now returns 512 features per input region.


# ---------------- IMAGE NORMALIZATION ----------------

# ImageNet mean and standard deviation for RGB channels
MEAN = torch.tensor([
    0.485, 0.456, 0.406
]).view(3, 1, 1)

STD = torch.tensor([
    0.229, 0.224, 0.225
]).view(3, 1, 1)


def to_tensor(image):

    # NumPy array -> PyTorch tensor
    # permute: HWC -> CHW
    # Divide by 255: pixel range 0-255 -> 0-1

    t = torch.from_numpy(image).permute(2, 0, 1).float()
    t = t / 255.0

    # Normalize according to pretrained CNN requirements
    return (t - MEAN) / STD


# ---------------- EXTRACT FEATURES FROM EACH REGION ----------------

# This is the MAIN characteristic of classic R-CNN.
# Each proposed region is cropped and processed independently.

def extract_features(image, boxes):

    if len(boxes) == 0:
        return np.empty((0, 512), dtype=np.float32)

    features = []

    # Process 64 crops at a time to save memory
    for start in range(0, len(boxes), 64):

        crops = []

        for x1, y1, x2, y2 in boxes[start:start+64].astype(int):

            # Crop region: image[rows, columns]
            # Rows correspond to y, columns correspond to x
            crop = image[y1:y2+1, x1:x2+1]

            # Resize every crop to CNN input size
            crop = cv2.resize(crop, (224, 224))

            # Convert crop to normalized tensor
            crops.append(to_tensor(crop))

        # Combine individual crops into a batch
        batch = torch.stack(crops).to(DEVICE)

        # No gradient tracking because CNN is a fixed extractor
        with torch.no_grad():

            # CNN generates 512 features per region
            feats = resnet(batch)

            features.append(feats.cpu())

    # Combine all feature batches
    return torch.cat(features).numpy()


# IMPORTANT SHAPES:
# Original crop      : variable size
# Resized crop       : (224, 224, 3)
# Tensor             : (3, 224, 224)
# Batch              : (N, 3, 224, 224)
# Extracted features : (N, 512)
#
# torch.stack() creates a new batch dimension.
# torch.cat() joins existing tensors along a dimension.


# ============================================================
# 10. CLASSIC R-CNN - ACTUAL LAB TASK (MOST IMPORTANT)
# ============================================================

# Complete pipeline:
# 1. Generate region proposals using Selective Search.
# 2. Label proposals using IoU.
# 3. Crop and resize every region.
# 4. Extract CNN features independently.
# 5. Train SVM classifier.
# 6. Train bounding box regressor.
# 7. Predict classes and refine boxes.
# 8. Apply NMS.
#
# This is a simplified R-CNN with a fixed pretrained backbone,
# not an exact reproduction of the original AlexNet training.


# ---------------- A. PREPARE TRAINING FEATURES ----------------

X = []       # CNN features for SVM
y = []       # Class labels for SVM

reg_X = []   # Foreground features for box regression
reg_y = []   # Required bounding box corrections

for sample in train_data:

    # Select positive and negative proposals
    boxes, labels, matched_gt = sample_proposals(
        sample['proposals'],
        sample['boxes'],
        sample['labels'],
        num_pos=8,
        num_neg=16,
        neg_iou=0.3
    )

    # Extract CNN features from every region
    feats = extract_features(sample['image'], boxes)

    # Store all features for classification
    X.append(feats)
    y.append(labels)

    # Only foreground proposals for regression
    pos = labels > 0

    reg_X.append(feats[pos])

    # Calculate required box corrections
    reg_y.append(
        encode_boxes(boxes[pos], matched_gt[pos])
    )


# Combine training data from all images
X = np.vstack(X)
y = np.concatenate(y)

reg_X = np.vstack(reg_X)
reg_y = np.vstack(reg_y)

print("SVM training shape:", X.shape)
print("Regression training shape:", reg_X.shape)

# SVM requires at least two distinct classes.
assert len(np.unique(y)) >= 2, "Need more training classes"
assert len(reg_X) > 0, "No foreground samples"

# X     : (N, 512)
# y     : (N,)
# reg_X : (number of positive proposals, 512)
# reg_y : (number of positive proposals, 4)


# ---------------- B. TRAIN SVM CLASSIFIER ----------------

# StandardScaler standardizes features:
# approximately zero mean and unit variance.
#
# IMPORTANT: Fit scaler on TRAINING data only.

scaler = StandardScaler().fit(X)

# LinearSVC = linear Support Vector Classifier
# C controls error penalty relative to regularization.
# max_iter = maximum training iterations.

svm = LinearSVC(
    C=1.0,
    max_iter=10000
)

svm.fit(scaler.transform(X), y)

print("SVM training accuracy:",
      svm.score(scaler.transform(X), y))

# Training accuracy is NOT test accuracy.


# ---------------- C. TRAIN BOUNDING BOX REGRESSOR ----------------

# Ridge = linear regression with L2 regularization.
# alpha controls regularization strength.
# This regressor predicts four box corrections.

regressor = Ridge(alpha=1.0)

regressor.fit(
    scaler.transform(reg_X),
    reg_y
)


# ---------------- D. R-CNN INFERENCE / OBJECT DETECTION ----------------

def rcnn_detect(image):

    # Step 1: Generate candidate regions
    proposals = selective_search(image)

    if len(proposals) == 0:
        return empty_detection()

    # Step 2: Extract CNN features from each proposal
    feats = extract_features(image, proposals)

    # Apply same scaler used during training
    feats = scaler.transform(feats)

    # Step 3: Get SVM decision scores
    scores = svm.decision_function(feats)

    # Binary SVM returns a 1D score array.
    # Convert into two class scores if needed.
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)

    # Find class with maximum score for each region
    labels = svm.classes_[scores.argmax(axis=1)]

    # Maximum score for each proposal
    best = scores.max(axis=1)

    # Keep foreground detections with positive SVM scores
    keep = (labels > 0) & (best > 0)

    # Safety check: no accepted foreground predictions
    if not keep.any():
        return empty_detection()

    # Step 4: Predict bounding box corrections
    deltas = regressor.predict(feats[keep])

    # Apply predicted corrections
    boxes = decode_boxes(proposals[keep], deltas)

    # Step 5: Remove duplicate detections
    boxes, best, labels = class_wise_nms(
        boxes,
        best[keep],
        labels[keep]
    )

    return {
        'boxes': boxes,
        'labels': labels,
        'scores': best
    }


# ---------------- E. TEST R-CNN ----------------

rcnn_preds = []

start = time.time()

for sample in test_data:

    prediction = rcnn_detect(sample['image'])

    rcnn_preds.append(prediction)

# Average inference time includes Selective Search
rcnn_time = (time.time() - start) / len(test_data)

print("R-CNN time per image:", rcnn_time)

show_predictions(rcnn_preds, test_data, 'R-CNN')


# IMPORTANT R-CNN FACTS:
# SVM decision scores are NOT probabilities.
# Scores can be negative or positive.
# They do not necessarily sum to 1.
#
# R-CNN is slow because CNN processes every region separately.
# Batch processing crops does not create a shared feature map.


# ============================================================
# 11. FAST R-CNN
# ============================================================

# Main improvement:
# CNN processes the ENTIRE image only once.
#
# Selective Search still generates region proposals.
# RoI Pooling extracts fixed-size features for each proposal
# from the shared feature map.
#
# RoI = Region of Interest.
#
# RoI Pooling converts differently sized regions into
# fixed-size features using max pooling.
#
# Classification: Softmax (instead of SVM)
# Regression: Integrated regression head
#
# Main bottleneck: Selective Search is still slow.


# ---------------- A. DEFINE FAST R-CNN MODEL ----------------

class FastRCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        # Load pretrained ResNet-18
        r = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.DEFAULT
        )

        # Keep convolutional layers up to layer3.
        # Output has 256 channels and total stride 16.
        # Do not include final pooling and classification layer.

        self.backbone = nn.Sequential(
            r.conv1,
            r.bn1,
            r.relu,
            r.maxpool,
            r.layer1,
            r.layer2,
            r.layer3
        )

        # Freeze CNN backbone for faster training.
        # Only newly added FC layers and heads are trained.
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Fully connected layer
        # RoI output: (K, 256, 7, 7)
        # Flatten:    (K, 12544)
        # FC output:  (K, 512)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU()
        )

        # Classification head: predicts raw class logits
        self.cls_head = nn.Linear(512, num_classes)

        # Regression head: predicts tx, ty, tw, th
        # This simplified implementation is class-agnostic.
        self.box_head = nn.Linear(512, 4)


    def forward(self, image, boxes):

        # CNN processes whole image ONLY ONCE.
        # Input:       (1, 3, 400, 400)
        # Feature map: (1, 256, 25, 25)

        feature_map = self.backbone(image)

        # RoI Pooling:
        # feature_map = shared CNN features
        # [boxes] = list containing proposals for one image
        # output_size = fixed spatial output size (7, 7)
        # spatial_scale = 1 / backbone stride = 1/16
        #
        # Example: image coordinate 160 maps to
        # feature-map coordinate 160/16 = 10.

        pooled = roi_pool(
            feature_map,
            [boxes],
            output_size=(7, 7),
            spatial_scale=1/16
        )

        # Fixed-size features for every proposal
        # Shape: (K, 256, 7, 7)

        x = self.fc(pooled)

        # Return classification and regression predictions
        return self.cls_head(x), self.box_head(x)


# Create model
fast_model = FastRCNN(NUM_CLASSES).to(DEVICE)

# Set training mode, but keep frozen backbone in eval mode.
# This prevents BatchNorm running statistics from changing.
fast_model.train()
fast_model.backbone.eval()


# ---------------- B. TRAIN FAST R-CNN ----------------

# Multi-task loss:
# Total Loss = Classification Loss + Bounding Box Loss
#
# Cross-entropy:
# Applied to foreground AND background proposals.
#
# Smooth L1:
# Applied ONLY to foreground proposals.
# Behaves like squared error for small errors and
# absolute error for large errors.

optimizer = torch.optim.Adam(
    [p for p in fast_model.parameters() if p.requires_grad],
    lr=1e-4
)

for epoch in range(FAST_EPOCHS):

    total_loss = 0

    for sample in train_data:

        # Sample foreground and background regions
        boxes, labels, matched_gt = sample_proposals(
            sample['proposals'],
            sample['boxes'],
            sample['labels'],
            num_pos=16,
            num_neg=48,
            neg_iou=0.5
        )

        # Convert whole image into normalized tensor
        image = to_tensor(sample['image'])

        # Add batch dimension:
        # (3, H, W) -> (1, 3, H, W)
        image = image.unsqueeze(0).to(DEVICE)

        # Convert proposals into tensor
        rois = torch.tensor(
            boxes,
            dtype=torch.float32
        ).to(DEVICE)

        # Calculate bounding box regression targets
        targets = torch.tensor(
            encode_boxes(boxes, matched_gt),
            dtype=torch.float32
        ).to(DEVICE)

        # Cross-entropy requires integer class labels
        labels = torch.tensor(
            labels,
            dtype=torch.int64
        ).to(DEVICE)

        # Forward pass
        class_scores, box_deltas = fast_model(image, rois)

        # Classification loss on all proposals
        cls_loss = F.cross_entropy(class_scores, labels)

        # Select foreground proposals
        fg = labels > 0

        # Bounding box regression loss on foreground only
        if fg.any():

            box_loss = F.smooth_l1_loss(
                box_deltas[fg],
                targets[fg]
            )

        else:
            # Avoid NaN loss when no foreground exists
            box_loss = box_deltas.sum() * 0.0

        # Combine both losses
        loss = cls_loss + box_loss

        # Clear previous gradients
        optimizer.zero_grad()

        # Calculate new gradients
        loss.backward()

        # Update trainable model weights
        optimizer.step()

        total_loss += loss.item()

    print(
        "Epoch:", epoch + 1,
        "Loss:", total_loss / len(train_data)
    )


# IMPORTANT:
# Do NOT apply softmax before F.cross_entropy().
# Cross-entropy expects raw logits.
# Apply softmax during inference to obtain probabilities.


# ---------------- C. FAST R-CNN INFERENCE ----------------

fast_model.eval()


def fast_rcnn_detect(image):

    # Generate proposals using Selective Search
    proposals = selective_search(image)

    if len(proposals) == 0:
        return empty_detection()

    # Disable gradient tracking during inference
    with torch.no_grad():

        image_tensor = to_tensor(image).unsqueeze(0).to(DEVICE)

        roi_tensor = torch.tensor(
            proposals,
            dtype=torch.float32
        ).to(DEVICE)

        # CNN once, then RoI Pooling for all proposals
        class_scores, box_deltas = fast_model(
            image_tensor,
            roi_tensor
        )

        # Convert raw logits into class probabilities.
        # dim=1 means apply softmax across classes.
        probs = F.softmax(
            class_scores,
            dim=1
        ).cpu().numpy()

    # Ignore background column when selecting fruit classes.
    # +1 restores actual class IDs after removing column 0.
    labels = probs[:, 1:].argmax(axis=1) + 1

    scores = probs[:, 1:].max(axis=1)

    # Keep sufficiently confident predictions
    keep = scores >= SCORE_THRESHOLD

    if not keep.any():
        return empty_detection()

    # Apply bounding box corrections
    boxes = decode_boxes(
        proposals[keep],
        box_deltas.cpu().numpy()[keep]
    )

    # Remove duplicate detections
    boxes, scores, labels = class_wise_nms(
        boxes,
        scores[keep],
        labels[keep]
    )

    return {
        'boxes': boxes,
        'labels': labels,
        'scores': scores
    }


# ---------------- D. TEST FAST R-CNN ----------------

fast_preds = []

start = time.time()

for sample in test_data:

    fast_preds.append(
        fast_rcnn_detect(sample['image'])
    )

fast_time = (time.time() - start) / len(test_data)

print("Fast R-CNN time per image:", fast_time)

show_predictions(fast_preds, test_data, 'Fast R-CNN')


# FAST R-CNN IMPORTANT SHAPES:
#
# K = number of region proposals
#
# Input image         : (1, 3, 400, 400)
# Shared feature map  : (1, 256, 25, 25)
# RoI Pooling output  : (K, 256, 7, 7)
# Flatten output      : (K, 12544)
# FC output           : (K, 512)
# Classification      : (K, 4)
# Box regression      : (K, 4)
#
# spatial_scale = 1/16 because backbone stride = 16.
# 400 / 16 = 25
# 256 * 7 * 7 = 12544


# ============================================================
# 12. FASTER R-CNN - PRETRAINED TORCHVISION MODEL
# ============================================================

# Faster R-CNN replaces Selective Search with RPN.
#
# RPN = Region Proposal Network.
#
# RPN uses the shared CNN feature map.
# It evaluates anchor boxes of different sizes/aspect ratios.
#
# RPN predicts:
# 1. Objectness score (object or background).
# 2. Bounding box corrections for anchors.
#
# RPN does NOT predict final object classes.
# Final detection head predicts apple, banana, orange, etc.
#
# Original Faster R-CNN uses RoI Pooling.
# Modern Torchvision implementation uses RoI Align.
#
# Torchvision handles RPN, anchors, regression and NMS internally.


# ---------------- A. LOAD PRETRAINED FASTER R-CNN ----------------

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights
)

from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)

# Load pretrained model with MobileNetV3 backbone
# FPN = Feature Pyramid Network
# Pretrained weights are from COCO object detection.

faster_model = fasterrcnn_mobilenet_v3_large_fpn(
    weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
)

# Get number of input features of existing classification head
in_features = (
    faster_model.roi_heads.box_predictor.cls_score.in_features
)

# Replace existing prediction head for our dataset.
# FastRCNNPredictor replaces classification and box regression.
#
# 3 fruit classes + 1 background = 4 classes.

faster_model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features,
    NUM_CLASSES
)

faster_model = faster_model.to(DEVICE)


# ---------------- B. PREPARE IMAGES AND TARGETS ----------------

# Torchvision Faster R-CNN expects:
#
# images: list of tensors
# Each image: (3, H, W), float values from 0 to 1
#
# targets: list of dictionaries
# boxes: Float32 tensor (N, 4)
# labels: Int64 tensor (N,)
#
# IMPORTANT:
# Do NOT manually apply ImageNet mean/std normalization here.
# Torchvision Faster R-CNN normalizes images internally.


def to_faster_input(sample):

    # Convert RGB image into tensor
    image = torch.from_numpy(sample['image'])

    # HWC -> CHW and normalize pixel range
    image = image.permute(2, 0, 1).float() / 255.0

    # Prepare ground-truth dictionary
    target = {
        'boxes': torch.tensor(
            sample['boxes'],
            dtype=torch.float32
        ),

        'labels': torch.tensor(
            sample['labels'],
            dtype=torch.int64
        )
    }

    return image, target


# ---------------- C. TRAIN FASTER R-CNN ----------------

# SGD optimizer:
# lr = learning rate
# momentum = uses previous update direction
# weight_decay = regularization

optimizer = torch.optim.SGD(
    [p for p in faster_model.parameters() if p.requires_grad],
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005
)

# Training mode: model returns a dictionary of losses
faster_model.train()

for epoch in range(FASTER_EPOCHS):

    # Shuffle training images each epoch
    order = list(range(len(train_data)))
    random.shuffle(order)

    total_loss = 0
    num_batches = 0

    # Process images in batches
    for start in range(0, len(order), BATCH_SIZE):

        images = []
        targets = []

        for i in order[start:start+BATCH_SIZE]:

            image, target = to_faster_input(train_data[i])

            # Move image to CPU/GPU
            images.append(image.to(DEVICE))

            # Move target tensors to CPU/GPU
            targets.append({
                k: v.to(DEVICE)
                for k, v in target.items()
            })

        # Training mode requires images AND targets
        loss_dict = faster_model(images, targets)

        # Combine all four losses
        loss = sum(loss_dict.values())

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    print(
        "Epoch:", epoch + 1,
        "Loss:", total_loss / num_batches
    )

print("Last loss dictionary:", loss_dict)


# FASTER R-CNN FOUR LOSSES:
#
# loss_classifier  : final object classification
# loss_box_reg     : final bounding box regression
# loss_objectness  : RPN object/background prediction
# loss_rpn_box_reg : RPN anchor box correction
#
# Total loss = sum of all four losses.


# ---------------- D. FASTER R-CNN INFERENCE ----------------

# Evaluation mode: model returns predictions instead of losses.
faster_model.eval()


def faster_rcnn_detect(image):

    # Convert image to tensor with pixel range 0-1
    image = torch.from_numpy(image)
    image = image.permute(2, 0, 1).float() / 255.0

    with torch.no_grad():

        # Model takes a LIST of images.
        # Output is a list of prediction dictionaries.
        # [0] selects predictions for the first image.

        out = faster_model([image.to(DEVICE)])[0]

    # Keep sufficiently confident predictions
    keep = out['scores'] >= SCORE_THRESHOLD

    return {
        'boxes': out['boxes'][keep].cpu().numpy(),
        'labels': out['labels'][keep].cpu().numpy(),
        'scores': out['scores'][keep].cpu().numpy()
    }


# NMS is already applied internally by Faster R-CNN.
# No need to manually implement Selective Search or NMS here.
#
# NOTE:
# Faster R-CNN uses its own internal NMS thresholds.
# The common NMS_THRESHOLD variable above applies to
# our custom R-CNN and Fast R-CNN implementations.


# ---------------- E. TEST FASTER R-CNN ----------------

faster_preds = []

start = time.time()

for sample in test_data:

    faster_preds.append(
        faster_rcnn_detect(sample['image'])
    )

faster_time = (time.time() - start) / len(test_data)

print("Faster R-CNN time per image:", faster_time)

show_predictions(
    faster_preds,
    test_data,
    'Faster R-CNN'
)


# IMPORTANT: TRAINING VS INFERENCE
#
# model.train():
# - Images and targets required.
# - Returns loss dictionary.
# - Gradients calculated for training.
#
# model.eval():
# - Only images required for inference.
# - Returns boxes, labels and scores.
# - Changes behavior of layers such as BatchNorm and Dropout.
#
# torch.no_grad():
# - Disables gradient tracking.
# - Saves memory and computation.
#
# model.eval() does NOT automatically disable gradients.
# Use model.eval() AND torch.no_grad() for inference.


# ============================================================
# 13. MODEL EVALUATION - PRECISION, RECALL AND COMPARISON
# ============================================================

# True Positive (TP):
# Correct class, IoU >= 0.5, GT not already matched.
#
# False Positive (FP):
# Incorrect detection, poor overlap or duplicate detection.
#
# False Negative (FN):
# Ground-truth object not detected.
#
# Precision = TP / (TP + FP)
# Recall    = TP / (TP + FN)
#
# Example:
# Actual objects = 10
# Predicted objects = 8
# Correct detections = 6
#
# TP = 6, FP = 2, FN = 4
# Precision = 6/8  = 0.75
# Recall    = 6/10 = 0.60


def evaluate(predictions, data):

    tp = 0
    num_detections = 0
    num_objects = 0

    for pred, sample in zip(predictions, data):

        # Ground-truth boxes and class labels
        gt_boxes = sample['boxes']
        gt_labels = sample['labels']

        # Each ground-truth object can be matched only once.
        matched = np.zeros(len(gt_boxes), dtype=bool)

        num_detections += len(pred['boxes'])
        num_objects += len(gt_boxes)

        # Process highest-scoring detections first
        for i in np.argsort(-pred['scores']):

            # Calculate IoU with ground-truth boxes
            ious = compute_iou(
                pred['boxes'][i],
                gt_boxes
            )

            # Reject ground truths belonging to wrong class
            ious[gt_labels != pred['labels'][i]] = 0

            # Reject already matched ground truths
            ious[matched] = 0

            # Correct detection requires IoU >= 0.5
            if len(ious) > 0 and ious.max() >= 0.5:

                # Mark best matching object as used
                matched[ious.argmax()] = True

                tp += 1

    # TP + FP = total detections
    # TP + FN = total ground-truth objects

    precision = tp / num_detections if num_detections else 0
    recall = tp / num_objects if num_objects else 0

    return precision, recall


# ---------------- A. COMPARE ALL THREE MODELS ----------------

results = []

for name, preds, t in [
    ('R-CNN', rcnn_preds, rcnn_time),
    ('Fast R-CNN', fast_preds, fast_time),
    ('Faster R-CNN', faster_preds, faster_time)
]:

    precision, recall = evaluate(preds, test_data)

    results.append({
        'Model': name,
        'Time per image (s)': round(t, 3),
        'Precision': round(precision, 3),
        'Recall': round(recall, 3)
    })

# Convert results into a table
results = pd.DataFrame(results)

print(results)


# ---------------- B. SIDE-BY-SIDE DETECTIONS ----------------

# Display results from all three models on SAME test images.

n = min(3, len(test_data))

fig, axes = plt.subplots(
    3, n,
    figsize=(4*n, 12),
    squeeze=False
)

models = [
    ('R-CNN', rcnn_preds),
    ('Fast R-CNN', fast_preds),
    ('Faster R-CNN', faster_preds)
]

for row, (name, preds) in enumerate(models):

    for col in range(n):

        p = preds[col]

        draw_boxes(
            axes[row, col],
            test_data[col]['image'],
            p['boxes'],
            p['labels'],
            p['scores'],
            title=name
        )

plt.tight_layout()
plt.show()


# ---------------- C. COMPARISON GRAPHS (OPTIONAL) ----------------

# Graph 1: Average inference time
plt.figure()

plt.bar(
    results['Model'],
    results['Time per image (s)']
)

plt.ylabel('Seconds per image')
plt.title('Inference Time Comparison')
plt.show()


# Graph 2: Precision and Recall
x = np.arange(3)

plt.figure()

plt.bar(
    x - 0.2,
    results['Precision'],
    width=0.4,
    label='Precision'
)

plt.bar(
    x + 0.2,
    results['Recall'],
    width=0.4,
    label='Recall'
)

plt.xticks(x, results['Model'])
plt.ylim(0, 1)
plt.legend()
plt.title('Precision and Recall Comparison')
plt.show()

# IMPORTANT:
# Faster R-CNN is generally architecturally more efficient.
# However, actual speed and accuracy depend on hardware,
# backbone, image size, proposal count and training settings.
# Never assume it always produces the highest measured accuracy.


# ============================================================
# 14. LAB MANUAL - BCCD DATASET AND KERAS FASTER R-CNN
# ============================================================

# THIS SECTION IS FOR MANUAL-BASED EXAM QUESTIONS ONLY.
# Do NOT use BCCD for the actual assigned R-CNN task.
#
# BCCD = Blood Cell Count and Detection dataset.
#
# RBC       : Red Blood Cells, carry oxygen using hemoglobin.
# WBC       : White Blood Cells, immune defense.
# Platelets : Help blood clotting.
#
# Manual training dataset statistics:
# Unique images = 254
# RBC           = 2909
# WBC           = 262
# Platelets     = 252
#
# CSV columns:
# image_names, cell_type, xmin, xmax, ymin, ymax
#
# NOTE:
# The following functions are separate manual examples.
# Call them only when BCCD dataset is available.


# ---------------- A. EXPLORE BCCD DATASET ----------------

def explore_bccd(csv_path='train.csv',
                 image_path='images/1.jpg'):

    # Read CSV annotation file
    train = pd.read_csv(csv_path)

    # Display first five rows
    print(train.head())

    # Count unique image filenames
    print(train['image_names'].nunique())

    # Count number of objects per cell class
    print(train['cell_type'].value_counts())

    # Load and display image
    img = plt.imread(image_path)

    plt.imshow(img)
    plt.axis('off')
    plt.show()

    return train


# Example:
# train = explore_bccd()


# ---------------- B. DRAW BCCD BOUNDING BOXES ----------------

def draw_bccd(train, image_path='images/1.jpg'):

    img = plt.imread(image_path)

    fig = plt.figure()

    # add_axes([left, bottom, width, height])
    ax = fig.add_axes([0, 0, 1, 1])

    ax.imshow(img)

    # Select annotations belonging to image 1.jpg
    rows = train[train.image_names == '1.jpg']

    # iterrows returns index and row
    for index, row in rows.iterrows():

        # Calculate rectangle dimensions
        width = row.xmax - row.xmin
        height = row.ymax - row.ymin

        # Assign different colors to different cell classes
        if row.cell_type == 'RBC':
            edgecolor = 'r'

        elif row.cell_type == 'WBC':
            edgecolor = 'b'

        else:
            edgecolor = 'g'

        # Display cell type near bounding box
        ax.annotate(
            row.cell_type,
            xy=(row.xmax - 40, row.ymin + 20),
            color=edgecolor
        )

        # Draw rectangle
        rect = patches.Rectangle(
            (row.xmin, row.ymin),
            width,
            height,
            edgecolor=edgecolor,
            facecolor='none'
        )

        ax.add_patch(rect)

    plt.show()


# Example:
# draw_bccd(train)


# ---------------- C. PREPARE KERAS FASTER R-CNN ANNOTATIONS ----------------

# Keras-frcnn expects each annotation in this format:
#
# filepath,x1,y1,x2,y2,class_name
#
# Example:
# train_images/1.jpg,68,154,165,249,RBC
#
# IMPORTANT:
# CSV column order and required annotation order are different.
# Required box order: xmin, ymin, xmax, ymax


def prepare_keras_annotations(train):

    data = pd.DataFrame()

    # Add image path
    data['format'] = 'train_images/' + train['image_names']

    # Append bounding box coordinates and class name
    data['format'] = (
        data['format'] + ',' +
        train['xmin'].astype(str) + ',' +
        train['ymin'].astype(str) + ',' +
        train['xmax'].astype(str) + ',' +
        train['ymax'].astype(str) + ',' +
        train['cell_type']
    )

    # Save annotation text file without header or index
    data.to_csv(
        'annotate.txt',
        header=None,
        index=None,
        sep=' '
    )

    print(data.head())

    return data


# Example:
# annotations = prepare_keras_annotations(train)


# ---------------- D. KERAS FASTER R-CNN TERMINAL COMMANDS ----------------

# Clone repository:
# git clone https://github.com/kbardool/keras-frcnn.git

# Place training images, testing images and annotate.txt
# in the appropriate repository folders.

# Change directory:
# cd keras-frcnn

# Train model using simple annotation parser:
# python train_frcnn.py -o simple -p annotate.txt

# -o simple : simple annotation parser
# -p        : path to annotations

# For testing, the manual instructs commenting out
# cv2.imshow() and cv2.waitKey() in test_frcnn.py
# and enabling image saving.

# Test model:
# python test_frcnn.py -p test_images

# -p test_images : path to testing images

# The manual does not provide the complete internal
# implementation of this repository.
# It is an older Keras repository, so compatibility with
# modern TensorFlow/Keras versions is not guaranteed.


# ============================================================
# 15. FINAL EXAM REVISION - THEORY AND FACTUAL MCQ TRAPS
# ============================================================

# ---------------- R-CNN (2014) ----------------
#
# Full form: Region-based Convolutional Neural Network.
# Region proposals: Selective Search.
# Original proposals: approximately 2000.
# CNN runs separately on every region.
# Original backbone: AlexNet.
# Our backbone: pretrained ResNet-18.
# Classifier: SVM.
# Bounding box regression: separate regressor.
# Training: multiple stages.
# Main disadvantage: repeated CNN computation.
# Manual illustrative inference time: 40-50 seconds/image.


# ---------------- FAST R-CNN (2015) ----------------
#
# Region proposals: Selective Search.
# CNN runs once on the whole image.
# Uses shared convolutional feature map.
# RoI Pooling produces fixed-size features.
# Fully connected layers process pooled features.
# Classifier: Softmax.
# Classification and regression are trained together.
# Main disadvantage: Selective Search remains a bottleneck.
# Manual illustrative inference time: 2 seconds/image.


# ---------------- FASTER R-CNN (2015) ----------------
#
# Region proposals: Region Proposal Network (RPN).
# RPN and detection head share CNN features.
# RPN predicts objectness and anchor corrections.
# Final classifier predicts object classes.
# Uses integrated classification and regression heads.
# Can be trained end-to-end.
# Original architecture: RoI Pooling.
# Modern Torchvision implementation: RoI Align.
# Manual illustrative inference time: 0.2 seconds/image.
#
# These timing values are from the manual, not guaranteed
# performance measurements of our notebook.


# ---------------- IMPORTANT FUNCTION PURPOSES ----------------
#
# cv2.imread()
#     Load image from disk.
#
# cv2.cvtColor()
#     Convert between BGR and RGB.
#
# cv2.resize()
#     Change image dimensions.
#
# ET.parse()
#     Read XML annotation document.
#
# root.findall('object')
#     Find all annotated objects.
#
# ss.process()
#     Generate region proposals in xywh format.
#
# np.vstack()
#     Stack arrays vertically.
#
# np.concatenate()
#     Join arrays along an existing axis.
#
# np.argmax()
#     Return index of maximum value.
#
# np.where()
#     Find indices satisfying a condition.
#
# np.random.permutation()
#     Randomly shuffle values.
#
# nn.Identity()
#     Return input unchanged; used to remove classification layer.
#
# torch.from_numpy()
#     Convert NumPy array into tensor.
#
# permute(2, 0, 1)
#     Convert HWC image into CHW format.
#
# unsqueeze(0)
#     Add batch dimension.
#
# torch.stack()
#     Combine tensors along a new dimension.
#
# torch.cat()
#     Join tensors along an existing dimension.
#
# StandardScaler()
#     Standardize extracted CNN features.
#
# LinearSVC()
#     Train linear SVM classifier.
#
# decision_function()
#     Return SVM decision scores, NOT probabilities.
#
# Ridge()
#     Linear regression with L2 regularization.
#
# roi_pool()
#     Extract fixed-size features from shared feature map.
#
# nn.Flatten()
#     Flatten spatial feature dimensions.
#
# nn.Linear()
#     Fully connected layer.
#
# nn.ReLU()
#     Activation function: max(0, x).
#
# F.cross_entropy()
#     Classification loss using raw logits.
#
# F.smooth_l1_loss()
#     Bounding box regression loss.
#
# F.softmax()
#     Convert logits into class probabilities.
#
# batched_nms()
#     Class-wise duplicate detection removal.
#
# FastRCNNPredictor()
#     Replace Faster R-CNN prediction head.
#
# model.train()
#     Set training behavior.
#
# model.eval()
#     Set evaluation behavior.
#
# torch.no_grad()
#     Disable gradient tracking.
#
# optimizer.zero_grad()
#     Clear previous gradients.
#
# loss.backward()
#     Calculate gradients.
#
# optimizer.step()
#     Update model weights.
#
# loss.item()
#     Convert scalar loss tensor into Python number.


# ---------------- IMPORTANT SCENARIO-BASED MCQs ----------------
#
# Q: CNN runs separately for every proposed region?
# A: R-CNN.
#
# Q: CNN runs once but Selective Search is still used?
# A: Fast R-CNN.
#
# Q: Region proposals are generated by a trainable network?
# A: Faster R-CNN.
#
# Q: Why use RoI Pooling?
# A: Convert differently sized regions into fixed-size features.
#
# Q: Why use spatial_scale=1/16?
# A: Map image coordinates to feature-map coordinates.
#
# Q: What happens if bounding boxes are not resized with image?
# A: Ground-truth annotations become incorrectly positioned.
#
# Q: Why remove final ResNet classification layer?
# A: Obtain CNN features instead of ImageNet class predictions.
#
# Q: Why is regression trained only on foreground?
# A: Background has no meaningful object box to refine.
#
# Q: Why include background in number of classes?
# A: Model must distinguish objects from background.
#
# Q: What happens if confidence threshold decreases?
# A: More detections retained, potentially more false positives.
#
# Q: What happens if NMS threshold decreases?
# A: More aggressive removal of overlapping detections.
#
# Q: Difference between confidence threshold and NMS?
# A: Confidence threshold removes low-scoring predictions.
#    NMS removes overlapping duplicate predictions.
#
# Q: Difference between SVM scores and Softmax probabilities?
# A: SVM scores are not probabilities.
#    Softmax probabilities range from 0 to 1 and sum to 1.
#
# Q: Does RPN classify fruit types?
# A: No. It predicts objectness and anchor corrections.
#
# Q: Why use torch.no_grad() during inference?
# A: Reduce memory and computation by disabling gradients.
#
# Q: Does model.eval() disable gradient tracking?
# A: No.
#
# Q: Why not apply softmax before cross-entropy?
# A: Cross-entropy expects raw logits and internally applies
#    the required log-softmax operation.
#
# Q: What happens if test data is used to fit StandardScaler?
# A: Data leakage.
#
# Q: Can multiple detections match the same ground-truth box?
# A: Only one counts as a true positive in this evaluation.
#
# Q: What if predicted class is correct but IoU is below 0.5?
# A: It does not count as a true positive in this evaluation.


# ============================================================
#                    END OF LAB 08 CHEAT SHEET
# ============================================================
# ----------------------------------------------- END LAB 8 -------------------------------------------------------------------------
# -----------------------------------------------  LAB 9 -------------------------------------------------------------------------
# ================================================================
# COMPUTER VISION LAB 09 - COMPLETE CODING CHEAT SHEET
# ================================================================
#
# CONTENTS (Search using Ctrl + F):
#
# PART A: LAB MANUAL
# A1. Basic Webcam Capture
# A2. YOLO Object Detection
# A3. SSD using TensorFlow
# A4. RetinaNet using PyTorch
# A5. Zero-Shot Learning
# A6. One-Shot Learning - Siamese Network
# A7. Contrastive Loss
# A8. Few-Shot Learning - Prototypical Network
# A9. MediaPipe Pose Estimation
#
# PART B: LAB TASKS
# Q1. YOLO Lab Asset Detection
# Q2. YOLOv3, SSD300 and RetinaNet Implementation
# Q3. Performance Evaluation and Comparison
# Q4. Best Model for Different Scenarios
# Q5. Real-Time Human Pose Estimation
# Q5(a). Automatic Skeleton Drawing
# Q5(b). Manual Skeleton Drawing
# Q5(c). Joint Angle Calculation
# Q5(d). Landmark Coordinates and CSV
# Q5(e). Video Processing and Saving
#
# PART C: IMPORTANT FACTS, FORMULAS AND MCQ TRAPS
#
# IMPORTANT:
# Run the required sections separately.
# Q3 depends on Q2 functions and models.
# Q4 depends on Q3 results.
# Replace image/video paths with your actual paths.
# Pretrained weights may require downloading on first use.
# ================================================================


# ================================================================
# COMMON LIBRARIES
# ================================================================

# Install required libraries in terminal:
# pip install ultralytics opencv-python torch torchvision
# pip install numpy pandas matplotlib
#
# For manual's SSD implementation:
# pip install tensorflow
#
# For manual's MediaPipe implementation:
# Install a MediaPipe version supporting mp.solutions.pose.

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import time
import math
import os

from ultralytics import YOLO

# Automatically select GPU if available, otherwise CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Create folder for saving output images and videos
os.makedirs("outputs", exist_ok=True)


# ================================================================
# COMMON HELPER 1: DISPLAY IMAGE USING MATPLOTLIB
# ================================================================

def show_image(img, title="Image"):

    # OpenCV uses BGR, Matplotlib uses RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(rgb)
    plt.title(title)
    plt.axis("off")
    plt.show()


# ================================================================
# COMMON HELPER 2: DRAW BOUNDING BOX AND LABEL
# ================================================================

def draw_label(img, box, text, color=(0, 255, 0)):

    # Convert floating-point coordinates into integers
    x1, y1, x2, y2 = map(int, box)

    # Draw rectangle using top-left and bottom-right coordinates
    # Parameters: image, start, end, BGR color, thickness
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Display class name and confidence above bounding box
    # Parameters: image, text, position, font, scale, color, thickness
    cv2.putText(
        img,
        text,
        (x1, max(y1 - 10, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

    return img


# ################################################################
#                    PART A: LAB MANUAL
# ################################################################


# ================================================================
# A1. BASIC WEBCAM CAPTURE
# ================================================================
#
# VideoCapture(0) = default webcam
# VideoCapture(1) = another connected camera
# VideoCapture("video.mp4") = recorded video
#
# cap.read() returns:
# ret   = True if frame successfully captured
# frame = captured image
# ================================================================

cap = cv2.VideoCapture(0)

# Request webcam resolution
cap.set(3, 640)  # Property 3 = frame width
cap.set(4, 480)  # Property 4 = frame height

while True:

    # Read one frame
    ret, frame = cap.read()

    # Stop if frame cannot be captured
    if not ret:
        break

    # Display current frame
    cv2.imshow("Webcam", frame)

    # Wait 1 millisecond; stop when q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release webcam resources
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()


# ================================================================
# A2. YOLO OBJECT DETECTION - MANUAL IMPLEMENTATION
# ================================================================
#
# YOLO = You Only Look Once
#
# One-stage detector:
# Predicts bounding boxes and classes in one forward pass.
#
# Output:
# 1. Bounding box coordinates
# 2. Class ID
# 3. Confidence score
#
# YOLOv8n:
# n = Nano, lightweight model
# Pretrained on 80 COCO classes
# ================================================================

# Load pretrained model
model = YOLO("yolov8n.pt")

# Manual uses a local weights folder:
# model = YOLO("yolo-Weights/yolov8n.pt")

# Manual defines all 80 COCO class names manually.
# model.names is a simpler and safer alternative.
classNames = model.names

# Open webcam
cap = cv2.VideoCapture(0)

cap.set(3, 640)
cap.set(4, 480)

while True:

    success, img = cap.read()

    if not success:
        break

    # stream=True returns a generator of prediction results
    results = model(img, stream=True, verbose=False)

    # Iterate over prediction results
    for r in results:

        # All bounding boxes detected in current frame
        boxes = r.boxes

        for box in boxes:

            # xyxy = [xmin, ymin, xmax, ymax]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Confidence score between 0 and 1
            score = float(box.conf[0])

            # Manual rounds confidence upward to 2 decimal places
            confidence = math.ceil(score * 100) / 100

            # Extract numeric class ID
            cls = int(box.cls[0])

            # Convert class ID into class name
            name = classNames[cls]

            # Print detected object information
            print("Confidence:", confidence)
            print("Class name:", name)

            # Draw bounding box
            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (255, 0, 255),
                3
            )

            # Display class and confidence
            cv2.putText(
                img,
                f"{name} {confidence:.2f}",
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

    cv2.imshow("YOLO Detection", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


# ================================================================
# A2(b). SHORTEST YOLO IMPLEMENTATION - AUTOMATIC DRAWING
# ================================================================
#
# Use this if examiner only asks to detect and display objects.
# result.plot() automatically draws bounding boxes and labels.
# ================================================================

model = YOLO("yolov8n.pt")

img = cv2.imread("test.jpg")

# conf=0.4 removes detections below confidence threshold
result = model(img, conf=0.4, verbose=False)[0]

# Automatically draw detections
out = result.plot()

show_image(out, "YOLO Detection")

# Save detected image
cv2.imwrite("outputs/yolo_detection.jpg", out)


# ================================================================
# A2(c). DETECT ONLY A PARTICULAR CLASS
# ================================================================
#
# Useful for manual's car detection exercise.
# COCO class ID 2 = car
# classes=[2] filters existing classes.
# It does NOT teach YOLO a new class.
# ================================================================

model = YOLO("yolov8n.pt")

results = model.predict(
    source="test_images/",  # Image, folder or video
    classes=[2],           # Detect cars only
    conf=0.4,              # Confidence threshold
    save=True              # Save predictions
)

# For multiple existing COCO classes:
# classes=[0, 1, 2]
# 0 = person, 1 = bicycle, 2 = car

# Manual also mentions helmet compliance monitoring.
# Standard COCO YOLO does not have a helmet class.
# A custom helmet detector or suitable open-vocabulary model
# is required to detect helmets.


# ================================================================
# A3. SSD - SINGLE SHOT MULTIBOX DETECTOR
# ================================================================
#
# SSD is a one-stage object detector.
#
# Uses:
# - VGG16 or MobileNet backbone
# - Multiple feature maps of different resolutions
# - Default boxes (anchors)
#
# Predicts bounding boxes and class probabilities in one pass.
#
# MANUAL IMPLEMENTATION: TensorFlow SavedModel
# ================================================================

import tensorflow as tf

# Load downloaded pretrained SSD MobileNetV2 SavedModel
# This folder must exist on your computer
detector = tf.saved_model.load(
    "ssd_mobilenet_v2_fpnlite_320x320/saved_model"
)

# Read image
img = cv2.imread("test.jpg")

# Convert BGR to RGB for correct model input
# This conversion is added to the manual's original code.
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert image into TensorFlow tensor
# [rgb] adds batch dimension
# Shape: (1, H, W, 3)
input_tensor = tf.convert_to_tensor([rgb])

# Perform object detection
detections = detector(input_tensor)

# Print predicted class IDs
print(detections["detection_classes"])

# Other common output fields
print(detections["detection_boxes"])
print(detections["detection_scores"])
print(detections["num_detections"])

# TensorFlow detection_boxes commonly use normalized coordinates:
# [ymin, xmin, ymax, xmax]
#
# Unlike YOLO's pixel coordinates:
# [xmin, ymin, xmax, ymax]


# ================================================================
# A4. RETINANET - MANUAL IMPLEMENTATION
# ================================================================
#
# Developed by Facebook AI Research (FAIR) in 2017.
#
# Uses:
# - ResNet backbone
# - Feature Pyramid Network (FPN)
# - Focal Loss
#
# FPN helps detect objects at different scales.
# Focal Loss reduces the contribution of easy examples
# and focuses training on difficult examples.
#
# Addresses foreground/background class imbalance.
# ================================================================

from torchvision.models.detection import retinanet_resnet50_fpn

# Original manual syntax (older Torchvision versions):
# retina_model = retinanet_resnet50_fpn(pretrained=True)

# Modern equivalent:
from torchvision.models.detection import RetinaNet_ResNet50_FPN_Weights

retina_weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT

retina_model = retinanet_resnet50_fpn(
    weights=retina_weights
)

# Set model to evaluation mode
retina_model.eval()

print("RetinaNet model loaded successfully!")

# Complete RetinaNet detection implementation is in Q2.


# ================================================================
# A5. ZERO-SHOT LEARNING (ZSL)
# ================================================================
#
# Zero-shot = 0 training examples of a new class.
#
# Uses semantic descriptions, attributes or text embeddings.
#
# Example:
# Recognize zebra using information about stripes and appearance.
#
# IMPORTANT CORRECTION TO MANUAL:
#
# The manual uses standard YOLOv8n with:
# model.predict(source="test_images/",
#               classes=[0, 1, 2],
#               names=["dog", "cat", "zebra"],
#               show=True)
#
# This is not genuine zero-shot detection.
# Standard YOLOv8n has fixed trained classes.
# classes=[...] only filters existing class IDs.
# Renaming classes cannot teach a model new objects.
#
# Correct open-vocabulary alternative: YOLO-World
# ================================================================

from ultralytics import YOLO

# Load open-vocabulary object detection model
world_model = YOLO("yolov8s-world.pt")

# Specify objects using text prompts
world_model.set_classes(["dog", "cat", "zebra", "helmet"])

# Detect requested objects
results = world_model.predict(
    source="test.jpg",
    conf=0.3
)

# Display predictions
results[0].show()

# No class-specific retraining is performed here.
# This demonstrates text-conditioned detection.


# ================================================================
# A6. ONE-SHOT LEARNING - SIAMESE NETWORK
# ================================================================
#
# One-shot = one reference example per new class.
#
# Siamese Network:
# - Takes two images as input
# - Both images pass through the SAME network
# - Network branches share weights
# - Generates embeddings for both images
# - Compares embeddings to measure similarity
#
# Input shape: (Batch, 3, 32, 32)
# Output shape: (Batch, 64)
# ================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNet(nn.Module):

    def __init__(self):

        # Initialize parent PyTorch class
        super(SiameseNet, self).__init__()

        # CNN for feature extraction
        self.conv = nn.Sequential(

            # Input: 3 channels
            # Output: 16 channels
            # Kernel size: 3x3
            # Spatial size: 32x32 -> 30x30
            nn.Conv2d(3, 16, 3),

            # Introduce non-linearity
            nn.ReLU(),

            # Reduce spatial dimensions by half
            # 30x30 -> 15x15
            nn.MaxPool2d(2),

            # 16 input channels -> 32 output channels
            # 15x15 -> 13x13
            nn.Conv2d(16, 32, 3),

            nn.ReLU(),

            # 13x13 -> 6x6
            nn.MaxPool2d(2)
        )

        # Fully connected layers generate embedding
        self.fc = nn.Sequential(

            # Flattened features = 32 * 6 * 6 = 1152
            nn.Linear(32 * 6 * 6, 128),

            nn.ReLU(),

            # Final embedding has 64 features
            nn.Linear(128, 64)
        )

    # Process one image through shared network
    def forward_one(self, x):

        # Extract CNN features
        x = self.conv(x)

        # Flatten while preserving batch dimension
        # (B, 32, 6, 6) -> (B, 1152)
        x = x.view(x.size(0), -1)

        # Generate 64-dimensional embedding
        x = self.fc(x)

        return x

    # Process both input images
    def forward(self, input1, input2):

        # SAME network used for both inputs
        out1 = self.forward_one(input1)
        out2 = self.forward_one(input2)

        return out1, out2


# Example usage
siamese = SiameseNet()

# Two example image tensors
# Shape: batch size, channels, height, width
image1 = torch.rand(1, 3, 32, 32)
image2 = torch.rand(1, 3, 32, 32)

# Generate embeddings
out1, out2 = siamese(image1, image2)

print(out1.shape)  # torch.Size([1, 64])
print(out2.shape)  # torch.Size([1, 64])

# IMPORTANT:
# These are randomly initialized embeddings.
# Meaningful similarity requires training the network.


# ================================================================
# A7. CONTRASTIVE LOSS - SIAMESE NETWORK
# ================================================================
#
# Purpose:
# Bring similar image embeddings closer.
# Push dissimilar image embeddings apart.
#
# MANUAL'S LABEL CONVENTION:
# label = 0 means SIMILAR
# label = 1 means DISSIMILAR
#
# D = Euclidean distance between embeddings
# m = margin
#
# Loss = (1-y)*D^2 + y*max(0, m-D)^2
#
# Similar pair:
# Loss = D^2
# Smaller distance gives smaller loss.
#
# Dissimilar pair:
# Loss = max(0, margin-D)^2
# No penalty once distance reaches margin.
# ================================================================

def contrastive_loss(out1, out2, label, margin=1.0):

    # Euclidean distance between two embeddings
    dist = F.pairwise_distance(out1, out2)

    # Similar pairs: minimize distance
    similar_loss = (1 - label) * torch.pow(dist, 2)

    # Dissimilar pairs: maintain minimum separation
    dissimilar_loss = label * torch.pow(
        torch.clamp(margin - dist, min=0.0),
        2
    )

    # Combine both losses
    loss = similar_loss + dissimilar_loss

    # Average loss across batch
    return loss.mean()


# Example: similar image pair
label = torch.tensor([0.0])

loss = contrastive_loss(out1, out2, label)

print("Contrastive loss:", loss.item())


# OPTIONAL: One training step
# Use real labeled image pairs for actual training.

optimizer = torch.optim.Adam(siamese.parameters(), lr=0.001)

# Clear previous gradients
optimizer.zero_grad()

# Forward pass
out1, out2 = siamese(image1, image2)

# Calculate loss
loss = contrastive_loss(out1, out2, label)

# Calculate gradients
loss.backward()

# Update model weights
optimizer.step()


# ================================================================
# A8. FEW-SHOT LEARNING - PROTOTYPICAL NETWORK
# ================================================================
#
# Few-shot = small number of examples per new class.
# Manual mentions approximately 2-50 examples per class.
#
# Often uses:
# - Transfer learning
# - Meta-learning
# - Prototypical Networks
# - MAML
#
# Prototype = mean embedding of all support samples of a class.
#
# Support set = labeled examples of classes.
# Query = new sample to classify.
#
# Manual uses COSINE SIMILARITY for classification.
# Higher cosine similarity = more similar.
# Therefore use argmax().
# ================================================================

def compute_prototypes(features, labels):

    # Get unique class labels
    classes = torch.unique(labels)

    prototypes = []

    for cls in classes:

        # Select embeddings belonging to current class
        cls_feats = features[labels == cls]

        # Average across samples
        # dim=0 means average along sample dimension
        prototype = cls_feats.mean(dim=0)

        prototypes.append(prototype)

    # Convert list of prototypes into tensor
    # Shape: (number_of_classes, embedding_dimension)
    return torch.stack(prototypes)


def classify_query(query_feat, prototypes):

    # unsqueeze(0) adds a sample dimension
    # Example: (64,) -> (1, 64)

    # Compare query against every class prototype
    sims = F.cosine_similarity(
        query_feat.unsqueeze(0),
        prototypes
    )

    # Highest cosine similarity is best
    pred_class = sims.argmax()

    return pred_class


# Example embeddings of 4 support samples
features = torch.tensor([
    [1.0, 1.0],
    [1.0, 2.0],
    [5.0, 1.0],
    [6.0, 1.0]
])

# Two examples from each class
labels = torch.tensor([0, 0, 1, 1])

# Compute class prototypes
prototypes = compute_prototypes(features, labels)

print("Prototypes:", prototypes)

# New query embedding
query = torch.tensor([1.0, 1.5])

# Find most similar prototype
pred_index = classify_query(query, prototypes)

# Convert prototype index to actual class label
classes = torch.unique(labels)
pred_label = classes[pred_index]

print("Predicted class:", pred_label.item())


# ================================================================
# A8(b). ALTERNATIVE: EUCLIDEAN DISTANCE CLASSIFICATION
# ================================================================
#
# Not the manual's exact implementation.
# Useful if exam specifically asks for distance-based prototypes.
#
# Cosine similarity -> highest value -> argmax()
# Euclidean distance -> smallest value -> argmin()
# ================================================================

def classify_euclidean(query_features, prototypes):

    # Shape:
    # Query features: (Q, D)
    # Prototypes:     (C, D)
    # Distances:      (Q, C)

    distances = torch.cdist(query_features, prototypes)

    # Select closest prototype for each query
    return distances.argmin(dim=1)


pred_indices = classify_euclidean(
    query.unsqueeze(0),
    prototypes
)

print("Predicted class:", classes[pred_indices])


# ================================================================
# A9. POSE ESTIMATION USING MEDIAPIPE - MANUAL CODE
# ================================================================
#
# Pose estimation detects body joints/keypoints.
#
# 2D pose: x, y
# 3D pose: x, y, z
#
# MediaPipe Pose detects 33 body landmarks.
#
# Applications:
# Fitness tracking, gesture recognition, sports analysis.
#
# IMPORTANT:
# This is the older MediaPipe Solutions API used in manual.
# Requires a compatible MediaPipe version.
# ================================================================

import mediapipe as mp

# Access pose estimation module
mp_pose = mp.solutions.pose

# True means treat every input as an independent static image
pose = mp_pose.Pose(static_image_mode=True)

# Drawing utilities for landmarks and skeleton
mp_drawing = mp.solutions.drawing_utils

# Read image
image = cv2.imread("person.jpg")

# MediaPipe expects RGB image
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Detect pose landmarks
results = pose.process(image_rgb)

# Check whether pose was detected
if results.pose_landmarks:

    # Draw landmarks and connections between landmarks
    mp_drawing.draw_landmarks(
        image,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS
    )

cv2.imshow("Pose Estimation", image)

# Wait until any key is pressed
cv2.waitKey(0)

cv2.destroyAllWindows()

pose.close()


# ================================================================
# A9(b). MEDIAPIPE REAL-TIME WEBCAM POSE ESTIMATION
# ================================================================
#
# Extension of manual's static image implementation.
# static_image_mode=False enables video tracking behavior.
# ================================================================

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect landmarks
    results = pose.process(rgb)

    if results.pose_landmarks:

        # Draw skeleton
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        # Example: get left shoulder landmark
        # MediaPipe index 11 = left shoulder
        landmark = results.pose_landmarks.landmark[11]

        # Normalized landmark coordinates
        print(landmark.x, landmark.y, landmark.z)

        # Convert normalized x,y into pixel coordinates
        h, w = frame.shape[:2]

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        print("Pixel coordinates:", x, y)

    cv2.imshow("MediaPipe Pose", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()


# ################################################################
#                    PART B: LAB TASKS
# ################################################################


# ================================================================
# Q1. DETECT LAB ASSETS USING YOLO
# ================================================================
#
# Objective:
# Detect lab assets such as laptops, keyboards, mouse, chairs etc.
#
# Lab assets = green bounding boxes
# Other objects = grey bounding boxes
#
# Also count number of detected lab assets.
#
# Notebook uses static images.
# Webcam implementation is also included for actual task.
# ================================================================

model = YOLO("yolov8n.pt")

# These objects belong to pretrained COCO classes
LAB_ASSETS = [
    "laptop",
    "keyboard",
    "mouse",
    "tv",
    "chair",
    "cell phone",
    "bottle",
    "book",
    "cup",
    "backpack",
    "clock",
    "remote"
]

# OpenCV uses BGR colors
ASSET_COLOR = (0, 220, 0)       # Green
OTHER_COLOR = (180, 180, 180)   # Grey


def detect_lab_assets(img, conf=0.3):

    # Copy image so original remains unchanged
    out = img.copy()

    # Dictionary for counting lab assets
    counts = {}

    # Perform object detection
    result = model(img, conf=conf, verbose=False)[0]

    # Process every detected object
    for box in result.boxes:

        # Class ID -> class name
        label = model.names[int(box.cls[0])]

        # Confidence score
        score = float(box.conf[0])

        # Bounding box coordinates
        coords = box.xyxy[0].tolist()

        # Check whether detected object is a lab asset
        if label in LAB_ASSETS:

            color = ASSET_COLOR

            # If label does not exist, start from zero
            # Then increase count by one
            counts[label] = counts.get(label, 0) + 1

        else:

            color = OTHER_COLOR

        # Draw bounding box, class name and confidence
        draw_label(
            out,
            coords,
            f"{label} {score:.2f}",
            color
        )

    return out, counts


# ================================================================
# Q1(a). DETECT LAB ASSETS IN STATIC IMAGES
# ================================================================

LAB_IMAGES = [
    "images/office.jpg",
    "images/desk.jpg",
    "images/meeting_room.jpg"
]

for path in LAB_IMAGES:

    # Read image
    img = cv2.imread(path)

    # Skip if image does not exist
    if img is None:
        continue

    # Detect assets
    out, counts = detect_lab_assets(img)

    # Print individual asset counts
    print("Asset counts:", counts)

    # Total number of detected lab assets
    print("Total assets:", sum(counts.values()))

    # Extract filename from path
    name = os.path.basename(path)

    # Save result
    cv2.imwrite(f"outputs/task1_{name}", out)

    # Display result
    show_image(out, name)


# ================================================================
# Q1(b). REAL-TIME LAB ASSET DETECTION USING WEBCAM
# ================================================================
#
# Main task implementation for live webcam detection.
# ================================================================

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect lab assets in current frame
    out, counts = detect_lab_assets(frame)

    # Calculate total number of lab assets in current frame
    total = sum(counts.values())

    # Display total count
    cv2.putText(
        out,
        f"Lab assets: {total}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Live Lab Asset Detection", out)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# NOTE:
# counts represents objects in the CURRENT frame.
# It does not count unique objects across an entire video.
# Unique counting would require object tracking.


# ================================================================
# Q2. IMPLEMENT YOLOv3, SSD300 AND RETINANET
# ================================================================
#
# All three are ONE-STAGE object detectors.
#
# YOLOv3:
# Original architecture uses Darknet-53 and 3 detection scales.
# Notebook uses yolov3u.pt, an updated Ultralytics variant.
#
# SSD300:
# VGG16 backbone, default boxes, 300x300 input.
#
# RetinaNet:
# ResNet50 backbone, FPN, Focal Loss.
#
# All models are pretrained.
# No training required for this task.
# ================================================================


# ================================================================
# Q2(a). LOAD ALL THREE PRETRAINED MODELS
# ================================================================

from torchvision.models.detection import (
    ssd300_vgg16,
    SSD300_VGG16_Weights,
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights
)

# Same confidence threshold for comparison
CONF = 0.4

# Select CPU or GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load YOLOv3u
yolov3 = YOLO("yolov3u.pt")

# Load pretrained SSD300
ssd_weights = SSD300_VGG16_Weights.DEFAULT

ssd = ssd300_vgg16(
    weights=ssd_weights
).to(DEVICE).eval()

# Load pretrained RetinaNet
retina_weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT

retinanet = retinanet_resnet50_fpn(
    weights=retina_weights
).to(DEVICE).eval()

# .to(DEVICE) moves model to CPU or GPU.
# .eval() sets evaluation behavior.
# weights=DEFAULT loads pretrained model weights.

print("All models loaded successfully")


# ================================================================
# Q2(b). YOLOv3 DETECTION FUNCTION
# ================================================================
#
# Every detector returns the same format:
# [(class_name, confidence, bounding_box), ...]
#
# Example:
# [("person", 0.95, [10, 20, 150, 300])]
# ================================================================

def detect_yolov3(img, conf=CONF):

    # YOLO accepts OpenCV BGR image directly
    # Internal preprocessing is handled by Ultralytics
    result = yolov3(
        img,
        conf=conf,
        device=DEVICE,
        verbose=False
    )[0]

    detections = []

    for b in result.boxes:

        # Class name
        name = yolov3.names[int(b.cls[0])]

        # Confidence score
        score = float(b.conf[0])

        # Convert bounding box tensor to Python list
        box = b.xyxy[0].tolist()

        # Store prediction
        detections.append((name, score, box))

    return detections


# ================================================================
# Q2(c). SSD AND RETINANET DETECTION FUNCTION
# ================================================================
#
# Both are Torchvision models.
# Therefore same detection function can be reused.
#
# Torchvision expects:
# RGB image tensor
# Shape: (C, H, W)
# Pixel values: 0 to 1
#
# @torch.no_grad() disables gradient calculation.
# Saves memory during inference.
# ================================================================

@torch.no_grad()
def detect_torchvision(model, categories, img, conf=CONF):

    # Convert OpenCV BGR image into RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert NumPy image into PyTorch tensor
    # HWC -> CHW
    # uint8 values 0-255 -> float values 0-1
    tensor = TF.to_tensor(rgb).to(DEVICE)

    # Model expects a list of image tensors
    # [0] selects prediction for first image
    out = model([tensor])[0]

    detections = []

    # Extract corresponding box, class ID and confidence
    for box, label, score in zip(
        out["boxes"],
        out["labels"],
        out["scores"]
    ):

        # Keep predictions above confidence threshold
        if score >= conf:

            # Convert class ID into class name
            name = categories[int(label)]

            # Convert confidence tensor to float
            score = float(score)

            # Convert bounding box tensor to list
            box = box.tolist()

            detections.append((name, score, box))

    return detections


# ================================================================
# Q2(d). RUN EACH MODEL INDIVIDUALLY
# ================================================================

img = cv2.imread("images/street.jpg")

# YOLOv3 detection
yolo_dets = detect_yolov3(img)

# SSD detection
ssd_dets = detect_torchvision(
    ssd,
    ssd_weights.meta["categories"],
    img
)

# RetinaNet detection
retina_dets = detect_torchvision(
    retinanet,
    retina_weights.meta["categories"],
    img
)

# meta["categories"] contains class names corresponding
# to the pretrained model's class IDs.

print("YOLO:", yolo_dets)
print("SSD:", ssd_dets)
print("RetinaNet:", retina_dets)


# ================================================================
# Q2(e). COMMON FUNCTION TO DRAW DETECTIONS
# ================================================================

def draw_detections(img, detections, color=(0, 255, 0)):

    # Preserve original image
    out = img.copy()

    # Every detection has name, score and box
    for name, score, box in detections:

        draw_label(
            out,
            box,
            f"{name} {score:.2f}",
            color
        )

    return out


# Draw results of all three models
yolo_out = draw_detections(img, yolo_dets, (0, 255, 0))

ssd_out = draw_detections(img, ssd_dets, (255, 0, 0))

retina_out = draw_detections(img, retina_dets, (0, 0, 255))

# Display all three results
outputs = [yolo_out, ssd_out, retina_out]

titles = ["YOLOv3", "SSD300", "RetinaNet"]

plt.figure(figsize=(15, 5))

for i in range(3):

    # 1 row, 3 columns, current subplot
    plt.subplot(1, 3, i + 1)

    plt.imshow(
        cv2.cvtColor(outputs[i], cv2.COLOR_BGR2RGB)
    )

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()


# ================================================================
# Q2(f). RUN ALL MODELS ON MULTIPLE TEST IMAGES
# ================================================================
#
# Same images and confidence threshold for all models.
#
# lambda = short anonymous function.
# Used so all detectors can be called as detect(img).
# ================================================================

DETECTORS = {

    "YOLOv3": detect_yolov3,

    "SSD300": lambda img, conf=CONF: detect_torchvision(
        ssd,
        ssd_weights.meta["categories"],
        img,
        conf
    ),

    "RetinaNet": lambda img, conf=CONF: detect_torchvision(
        retinanet,
        retina_weights.meta["categories"],
        img,
        conf
    )
}

# Same test images for every model
TEST_IMAGES = {
    "street": "images/street.jpg",
    "parking": "images/parking.jpg",
    "kite": "images/kite.jpg",
    "bus": "images/bus.jpg"
}

# Read all images
images = {}

for name, path in TEST_IMAGES.items():

    img = cv2.imread(path)

    if img is not None:
        images[name] = img

# Ensure at least one image was loaded
assert images, "No test images found"

# Different colors for each model
COLORS = {
    "YOLOv3": (0, 220, 255),
    "SSD300": (255, 160, 60),
    "RetinaNet": (120, 255, 120)
}

# Process each image
for img_name, img in images.items():

    plt.figure(figsize=(18, 6))

    # Run all three models on current image
    for i, (model_name, detect) in enumerate(
        DETECTORS.items(), start=1
    ):

        # Detect objects
        dets = detect(img)

        # Draw predictions
        out = draw_detections(
            img,
            dets,
            COLORS[model_name]
        )

        # Save output image
        cv2.imwrite(
            f"outputs/task2_{img_name}_{model_name}.jpg",
            out
        )

        # Display output
        plt.subplot(1, 3, i)

        plt.imshow(
            cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        )

        plt.title(f"{model_name}: {len(dets)} objects")
        plt.axis("off")

    plt.suptitle(img_name)
    plt.tight_layout()
    plt.show()


# ================================================================
# Q3. PERFORMANCE EVALUATION
# ================================================================
#
# Evaluate:
# 1. Number of model parameters
# 2. Estimated model size
# 3. Inference time
# 4. FPS
# 5. Average confidence
# 6. Number of detected objects
# 7. Number of small detected boxes
# 8. Average confidence per class
#
# Requires Q2 models, DETECTORS and images.
#
# IMPORTANT:
# Confidence is NOT detection accuracy.
# Actual accuracy requires ground-truth annotations.
# ================================================================


# ================================================================
# Q3(a). COUNT PARAMETERS AND ESTIMATE MODEL SIZE
# ================================================================

def count_params(model):

    # numel() returns number of elements in a tensor
    # Sum elements of all parameter tensors
    return sum(p.numel() for p in model.parameters())


# Example: count SSD parameters
params = count_params(ssd)

# Convert parameter count into millions
params_million = params / 1e6

# Each Float32 parameter occupies 4 bytes
# Divide by 1024^2 to convert bytes into MiB
# Notebook labels this value as MB.
size_mb = params * 4 / 1024**2

print("Parameters:", params_million, "Million")
print("Estimated parameter size:", size_mb, "MB")

# IMPORTANT:
# This estimates parameter storage assuming Float32.
# It is NOT exact saved file size or total runtime memory.


# ================================================================
# Q3(b). MEASURE INFERENCE TIME AND FPS
# ================================================================
#
# Inference time = time required to process one image.
#
# FPS = Frames Per Second
#
# FPS = 1 / time_in_seconds
# FPS = 1000 / time_in_milliseconds
#
# Lower inference time means higher FPS.
#
# Example:
# 40 ms per image = 1000 / 40 = 25 FPS
# ================================================================

def time_per_frame(detect, img, runs=3):

    # Store inference times
    times = []

    # Repeat inference multiple times
    for _ in range(runs):

        # GPU operations are asynchronous.
        # Synchronize before starting timer.
        if DEVICE == "cuda":
            torch.cuda.synchronize()

        # Start timer
        start = time.perf_counter()

        # Perform detection
        detect(img)

        # Wait until GPU processing finishes
        if DEVICE == "cuda":
            torch.cuda.synchronize()

        # Calculate elapsed time in milliseconds
        elapsed = (time.perf_counter() - start) * 1000

        times.append(elapsed)

    return times


# Select one test image
img = next(iter(images.values()))

# Warm-up run:
# First prediction can be slower due to initialization.
# Do not include warm-up in timing.
detect_yolov3(img)

# Measure 3 inference runs
times = time_per_frame(detect_yolov3, img, runs=3)

# Average inference time
avg_ms = np.mean(times)

# Calculate FPS
fps = 1000 / avg_ms

print("Inference time:", avg_ms, "ms")
print("FPS:", fps)

# NOTE:
# This measures the detector function, including preprocessing
# and extraction of predictions, not only neural network execution.


# ================================================================
# Q3(c). CALCULATE AVERAGE CONFIDENCE
# ================================================================

detections = detect_yolov3(img)

# Extract confidence scores
scores = []

for name, score, box in detections:

    scores.append(score)

# Avoid mean of empty list
avg_conf = np.mean(scores) if scores else 0

print("Average confidence:", avg_conf)

# Shorter equivalent:
avg_conf = np.mean(
    [score for name, score, box in detections]
) if detections else 0

# Higher confidence does not necessarily mean higher accuracy.


# ================================================================
# Q3(d). COUNT SMALL DETECTED OBJECTS
# ================================================================
#
# Bounding box area = width * height
#
# Width  = xmax - xmin
# Height = ymax - ymin
#
# Notebook considers a box small if area < 32*32.
# 32*32 = 1024 square pixels.
#
# This counts small predicted boxes, not correct detections.
# ================================================================

small = 0

for name, score, box in detections:

    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    area = width * height

    if area < 32 * 32:

        small += 1

print("Small detected boxes:", small)


# ================================================================
# Q3(e). COMPLETE PERFORMANCE EVALUATION OF ALL MODELS
# ================================================================
#
# MAIN Q3 IMPLEMENTATION
#
# Reuses Q2 detector functions and Q3 helper functions.
# Evaluates every model using same test images.
# ================================================================

# Access underlying PyTorch models for parameter counting
modules = {
    "YOLOv3": yolov3.model,
    "SSD300": ssd,
    "RetinaNet": retinanet
}

# Typical inference input sizes used in notebook
input_sizes = {
    "YOLOv3": "640",
    "SSD300": "300 x 300",
    "RetinaNet": "800 (short side)"
}

# Store results for each model
rows = []

# Iterate through all three detectors
for name, detect in DETECTORS.items():

    # Warm-up prediction (not counted)
    detect(next(iter(images.values())))

    all_times = []
    all_dets = []

    # Evaluate model on every test image
    for img in images.values():

        # Collect inference times
        all_times += time_per_frame(
            detect,
            img,
            runs=3
        )

        # Collect detections
        all_dets += detect(img)

    # Average inference time
    avg_ms = np.mean(all_times)

    # Count model parameters
    params = count_params(modules[name])

    # Count small detected boxes
    small = 0

    for _, _, (x1, y1, x2, y2) in all_dets:

        area = (x2 - x1) * (y2 - y1)

        if area < 32 * 32:
            small += 1

    # Calculate average confidence
    avg_conf = np.mean(
        [score for _, score, _ in all_dets]
    ) if all_dets else 0

    # Save results of current model
    rows.append({

        "Model": name,

        "Device": DEVICE.upper(),

        "Input size": input_sizes[name],

        "Params (M)": round(params / 1e6, 1),

        "Size (MB)": round(
            params * 4 / 1024**2, 1
        ),

        "Inference (ms/frame)": round(avg_ms, 1),

        "FPS": round(1000 / avg_ms, 2),

        "Objects detected": len(all_dets),

        "Avg confidence": round(avg_conf, 3),

        "Small objects (<32x32)": small
    })

# Convert list of dictionaries into table
summary = pd.DataFrame(rows)

# Use model names as row index
summary = summary.set_index("Model")

# Display performance comparison
print(summary)

# Save CSV for Q4
summary.to_csv("task3_results.csv")


# ================================================================
# Q3(f). AVERAGE CONFIDENCE FOR EACH OBJECT CLASS
# ================================================================
#
# Example:
# Compare average confidence of person, car, bicycle etc.
# across all three models.
# ================================================================

records = []

for model_name, detect in DETECTORS.items():

    for img in images.values():

        detections = detect(img)

        for cls_name, score, box in detections:

            # Save class and confidence information
            records.append({
                "Model": model_name,
                "Class": cls_name,
                "Confidence": score
            })

# Convert records into DataFrame
conf_df = pd.DataFrame(
    records,
    columns=["Model", "Class", "Confidence"]
)

# Group by object class and model name
# mean = average confidence
# count = number of detections
stats = conf_df.groupby(
    ["Class", "Model"]
)["Confidence"].agg(["mean", "count"])

print(stats)

# Optional: convert into readable comparison table
if not stats.empty:

    # Example cell: 0.85 (12)
    # 0.85 = mean confidence
    # 12 = number of detections
    per_class = stats.apply(
        lambda r: f"{r['mean']:.2f} ({int(r['count'])})",
        axis=1
    ).unstack("Model").fillna("-")

    print(per_class)

    # Save results
    per_class.to_csv("task3_confidence_per_class.csv")


# ================================================================
# Q3(g). PLOT PERFORMANCE COMPARISON GRAPHS
# ================================================================

# Create 4 subplots
fig, axes = plt.subplots(1, 4, figsize=(20, 4))

# Columns and graph titles
charts = [

    ("FPS", "Inference Speed"),

    ("Size (MB)", "Model Size"),

    ("Avg confidence", "Average Confidence"),

    ("Small objects (<32x32)", "Small Objects Detected")
]

# Plot each performance metric
for ax, (column, title) in zip(axes, charts):

    # x-axis = model names
    # y-axis = performance values
    ax.bar(summary.index, summary[column])

    ax.set_title(title)

    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save comparison graphs
plt.savefig("task3_charts.png", dpi=150)

plt.show()


# ================================================================
# Q4. COMPARE MODELS AND IDENTIFY BEST MODEL
# ================================================================
#
# No new model implementation required.
# Analyze results generated in Q3.
#
# idxmax() = name/index of maximum value
# idxmin() = name/index of minimum value
#
# max() = maximum numerical value
# min() = minimum numerical value
# ================================================================

import pandas as pd

# Load previously saved results
summary = pd.read_csv(
    "task3_results.csv",
    index_col="Model"
)

print(summary)

# Highest FPS = fastest measured detector
fastest = summary["FPS"].idxmax()

# Lowest inference time
lowest_time = summary["Inference (ms/frame)"].idxmin()

# Most small predicted boxes
most_small = summary["Small objects (<32x32)"].idxmax()

# Smallest estimated parameter size
smallest = summary["Size (MB)"].idxmin()

# Highest average confidence
highest_conf = summary["Avg confidence"].idxmax()

print("Fastest model:", fastest)
print("Lowest inference time:", lowest_time)
print("Most small boxes:", most_small)
print("Smallest model:", smallest)
print("Highest confidence:", highest_conf)

# Print model name and corresponding value
print(
    "Fastest:",
    fastest,
    summary["FPS"].max(),
    "FPS"
)

print(
    "Smallest:",
    smallest,
    summary["Size (MB)"].min(),
    "MB"
)


# ================================================================
# Q4 - RECORDED NOTEBOOK RESULTS (THEORY / SCENARIO MCQs)
# ================================================================
#
# Metric              YOLOv3u     SSD300      RetinaNet
# ----------------------------------------------------
# Parameters (M)      103.7       35.6        34.0
# Size (MB)           395.7       136.0       129.8
# Inference (ms)      2472.6      865.3       5211.2
# FPS                 0.40        1.16        0.19
# Objects detected    49          22          75
# Avg confidence      0.727       0.756       0.624
# Small boxes         22          6           45
#
# SCENARIO 1: Real-time object detection
#
# General answer:
# YOLO is designed for fast, real-time detection.
#
# According to notebook CPU experiment:
# SSD300 was fastest among tested models.
# None achieved conventional real-time video speed.
#
# SCENARIO 2: Small object detection
#
# RetinaNet is a suitable choice because FPN combines
# features at different resolutions.
#
# Focal Loss helps with difficult training examples.
# YOLOv3 also predicts objects at 3 scales.
#
# RetinaNet produced most small boxes in experiment.
# This alone does not prove highest small-object accuracy.
#
# SCENARIO 3: CPU-only or resource-limited system
#
# SSD300 was most practical among tested models
# because of smaller input and lower inference time.
#
# Lightweight YOLO models are also suitable alternatives.
#
# SCENARIO 4: Smallest estimated parameter size
#
# RetinaNet in recorded experiment.
#
# IMPORTANT:
# Smallest model is NOT necessarily fastest.
# Results depend on hardware, model version, input size,
# preprocessing and confidence threshold.
# ================================================================


# ================================================================
# Q5. HUMAN POSE ESTIMATION USING YOLOv8 POSE
# ================================================================
#
# Notebook uses YOLOv8n-pose instead of MediaPipe.
#
# Object detection:
# Detects objects and bounding boxes.
#
# Pose estimation:
# Detects body joints and their coordinates.
#
# YOLOv8 Pose = 17 COCO keypoints per person.
# MediaPipe Pose = 33 landmarks.
#
# Output:
# result.keypoints.xy   -> pixel coordinates
# result.keypoints.xyn  -> normalized coordinates
# result.keypoints.conf -> confidence of each keypoint
# ================================================================

pose_model = YOLO("yolov8n-pose.pt")


# ================================================================
# Q5(a). SHORTEST REAL-TIME POSE ESTIMATION
# ================================================================
#
# Use this when question asks for skeleton detection
# and displaying landmark coordinates.
#
# result.plot() automatically draws pose predictions.
# ================================================================

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect human pose
    result = pose_model(
        frame,
        conf=0.4,
        verbose=False
    )[0]

    # Automatically draw keypoints and skeleton
    out = result.plot()

    # Print detected landmark coordinates
    if result.keypoints is not None:

        print(result.keypoints.xy)

    # Display live pose estimation
    cv2.imshow("Real-Time Pose Estimation", out)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


# ================================================================
# Q5(b). MANUAL SKELETON DRAWING
# ================================================================
#
# Use this when examiner specifically asks to:
# - Extract keypoints
# - Draw individual joints
# - Connect joints manually
# - Filter unreliable joints
#
# COCO KEYPOINT INDICES:
#
# 0  = Nose
# 1  = Left eye
# 2  = Right eye
# 3  = Left ear
# 4  = Right ear
# 5  = Left shoulder
# 6  = Right shoulder
# 7  = Left elbow
# 8  = Right elbow
# 9  = Left wrist
# 10 = Right wrist
# 11 = Left hip
# 12 = Right hip
# 13 = Left knee
# 14 = Right knee
# 15 = Left ankle
# 16 = Right ankle
#
# Left/right refer to the person's own left/right.
# ================================================================

KEYPOINTS = [

    "nose",

    "left_eye", "right_eye",

    "left_ear", "right_ear",

    "left_shoulder", "right_shoulder",

    "left_elbow", "right_elbow",

    "left_wrist", "right_wrist",

    "left_hip", "right_hip",

    "left_knee", "right_knee",

    "left_ankle", "right_ankle"
]

# Each pair specifies two joints to connect with a line
SKELETON = [

    (5, 6),                  # Shoulders

    (5, 7), (7, 9),          # Left arm

    (6, 8), (8, 10),         # Right arm

    (5, 11), (6, 12),        # Torso

    (11, 12),                # Hips

    (11, 13), (13, 15),      # Left leg

    (12, 14), (14, 16),      # Right leg

    (0, 1), (0, 2),          # Nose to eyes

    (1, 3), (2, 4)           # Eyes to ears
]


# ================================================================
# Q5(c). JOINT ANGLE CALCULATION
# ================================================================
#
# Optional part of task.
#
# To calculate elbow angle:
#
# A = Shoulder
# B = Elbow
# C = Wrist
#
# Angle is always calculated at middle point B.
#
# BA = A - B
# BC = C - B
#
# cos(theta) = dot(BA, BC) / (norm(BA) * norm(BC))
#
# theta = arccos(cos(theta))
#
# Convert radians into degrees.
# ================================================================

def joint_angle(a, b, c):

    # Create two vectors starting from middle joint
    ba = a - b
    bc = c - b

    # Calculate product of vector magnitudes
    denominator = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    # Angle is undefined if either vector has zero length
    if denominator < 1e-6:
        return np.nan

    # Calculate cosine of angle
    cos_angle = np.dot(ba, bc) / denominator

    # Floating-point errors can produce invalid cosine values.
    # Restrict cosine to valid range [-1, 1].
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    # arccos returns angle in radians
    angle = np.arccos(cos_angle)

    # Convert radians to degrees
    return np.degrees(angle)


# Example: calculate 90-degree angle
a = np.array([0.0, 1.0])
b = np.array([0.0, 0.0])
c = np.array([1.0, 0.0])

print(joint_angle(a, b, c))  # 90 degrees


# Joint triplets used for calculating angles
# Middle index is the joint where angle is measured
ANGLES = {

    "L elbow": (5, 7, 9),     # Shoulder, elbow, wrist

    "R elbow": (6, 8, 10),

    "L knee": (11, 13, 15),   # Hip, knee, ankle

    "R knee": (12, 14, 16)
}


# ================================================================
# Q5 - COMPLETE MANUAL POSE ESTIMATION FUNCTION
# ================================================================
#
# Combines:
# 1. Pose detection
# 2. Keypoint confidence filtering
# 3. Manual skeleton drawing
# 4. Joint angle calculation
# 5. Extracting coordinates of every person
#
# kp_conf = minimum keypoint confidence
# imgsz = model inference image size
# ================================================================

def estimate_pose(frame, kp_conf=0.5, imgsz=640):

    # Preserve original frame
    out = frame.copy()

    # Perform pose estimation
    result = pose_model(
        frame,
        conf=0.4,       # Person detection confidence
        imgsz=imgsz,
        verbose=False
    )[0]

    # Store detected people information
    people = []

    # If nobody detected, return original image
    if result.keypoints is None or len(result.boxes) == 0:

        return out, people

    # Extract keypoint pixel coordinates
    # Shape: (N, 17, 2)
    # N = number of detected people
    all_xy = result.keypoints.xy.cpu().numpy()

    # Extract keypoint confidence
    # Shape: (N, 17)
    all_conf = result.keypoints.conf.cpu().numpy()

    # Extract person bounding boxes
    # Shape: (N, 4)
    boxes = result.boxes.xyxy.cpu().numpy()

    # Process each detected person
    for xy, kc, box in zip(all_xy, all_conf, boxes):

        # Boolean array indicating reliable keypoints
        visible = kc > kp_conf

        # --------------------------------------------------------
        # STEP 1: DRAW SKELETON CONNECTIONS
        # --------------------------------------------------------

        for i, j in SKELETON:

            # Draw connection only if both joints are reliable
            if visible[i] and visible[j]:

                # Convert joint coordinates into integer tuples
                p1 = tuple(map(int, xy[i]))
                p2 = tuple(map(int, xy[j]))

                # Draw line connecting two joints
                cv2.line(
                    out,
                    p1,
                    p2,
                    (255, 200, 0),
                    2,
                    cv2.LINE_AA
                )

        # --------------------------------------------------------
        # STEP 2: DRAW INDIVIDUAL KEYPOINTS
        # --------------------------------------------------------

        for k in range(17):

            if visible[k]:

                # Parameters:
                # image, center, radius, color, thickness
                # thickness=-1 means filled circle
                cv2.circle(
                    out,
                    tuple(map(int, xy[k])),
                    4,
                    (0, 0, 255),
                    -1
                )

        # --------------------------------------------------------
        # STEP 3: CALCULATE AND DISPLAY JOINT ANGLES
        # --------------------------------------------------------

        angles = {}

        for name, (a, b, c) in ANGLES.items():

            # All 3 required joints must be reliable
            if visible[a] and visible[b] and visible[c]:

                # Calculate angle at middle joint
                angle = joint_angle(
                    xy[a],
                    xy[b],
                    xy[c]
                )

                if np.isfinite(angle):

                    angles[name] = angle

                    # Coordinates of middle joint
                    bx, by = map(int, xy[b])

                    # Display angle near joint
                    cv2.putText(
                        out,
                        f"{angle:.0f}",
                        (bx + 6, by - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

        # --------------------------------------------------------
        # STEP 4: SAVE CURRENT PERSON INFORMATION
        # --------------------------------------------------------

        # Calculate bounding box area
        area = (
            (box[2] - box[0]) *
            (box[3] - box[1])
        )

        people.append({

            "xy": xy,

            "visible": visible,

            "angles": angles,

            "area": area
        })

    # Sort people by bounding box area (largest first)
    # Used to select main person.
    # Largest box does not guarantee closest person.
    people.sort(
        key=lambda p: p["area"],
        reverse=True
    )

    return out, people


# ================================================================
# Q5 - APPLY POSE ESTIMATION TO STATIC IMAGES
# ================================================================

POSE_IMAGES = [
    "images/soccer.jpg",
    "images/bus.jpg"
]

results = {}

for path in POSE_IMAGES:

    img = cv2.imread(path)

    if img is None:
        continue

    # Estimate pose
    out, people = estimate_pose(img)

    # Extract filename
    name = os.path.basename(path)

    # Save people information
    results[name] = people

    # Save output image
    cv2.imwrite(f"outputs/task5_{name}", out)

    # Display output
    show_image(out, f"{name}: {len(people)} people")

    # Print angles of every person
    for i, person in enumerate(people, start=1):

        print("Person:", i)
        print("Angles:", person["angles"])


# ================================================================
# Q5(d). EXTRACT AND SAVE LANDMARK COORDINATES
# ================================================================
#
# xy[:, 0] = x coordinates of all 17 joints
# xy[:, 1] = y coordinates of all 17 joints
# ================================================================

# Select main person from soccer image
if results.get("soccer.jpg"):

    p = results["soccer.jpg"][0]

    # Create landmark coordinates table
    coords = pd.DataFrame({

        "keypoint": KEYPOINTS,

        "x": p["xy"][:, 0].round(1),

        "y": p["xy"][:, 1].round(1),

        "visible": p["visible"]
    })

    print(coords)

    # Save landmark coordinates
    coords.to_csv(
        "outputs/pose_coordinates.csv",
        index=False
    )


# ================================================================
# Q5 - COMPLETE REAL-TIME WEBCAM IMPLEMENTATION
# ================================================================
#
# Uses manual estimate_pose() function defined above.
#
# Displays:
# - Skeleton
# - Keypoints
# - Joint angles
# - FPS
# - Number of detected people
# - Selected landmark coordinates
# ================================================================

cap = cv2.VideoCapture(0)

# Initialize previous frame time
prev_time = time.perf_counter()

# Selected keypoints:
# Nose, left/right shoulder, left/right wrist
SHOW_POINTS = [0, 5, 6, 9, 10]

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect and draw pose
    out, people = estimate_pose(frame)

    # Calculate live processing FPS
    now = time.perf_counter()

    fps = 1 / max(now - prev_time, 1e-6)

    prev_time = now

    # Display FPS and number of people
    cv2.putText(
        out,
        f"FPS: {fps:.1f} | People: {len(people)}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # Display coordinates of main detected person
    if people:

        p = people[0]

        y_pos = 50

        for k in SHOW_POINTS:

            # Check keypoint confidence
            if p["visible"][k]:

                x, y = p["xy"][k]

                text = f"{KEYPOINTS[k]}: ({x:.0f}, {y:.0f})"

            else:

                text = f"{KEYPOINTS[k]}: Not visible"

            cv2.putText(
                out,
                text,
                (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

            # Move next text line downward
            y_pos += 20

    cv2.imshow("Live Pose Estimation", out)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


# ================================================================
# Q5(e). PROCESS RECORDED VIDEO AND SAVE OUTPUT
# ================================================================
#
# Notebook uses recorded pedestrians.mp4.
#
# VideoCapture = reads video frames
# VideoWriter  = writes processed frames to output video
#
# VideoWriter parameters:
# filename, codec, FPS, frame size
#
# Frame size must be (width, height).
# ================================================================

cap = cv2.VideoCapture("images/pedestrians.mp4")

# Check video successfully opened
assert cap.isOpened(), "Could not open video"

# Get original video's playback FPS
fps_video = cap.get(cv2.CAP_PROP_FPS)

# Fallback if source FPS is unavailable
if fps_video <= 0:
    fps_video = 30.0

# Get original video dimensions
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create MP4 video writer
writer = cv2.VideoWriter(

    "outputs/task5_pose_video.mp4",

    # MP4 video codec
    cv2.VideoWriter_fourcc(*"mp4v"),

    fps_video,

    (w, h)
)

# Store landmark information across frames
log = []

# Store selected processed frames
snapshots = []

# Store processing FPS values
fps_list = []

frame_no = 0

prev_time = time.perf_counter()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_no += 1

    # Larger inference size helps with small people
    # but may increase inference time.
    out, people = estimate_pose(
        frame,
        imgsz=960
    )

    # Calculate processing FPS
    now = time.perf_counter()

    fps = 1 / max(now - prev_time, 1e-6)

    prev_time = now

    fps_list.append(fps)

    # Display frame number, FPS and number of people
    cv2.putText(
        out,
        f"Frame {frame_no} | FPS {fps:.1f} | People {len(people)}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2
    )

    # Store frame information
    row = {
        "frame": frame_no,
        "people": len(people)
    }

    # Extract selected coordinates from main person
    if people:

        p = people[0]

        y_pos = 50

        for k in SHOW_POINTS:

            name = KEYPOINTS[k]

            if p["visible"][k]:

                x, y = p["xy"][k]

                # Save coordinates
                row[f"{name}_x"] = round(float(x), 1)
                row[f"{name}_y"] = round(float(y), 1)

                text = f"{name}: ({x:.0f}, {y:.0f})"

            else:

                # Missing or unreliable coordinates
                row[f"{name}_x"] = None
                row[f"{name}_y"] = None

                text = f"{name}: -"

            # Display coordinates on output video
            cv2.putText(
                out,
                text,
                (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

            y_pos += 20

    # Add current frame's information to log
    log.append(row)

    # Write processed frame into output video
    writer.write(out)

    # Save selected frames for later visualization
    if frame_no in (1, 80, 160, 240):

        snapshots.append(out.copy())

# Release video reader and writer
cap.release()
writer.release()

print("Total processed frames:", frame_no)

# Ignore first frame's FPS if enough frames are available
if len(fps_list) > 1:

    print("Average FPS:", np.mean(fps_list[1:]))

# Save landmark coordinates across frames
coords = pd.DataFrame(log)

coords.to_csv(
    "outputs/task5_pose_coordinates.csv",
    index=False
)

print("Video and landmark coordinates saved")


# ================================================================
# Q5(f). DISPLAY SAVED VIDEO SNAPSHOTS
# ================================================================

if snapshots:

    plt.figure(figsize=(12, 10))

    for i, snap in enumerate(snapshots, start=1):

        plt.subplot(2, 2, i)

        plt.imshow(
            cv2.cvtColor(snap, cv2.COLOR_BGR2RGB)
        )

        plt.title(f"Snapshot {i}")

        plt.axis("off")

    plt.tight_layout()
    plt.show()


# ################################################################
#         PART C: IMPORTANT FACTS, FORMULAS AND MCQ TRAPS
# ################################################################


# ================================================================
# 1. YOLO VERSIONS - QUICK FACTUAL REVISION
# ================================================================
#
# YOLOv1  (2016): Original single-stage grid-based detector.
# YOLOv2  (2017): Anchor boxes, Darknet-19, batch normalization.
# YOLOv3  (2018): Darknet-53, detection at 3 scales.
# YOLOv4  (2020): CSPDarknet53, Mosaic augmentation.
# YOLOv5  (2020): PyTorch, easy deployment.
# YOLOv6  (2022): EfficientRep, industrial applications.
# YOLOv7  (2022): E-ELAN, improved speed and accuracy.
# YOLOv8  (2023): Anchor-free, decoupled head, multiple tasks.
# YOLOv9  (2024): GELAN and PGI.
# YOLOv10 (2024): NMS-free end-to-end detection.
# YOLO11  (2024): Improved feature extraction and efficiency.
#
# YOLO = You Only Look Once
# SSD = Single Shot MultiBox Detector
# FPN = Feature Pyramid Network
# NMS = Non-Maximum Suppression
# ================================================================


# ================================================================
# 2. OBJECT DETECTOR COMPARISON
# ================================================================
#
# YOLO:
# One-stage, direct prediction, real-time detection.
#
# SSD:
# One-stage, default boxes, multiple feature maps.
#
# RetinaNet:
# One-stage, ResNet, FPN, Focal Loss.
#
# R-CNN / Fast R-CNN / Faster R-CNN:
# Two-stage detectors.
#
# Focal Loss:
# Downweights easy examples to focus on difficult examples.
#
# FPN:
# Combines features at different resolutions.
#
# NMS:
# Removes redundant overlapping bounding boxes.
#
# Confidence threshold:
# Increasing threshold generally produces fewer detections.
# Decreasing threshold generally produces more detections,
# but may increase false positives.
# ================================================================


# ================================================================
# 3. ZERO-SHOT VS ONE-SHOT VS FEW-SHOT
# ================================================================
#
# Zero-shot:
# 0 examples of new class.
# Uses semantic information, attributes or text embeddings.
#
# One-shot:
# 1 example per new class.
# Often uses Siamese Networks and metric learning.
#
# Few-shot:
# Few examples per new class.
# Often uses Prototypical Networks or MAML.
#
# Siamese Network:
# Two inputs, shared weights, compares embeddings.
#
# Contrastive Loss (manual convention):
# label 0 = similar
# label 1 = dissimilar
#
# Prototype:
# Mean embedding of samples belonging to a class.
#
# Cosine similarity:
# Higher similarity is better -> argmax()
#
# Euclidean distance:
# Lower distance is better -> argmin()
# ================================================================


# ================================================================
# 4. IMPORTANT FORMULAS
# ================================================================
#
# FPS = 1 / time_in_seconds
#
# FPS = 1000 / time_in_milliseconds
#
# Inference time (ms) = 1000 / FPS
#
# Parameters in millions = parameter_count / 1e6
#
# Estimated Float32 parameter size (MiB):
# parameter_count * 4 / 1024**2
#
# Bounding box width = xmax - xmin
#
# Bounding box height = ymax - ymin
#
# Bounding box area = width * height
#
# Average confidence = sum(confidences) / number_of_detections
#
# Contrastive loss:
# (1-y)*D^2 + y*max(0, margin-D)^2
#
# Prototype:
# Mean of class embeddings
#
# Joint angle:
# theta = arccos(dot(BA, BC) / (norm(BA)*norm(BC)))
# ================================================================


# ================================================================
# 5. IMPORTANT FUNCTIONS - QUICK CODING REVISION
# ================================================================
#
# YOLO("yolov8n.pt")
# Loads pretrained object detection model.
#
# YOLO("yolov3u.pt")
# Loads updated Ultralytics YOLOv3 variant.
#
# YOLO("yolov8n-pose.pt")
# Loads pretrained pose estimation model.
#
# model(img, conf=0.4)
# Runs prediction with confidence threshold 0.4.
#
# model.names
# Maps class IDs to class names.
#
# result.boxes
# All detected bounding boxes.
#
# box.xyxy[0]
# Bounding box pixel coordinates.
#
# box.cls[0]
# Numeric class ID.
#
# box.conf[0]
# Detection confidence.
#
# result.plot()
# Automatically draws predictions.
#
# model.eval()
# Sets evaluation behavior.
#
# torch.no_grad()
# Disables gradient calculation.
#
# TF.to_tensor()
# Converts uint8 HWC image to float CHW tensor in [0,1].
#
# p.numel()
# Number of elements in parameter tensor.
#
# time.perf_counter()
# Measures elapsed time precisely.
#
# torch.cuda.synchronize()
# Waits for GPU operations to complete.
#
# torch.unique()
# Returns unique class labels.
#
# torch.stack()
# Combines tensors along a new dimension.
#
# F.pairwise_distance()
# Calculates distances between paired embeddings.
#
# F.cosine_similarity()
# Calculates cosine similarity.
#
# torch.cdist()
# Calculates pairwise distances between sets of vectors.
#
# np.dot()
# Dot product.
#
# np.linalg.norm()
# Vector magnitude.
#
# np.clip()
# Restricts values to specified range.
#
# np.arccos()
# Inverse cosine in radians.
#
# np.degrees()
# Converts radians to degrees.
#
# result.keypoints.xy
# Pose keypoint pixel coordinates.
#
# result.keypoints.xyn
# Normalized pose keypoint coordinates.
#
# result.keypoints.conf
# Confidence of individual keypoints.
#
# cv2.rectangle()
# Draw bounding box.
#
# cv2.putText()
# Draw class label, confidence or angle.
#
# cv2.line()
# Connect skeleton joints.
#
# cv2.circle()
# Draw individual keypoint.
#
# cv2.VideoCapture(0)
# Open webcam.
#
# cap.read()
# Read next frame.
#
# cv2.VideoWriter()
# Create output video.
#
# writer.write()
# Save processed frame.
#
# cv2.waitKey(1)
# Wait briefly for keyboard input.
#
# cv2.waitKey(0)
# Wait indefinitely for key press.
#
# cap.release()
# Release webcam/video reader.
#
# writer.release()
# Finalize output video.
#
# cv2.destroyAllWindows()
# Close OpenCV windows.
#
# DataFrame.groupby()
# Group records by selected columns.
#
# DataFrame.to_csv()
# Save table as CSV file.
#
# idxmax()
# Index/name corresponding to maximum value.
#
# idxmin()
# Index/name corresponding to minimum value.
# ================================================================


# ================================================================
# 6. IMPORTANT ARRAY AND TENSOR SHAPES
# ================================================================
#
# OpenCV color image:
# (H, W, 3), BGR
#
# Matplotlib color image:
# (H, W, 3), RGB
#
# Torchvision image tensor:
# (3, H, W), RGB, float values 0-1
#
# TensorFlow SSD input:
# (1, H, W, 3)
#
# YOLO bounding boxes:
# (N, 4)
#
# YOLO class IDs:
# (N,)
#
# YOLO confidence scores:
# (N,)
#
# YOLO pose coordinates:
# (N, 17, 2)
#
# YOLO pose confidence:
# (N, 17)
#
# Siamese input:
# (B, 3, 32, 32)
#
# Siamese final CNN output:
# (B, 32, 6, 6)
#
# Siamese flattened features:
# (B, 1152)
#
# Siamese embeddings:
# (B, 64)
#
# Prototypes:
# (C, D)
#
# N = number of detections/people
# B = batch size
# C = number of classes
# D = embedding dimension
# ================================================================


# ================================================================
# 7. MOST IMPORTANT EXAM TRAPS
# ================================================================
#
# 1. OpenCV uses BGR, not RGB.
#
# 2. YOLO accepts OpenCV images directly.
#    Torchvision requires RGB float tensors.
#
# 3. Confidence is NOT accuracy.
#
# 4. More detections do not necessarily mean better accuracy.
#
# 5. More small predicted boxes do not prove better small-object
#    detection accuracy.
#
# 6. Smallest model is not necessarily fastest.
#
# 7. model.eval() does NOT disable gradients by itself.
#    Use torch.no_grad() during inference.
#
# 8. Standard YOLO class filtering is NOT zero-shot learning.
#
# 9. Siamese Network branches share weights.
#
# 10. Manual contrastive loss uses:
#     0 = similar, 1 = dissimilar.
#
# 11. Cosine similarity uses argmax().
#     Euclidean distance uses argmin().
#
# 12. MediaPipe has 33 landmarks.
#     YOLOv8 Pose has 17 keypoints.
#
# 13. Person confidence and keypoint confidence are different.
#
# 14. Joint angle is measured at middle point.
#
# 15. Use np.clip() before np.arccos().
#
# 16. Larger inference size may help small-object detection,
#     but can increase computation time.
#
# 17. Use GPU synchronization for accurate GPU timing.
#
# 18. Exclude warm-up inference from performance measurements.
#
# 19. VideoWriter frame size is (width, height).
#
# 20. Do not use waitKey(0) inside real-time video loops.
#
# 21. Always release camera and video writer after processing.
#
# 22. Float32 parameters occupy 4 bytes each.
#
# 23. Model parameter size is not total runtime memory.
#
# 24. FPS measured by inference timing and actual video playback
#     FPS are different concepts.
#
# 25. YOLO xyxy coordinates are:
#     [xmin, ymin, xmax, ymax]
#
# 26. TensorFlow SSD detection boxes commonly use:
#     [ymin, xmin, ymax, xmax] normalized coordinates.
#
# 27. Landmark indices differ between MediaPipe and YOLO Pose.
#
# 28. YOLOv3u is an updated variant, not original YOLOv3.
#
# ================================================================
# END OF COMPUTER VISION LAB 09 CHEAT SHEET
# ================================================================
# ----------------------------------------------- END LAB 9 -------------------------------------------------------------------------
