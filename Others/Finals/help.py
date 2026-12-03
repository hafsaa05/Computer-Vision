# ----------------------------------------------- LAB 3 -------------------------------------------------------------------------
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
