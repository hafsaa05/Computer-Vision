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
