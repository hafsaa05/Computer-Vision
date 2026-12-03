[Computer Vision Theory Notes — Labs 2 to 9.md](https://github.com/user-attachments/files/35738517/Computer.Vision.Theory.Notes.Labs.2.to.9.md)
# Computer Vision Theory Notes — Labs 2 to 9

Short exam notes for Labs 2–9: the key idea of every topic in simple English, plus the code used in the manuals and in the lab tasks. Lab 2 has no manual, so it is written from standard theory (log, gamma, piecewise, histogram).

All code assumes this setup:

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

img  = cv2.imread("image.jpg")              # OpenCV reads BGR
rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Matplotlib needs RGB
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape
```

## Lab 2 — Photometric (point) transformations

A **point transformation** changes each pixel's brightness using only that pixel's own value: s = T(r), where r = input value and s = output value (0–255). Pixel positions do not move (that is geometric transformation).

**Why:** to fix dark, bright or low-contrast images and make hidden details visible (X-rays, night photos).

### 1. Image negative

s = 255 − r. Dark becomes bright. Useful for seeing white/grey detail in dark areas (mammograms).

```python
neg = 255 - gray
```

### 2. Log transformation

```latex
s = c \cdot \log(1 + r), \quad c = \frac{255}{\log(1 + r_{max})}
```

- **Expands dark values, compresses bright values.**
- The +1 avoids log(0).
- Use: dark images, Fourier spectrum display (huge range of values).
- **Inverse log** does the opposite (expands bright values).

```python
c = 255 / np.log1p(np.max(gray))
log_img = np.uint8(np.clip(c * np.log1p(gray.astype(np.float32)), 0, 255))
```

### 3. Power-law (gamma) transformation

```latex
s = c \cdot r^{\gamma} \quad (r \text{ scaled to } 0\text{–}1)
```

| γ value | Effect | Use |
| --- | --- | --- |
| γ < 1 (e.g. 0.4, 0.6) | brightens, shows dark detail | dark images, soft tissue in X-ray |
| γ = 1 | no change | — |
| γ > 1 (e.g. 1.5, 2.2) | darkens, shows bright detail | washed-out / too-bright images |

**Gamma correction:** monitors display brightness ≈ r^2.2, so images are stored with γ ≈ 1/2.2 to look correct.

```python
gamma = 0.6
power = np.uint8(255 * (gray / 255.0) ** gamma)

# fast version with a lookup table (LUT)
table = np.array([255 * (i / 255) ** gamma for i in range(256)], np.uint8)
power_fast = cv2.LUT(gray, table)
```

### 4. Piecewise-linear transformations

The curve is made of straight-line pieces, so we control each brightness range separately.

- **Contrast stretching:** map the darkest value r\_min → 0 and the brightest r\_max → 255. Low-contrast image uses the full range.
- **Thresholding:** the extreme case — below T → 0, above T → 255.
- **Intensity (gray-level) slicing:** highlight one range (e.g. 100–150) and either make the rest dark or keep it unchanged.
- **Bit-plane slicing:** split an 8-bit image into 8 binary images; the top bits hold most of the visual information (used in compression).

```python
# contrast stretching
stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

# piecewise curve through points (r1,s1), (r2,s2)
r = np.arange(256)
curve = np.interp(r, [0, 70, 180, 255], [0, 30, 230, 255]).astype(np.uint8)
piece = cv2.LUT(gray, curve)

# intensity slicing: highlight 100–150
sliced = np.where((gray >= 100) & (gray <= 150), 255, gray).astype(np.uint8)

# bit-plane 7 (most significant bit)
bit7 = ((gray >> 7) & 1) * 255
```

### 5. Histogram processing

A **histogram** counts how many pixels have each value 0–255.

- Dark image → bars on the left; bright → right; low contrast → narrow bunch in the middle; good contrast → spread out.
- **Histogram equalization:** spreads values over 0–255 using the cumulative distribution (CDF): s\_k = 255 × CDF(r\_k). Automatic, no parameters.
- **CLAHE (Contrast Limited Adaptive HE):** equalizes small tiles separately and clips the histogram so noise is not boosted. Better for uneven images.
- **Histogram matching (specification):** make an image's histogram look like a chosen target histogram.

```python
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
plt.plot(hist); plt.show()

eq = cv2.equalizeHist(gray)                          # global equalization
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
eq_local = clahe.apply(gray)                         # CLAHE
```

### Lab 2 tasks (medical images)

```python
# X-ray: equalize -> false-color heatmap -> keep densest tissue
eq = cv2.equalizeHist(xray)
heat = cv2.applyColorMap(eq, cv2.COLORMAP_JET)
_, dense = cv2.threshold(eq, 200, 255, cv2.THRESH_BINARY)

# gray-world color balance: make B, G, R means equal
m = heat.astype(np.float32).mean(axis=(0, 1))
balanced = np.clip(heat * (m.mean() / m), 0, 255).astype(np.uint8)

# CT + MRI fusion (same size), CT weighted more for sharp edges
fused = cv2.addWeighted(ct_color, 0.65, mri_color, 0.35, 0)

# video: same steps on every frame
cap = cv2.VideoCapture("echo.mp4")
while True:
    ok, frame = cap.read()
    if not ok: break
    g = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cv2.imshow("Enhanced", g)
    if cv2.waitKey(25) & 0xFF == ord('q'): break
cap.release(); cv2.destroyAllWindows()
```

| Problem | Use |
| --- | --- |
| Very dark image | log or gamma < 1 |
| Too bright / washed out | gamma > 1 |
| Low contrast, narrow histogram | contrast stretching or equalization |
| Uneven lighting, local detail | CLAHE |
| Highlight one brightness range | intensity slicing |

## Lab 3 — Geometric transformation

A **geometric transformation** changes **where** a pixel is (position, orientation, scale, shape), not **what** it looks like: I(x, y) → I(x', y').

- **Geometric** = changes location (rotation, scaling, shear, translation, perspective).
- **Photometric** = changes the value (brightness, contrast, gamma, color) — Lab 2.

### Image coordinate system

- Origin (0, 0) is the **top-left** corner. **x → right, y → down.**
- A 640×480 image goes from (0, 0) to (639, 479).
- NumPy indexing is `image[y, x]` (row first), but a point is written (x, y).

### 2D vs 3D transformation

|  | 2D | 3D |
| --- | --- | --- |
| Works on | (x, y): photos, documents, flat objects | (x, y, z): 3D world, robotics, graphics |
| Matrix | 2×3 (affine) or 3×3 (homogeneous) | 4×4 (homogeneous) |
| OpenCV | `warpAffine` (2×3), `warpPerspective` (3×3) | — |

### Reading a 2×2 matrix \[\[a, b\], \[c, d\]\]

Read it by **columns**: column 1 (a, c) = where the x-axis (1, 0) lands; column 2 (b, d) = where the y-axis (0, 1) lands. Every other point follows.

| Value | Controls |
| --- | --- |
| a | horizontal scaling (negative = flip horizontally) |
| b | horizontal shear |
| c | vertical shear |
| d | vertical scaling (negative = flip vertically) |

Pure rotation needs all four values (cos and sin) so the axes stay at 90°.

### Hierarchy of 2D transformations

- **Linear** (2×2, p' = Ap): scaling, rotation, reflection, shear. x' = ax + by, y' = cx + dy. **Origin never moves** (A·0 = 0), so it **cannot translate**.
- **Affine** (p' = Ap + b): linear + translation. Keeps **collinearity** (points on a line stay on a line), **parallelism**, and **ratios of distances** on a line. Angles and lengths can change. 6 unknowns → **3 point pairs**.
  - **Rigid** = rotation + translation (size and shape kept).
  - **Similarity** = rigid + uniform scaling (shape kept).
- **Projective / homography** (3×3 H): parallel lines can **converge** (perspective). 8 unknowns → **4 point pairs**.

| Linear matrix | Effect |
| --- | --- |
| \[\[sx, 0\], \[0, sy\]\] | scaling |
| \[\[cosθ, −sinθ\], \[sinθ, cosθ\]\] | rotation |
| \[\[1, 0\], \[0, −1\]\] | reflection across x-axis |
| \[\[1, k\], \[0, 1\]\] | horizontal shear: x' = x + ky |

### Homogeneous coordinates

Add a dummy 1: (x, y) → (x, y, 1). Now translation fits inside a **3×3 matrix**, so every transform is just a multiplication:

```latex
\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & t_x \\ 0 & 1 & t_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix} \Rightarrow x' = x + t_x,\; y' = y + t_y
```

- **Why:** no separate vector addition (GPUs are fast at chains of multiplications).
- **Composition:** scale, rotate and translate matrices multiply into **one master matrix** → one multiplication per pixel. Order matters: `M = T @ R @ S` applies S first.

### Projective transformation (homography)

```latex
x' = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + h_{33}}, \quad y' = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + h_{33}}
```

- **Denominator effect:** in affine the last row is \[0, 0, 1\], so the denominator = 1 (uniform). In projective it changes with x, y → far points shrink together → **depth**.
- Uses: converging road edges, camera pan/tilt, **flattening a photographed document** (trapezoid → rectangle).

### Code (manual + lab tasks)

```python
# Rotation about the centre (2x3 matrix)
M = cv2.getRotationMatrix2D((w/2, h/2), 45, 1.0)     # center, angle, scale
rot = cv2.warpAffine(img, M, (w, h))

# Rotation without cutting corners: bigger canvas + shift
t = np.radians(45)
nw = int(abs(w*np.cos(t)) + abs(h*np.sin(t))); nh = int(abs(h*np.cos(t)) + abs(w*np.sin(t)))
M[0, 2] += (nw - w) / 2; M[1, 2] += (nh - h) / 2
rot_full = cv2.warpAffine(img, M, (nw, nh))

# Scaling
big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
cx, cy = (w-1)/2, (h-1)/2                            # scale about centre: tx=(1-s)cx
S = np.float32([[3, 0, (1-3)*cx], [0, 3, (1-3)*cy]])
zoom = cv2.warpAffine(img, S, (w, h))

# Shear (x' = x + k*y), canvas grows
k = 0.3
Sh = np.float32([[1, k, 0], [0, 1, 0]])
sheared = cv2.warpAffine(img, Sh, (int(w + k*h), h))

# Translation with a 3x3 homogeneous matrix
T = np.float32([[1, 0, 150], [0, 1, 80], [0, 0, 1]])
moved = cv2.warpPerspective(img, T, (w + 150, h + 80))

# Rigid / similarity: multiply 3x3 matrices (right-most first)
M = T @ R            # rigid: rotate, then translate
M = T @ R @ S        # similarity: scale, rotate, translate
out = cv2.warpPerspective(img, M, (out_w, out_h))

# Affine from 3 point pairs
src = np.float32([[100,100], [300,100], [100,300]])
dst = np.float32([[120,80], [350,120], [100,350]])
A = cv2.getAffineTransform(src, dst)                 # or solve 6 equations with np.linalg.solve
aff = cv2.warpAffine(img, A, (w, h))

# Perspective (bird's-eye view) from 4 point pairs: TL, TR, BR, BL
src = np.float32([[100,100], [500,120], [550,500], [80,480]])
dst = np.float32([[0,0], [599,0], [599,599], [0,599]])
H = cv2.getPerspectiveTransform(src, dst)
flat = cv2.warpPerspective(img, H, (600, 600))

# Panorama: homography from matching points (RANSAC removes bad pairs)
H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC)
corners = cv2.perspectiveTransform(corners2.reshape(-1, 1, 2), H)
pano = cv2.warpPerspective(img2, T @ H, (out_w, out_h))
```

## Lab 4 — Feature extraction, convolution and edge detection

**Feature extraction** turns a big, raw image into a small, useful description (a **feature vector**). It reduces dimensions, keeps the important information and makes later tasks (recognition, classification, matching) easier.

- **Features** = distinctive properties of an image (edges, corners, textures, colors).
- **Local features:** from small regions (keypoints, corners, patches) → matching, detection.
- **Global features:** from the whole image (color histogram, texture, image moments) → classification.
- **Technique families:** histogram-based (HOG, LBP, color), filter-based (Gabor, Haar wavelets), deep learning (CNNs learn features themselves).
- **Uses:** object, face and gesture recognition, medical imaging, self-driving cars.
- **Challenges:** changes in lighting, scale, rotation and noise.

### HOG — Histogram of Oriented Gradients

Describes **shape** using the directions of edges. Classic for **pedestrian detection**.

1. Grayscale.
2. Gradient magnitude + direction per pixel (Sobel).
3. Split into small **cells** (8×8).
4. Histogram of gradient directions per cell (bins such as 0–20°, 20–40° …).
5. **Block normalization:** group 2×2 cells and normalize → less affected by lighting.
6. Join all histograms → HOG feature vector.

```python
from skimage.feature import hog
features, hog_image = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
```

### LBP — Local Binary Pattern

Describes **texture**. Used for texture classification and face recognition.

1. Take a circle of neighbours (radius R, P points, e.g. R=1, P=8).
2. Neighbour ≥ centre → 1, else 0.
3. Join the bits → a binary number (the pattern).
4. Histogram of patterns over the image = feature vector.

```python
from skimage import feature
lbp = feature.local_binary_pattern(gray, 8, 1, method='uniform')   # P=8, R=1
hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
hist = hist / (hist.sum() + 1e-6)                                   # normalize
```

### Other histogram features

| Feature | What it counts | Code idea |
| --- | --- | --- |
| **Color histogram** | how often each color appears (bins in RGB or HSV) | `cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256]*3)` |
| **HED** (Histogram of Edge Directions) | directions of edges (e.g. 360° in 8 bins) → dominant edge directions | Canny edges + `np.arctan2(gy, gx)` + `np.histogram(..., bins=8, range=(0,360))` |
| **HIG** (Histogram of Intensity Gradients) | distribution of gradients: G = √(dx² + dy²), θ = atan2(dy, dx) | Sobel dx, dy → `np.histogram(orientation, bins=9, range=(0,180))` |
| **Texture energy** | sum of squared pixel values in a window → how complex/uneven a texture is | `cv2.filter2D(gray.astype(float)**2, -1, np.ones((3,3)))` |
| **Texture contrast** | standard deviation in a window → how much intensity varies | local std in a 3×3 / 5×5 window |

```python
# HED / HIG
gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
magnitude = np.sqrt(gx**2 + gy**2)
orientation = np.arctan2(gy, gx) * 180 / np.pi
hed, _ = np.histogram(orientation, bins=8, range=(0, 360))
```

**Lab task (material classification: wood, metal, fabric):** use **LBP** (fine repeating texture, robust to lighting, but sensitive to noise/rotation unless 'uniform') and **texture energy/contrast or HOG** (rough vs smooth surfaces). Limitations: scale changes, lighting, similar-looking materials.

### Filtering and convolution

- **Filter / kernel** = a small matrix of weights.
- **Convolution** = slide the kernel over the image, multiply element-wise, add up → new pixel value. Done for every pixel.

| Kernel | Purpose |
| --- | --- |
| Box blur (all 1/9) | simple average, noise reduction |
| Gaussian | smoother blur, weights nearer pixels more |
| Sobel / Scharr | edges (rapid change); Scharr is more accurate for 3×3 |
| Emboss \[\[-2,-1,0\],\[-1,1,1\],\[0,1,2\]\] | 3D / relief effect |

```python
box = cv2.filter2D(img, -1, np.ones((3, 3), np.float32) / 9)
g = cv2.getGaussianKernel(5, 1.0); gauss = cv2.filter2D(img, -1, g @ g.T)
emboss = cv2.filter2D(img, -1, np.array([[-2,-1,0],[-1,1,1],[0,1,2]], np.float32))
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
```

**Convolution types** (output size = (N − K + 2P) / S + 1, N = input, K = kernel, P = padding, S = stride):

| Type | Padding | Output size |
| --- | --- | --- |
| Standard / full | kernel centred on every pixel | same as input in `filter2D` |
| **Valid** | none | smaller (N − K + 1) |
| **Same** | zero padding | same as input |
| **Valid + stride** | none, skip S pixels each step | much smaller |

`cv2.filter2D` always gives the same size; the border mode (`BORDER_CONSTANT` = zeros, `BORDER_REFLECT`) decides edge values. Stride: take every S-th pixel, e.g. `result[::2, ::2]`.

### Edge detection

An **edge** = a sudden change in intensity, color or texture (a boundary between regions). Edges reduce data but keep structure.

| Method | Idea |
| --- | --- |
| **Sobel, Prewitt, Scharr** | gradient (1st derivative) in x and y; edge where magnitude is high |
| **Sobel–Feldman** | Sobel variant that also stresses diagonal edges |
| **LoG / Marr–Hildreth** | Gaussian smoothing + Laplacian (2nd derivative); edges at **zero-crossings** |
| **Canny** | multi-stage, accurate, low noise (below) |
| **CNN-based** | learns edge patterns from data |

```python
magnitude = np.sqrt(gx**2 + gy**2)
edges = (magnitude > 100).astype(np.uint8) * 255        # simple threshold
log = cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 1.4), cv2.CV_64F)
```

### Canny edge detector (John Canny, 1986)

1. **Gaussian smoothing** — removes noise.
2. **Gradient** — Sobel in x and y → magnitude + direction.
3. **Non-maximum suppression** — keep a pixel only if it is the maximum along the gradient direction → thin edges.
4. **Hysteresis** — above T\_high = strong edge; between T\_low and T\_high = weak edge, kept only if connected to a strong edge; below T\_low = removed.

Parameters: larger σ = smoother but loses fine detail; thresholds trade sensitivity vs noise.

```python
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.4), 100, 200)   # T_low, T_high
```

**Corner detection** (listed in the objectives): a corner = strong change in **both** directions. Harris: `cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)`.

## Lab 5 — Image segmentation

**Image segmentation** splits an image into separate, **non-overlapping regions**, each matching a meaningful object or part (e.g. hair, face, clothes; car, tree, person). Pixels in one region share color, texture or intensity.

**Maths behind it:**

- **Thresholding:** pixel > T → object, else background.
- **Edge detection:** rapid intensity change = boundary (Sobel, Canny, LoG).
- **Clustering:** group similar pixels (K-Means minimizes Σ‖xᵢ − μ‖²; Mean-Shift).
- **Graph-based:** pixels = nodes, edges = similarity; split with minimum spanning tree or **graph cut** (min cut / max flow).

**Real uses:** tumours in MRI/CT, pedestrians and signs for self-driving cars, land cover in satellite images, cell nuclei counting, augmented reality.

### Thresholding methods

| Method | Idea | Best when |
| --- | --- | --- |
| **Global** | one T for the whole image | clear intensity gap between object and background |
| **Adaptive** | different T for each neighbourhood (mean or Gaussian of the block, minus C) | uneven lighting |
| **Otsu** | picks T automatically by **maximizing between-class variance** | **bimodal** histogram (two peaks) |
| **Color-based** | ranges in each channel, usually HSV (`inRange`) | object has a distinct color |
| **Hysteresis (Canny)** | high T = strong edges, low T links weak edges | edges / boundaries |

```python
_, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)                    # global
adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 11, 2)                     # blockSize=11 (odd), C=2
T, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)     # T found automatically

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)                                     # H=color, S=strength, V=brightness
mask = cv2.inRange(hsv, np.array([30, 50, 50]), np.array([60, 255, 255]))      # green range
only_color = cv2.bitwise_and(img, img, mask=mask)

edges = cv2.Canny(gray, 100, 200)                                              # hysteresis
```

Lab task notes: bigger **blockSize** = less local; bigger **C** = fewer black pixels; **Mean** vs **Gaussian** weighting. **CLAHE** before Otsu changes the histogram, so Otsu picks a different T. A too-narrow HSV range misses real pixels; red needs two ranges (0–10 and 170–180). Clean masks with opening/closing.

### Edge-based segmentation

Find boundaries from rapid changes in intensity/color → object contours. Lower Canny thresholds = more (noisier) edges.

### Region growing

Start from a **seed pixel**, add neighbours whose intensity is within a **threshold** of the seed, repeat until no new pixel is added. Good for **uniform regions** (e.g. a tumour from one click). Different seed → different region; too high threshold → **leaks** into neighbours.

```python
def region_growing(image, seed, threshold):
    mask = np.zeros_like(image, dtype=np.uint8)
    stack = [seed]
    seed_val = int(image[seed])
    while stack:
        x, y = stack.pop()
        if x < 0 or x >= image.shape[0] or y < 0 or y >= image.shape[1]:
            continue
        if mask[x, y] == 0 and abs(int(image[x, y]) - seed_val) < threshold:
            mask[x, y] = 255
            stack.extend([(x+1, y), (x-1, y), (x, y+1), (x, y-1)])   # 4-neighbours
    return mask

seg = region_growing(gray, (10, 10), 50)
```

### Watershed segmentation

Treat the image as a **landscape** (bright gradient = peaks). Water floods from **markers**; where floods meet, a boundary (dam) is built. Best for **touching / overlapping objects** (coins, cells).

1. **Preprocess:** grayscale, denoise.
2. **Markers:** by hand, by thresholding, or from the **distance transform** (object centres).
3. **Gradient** (Sobel/Scharr) highlights boundaries.
4. **Label markers** with different integers.
5. **Watershed:** flood from markers; boundaries get label −1.
6. **Post-process:** erosion/dilation if needed.

```python
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)   # remove noise
sure_bg = cv2.dilate(opening, kernel, iterations=3)                         # sure background
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)                        # distance to background
_, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)                 # sure foreground
sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(sure_bg, sure_fg)
_, markers = cv2.connectedComponents(sure_fg)                               # one label per object
markers = markers + 1                  # background = 1, not 0
markers[unknown == 255] = 0            # 0 = let watershed decide
markers = cv2.watershed(img, markers)
img[markers == -1] = [0, 0, 255]       # boundaries in red
```

Tuning (lab task): the fraction of `dist.max()` — small (0.3) = big cores, objects may merge; large (0.6) = small cores, objects may be lost.

### Clustering-based segmentation (K-Means)

Group pixels by feature similarity (K-Means, Mean-Shift, DBSCAN).

1. **Features:** RGB (or LAB/HSV) for color, intensity for gray.
2. **Choose K** and initialize K centroids (random or smart, e.g. k-means++).
3. **Assign** each pixel to the nearest centroid (Euclidean distance).
4. **Update** each centroid = mean of its pixels. Repeat 3–4 until assignments stop changing.
5. Each cluster = one segment. Optionally merge/split clusters.

```python
pixels = np.float32(img.reshape((-1, 3)))            # each row = one pixel
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
K = 4
_, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
segmented = np.uint8(centers)[labels.flatten()].reshape(img.shape)
```

Small K = strong simplification; large K = closer to the original. `cv2.setRNGSeed(42)` + `KMEANS_PP_CENTERS` gives repeatable results.

### Deep learning segmentation

CNNs for **semantic** segmentation (a class per pixel) and **instance** segmentation (separate each object). Examples: U-Net, Mask R-CNN, DeepLab. For complex scenes and large datasets (TensorFlow, PyTorch, Keras).

### Active contours (snakes)

A deformable curve that moves toward object boundaries using image gradients while staying smooth. Used for **boundary refinement** and **object tracking**.

```python
from skimage.segmentation import active_contour
snake = active_contour(blurred_gray, init_circle, alpha=0.015, beta=10, gamma=0.001)
```

| Situation | Technique |
| --- | --- |
| clear intensity gap | global threshold / Otsu |
| uneven lighting | adaptive threshold |
| known color | HSV + inRange |
| one uniform region from a click | region growing |
| touching objects | watershed |
| group colors into K regions | K-Means |
| complex scenes | deep learning |

## Lab 6 — Wavelets, boundary detection, Hough transform and SIFT

### Wavelet transformation

A wavelet transform analyses a signal or image by **frequency at different scales**, and also tells **where/when** it happens (time–frequency analysis). Good for **non-stationary** signals (that change over time). It splits data into a smooth part (**approximation**) and fast changes (**details**).

| Type | Idea | Families | Uses |
| --- | --- | --- | --- |
| **CWT** (Continuous) | continuous wavelet ψ(t) scaled and shifted over the signal | Morlet | oscillating signals, seismic analysis |
| **DWT** (Discrete) | scaled/shifted in discrete steps | Haar, Daubechies (db4), Symlet | **compression, denoising**, features |
| **WPT** (Wavelet Packet) | splits details too → more flexible sub-bands | — | complex frequency content, ML features |
| **Inverse** | rebuild the signal/image from coefficients | — | reconstruction after compression/denoising |

On an image, one DWT level gives 4 sub-bands: **LL** (approximation) + **LH, HL, HH** (details).

```python
import pywt
coeffs = pywt.wavedec(signal, 'db4', level=4)                 # DWT
sigma = np.median(np.abs(coeffs[-1])) / 0.6745                 # noise estimate
thr = sigma * np.sqrt(2 * np.log(len(signal)))
coeffs[1:] = [pywt.threshold(c, thr, mode='soft') for c in coeffs[1:]]
denoised = pywt.waverec(coeffs, 'db4')                        # inverse DWT

LL, (LH, HL, HH) = pywt.dwt2(gray, 'haar')                     # 2D image DWT
```

Lab task (sensor anomalies): residual = signal − denoised; mark samples where |residual| > **3.5 robust std** (MAD = median absolute deviation).

### Boundary (edge) detection

Edges = big changes in intensity or color → object boundaries. They keep shape information and simplify the image.

**Sobel:** two 3×3 kernels. Gx asks "is the right brighter than the left?" (finds **vertical** edges); Gy asks "is the bottom brighter than the top?" (finds **horizontal** edges). Strength G = √(Gx² + Gy²), direction = atan2(Gy, Gx). Uniform area → 0. Use `CV_64F` to keep **negative** values (direction of change).

```latex
G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}
```

```python
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
magnitude = np.uint8(np.clip(np.sqrt(sobel_x**2 + sobel_y**2), 0, 255))
```

**Canny:** Gaussian smoothing → gradient (Sobel) → **non-maximum suppression** (keep only the peak, thin edges) → **hysteresis** (strong edges kept; weak edges kept only if connected to strong; isolated weak discarded). Gives thin, connected, robust edges. **Sobel** = simple gradient, sensitive to noise; **Canny** = full pipeline.

```python
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
edges = cv2.Canny(blurred, 50, 150)       # lower, upper threshold
```

**LoG (Laplacian of Gaussian):** Gaussian blur, then Laplacian (2nd derivative). 1st derivative (Sobel/Canny): **peak** = edge strength (like speed). 2nd derivative (LoG): **zero-crossing** = edge location (like acceleration). Works for edges of different scales.

```python
laplacian = cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 1.4), cv2.CV_64F)
log_abs = cv2.convertScaleAbs(laplacian)
```

### Hough transform (Paul Hough, 1962)

Finds simple shapes (**lines, circles**, ellipses) by moving from image space to a **parameter space** and **voting**.

**Lines:** y = mx + b. Each edge pixel votes for every (m, b) line through it. **Peaks** in the parameter space = lines; back-transform them to the image. (OpenCV uses the polar form ρ = x·cosθ + y·sinθ so vertical lines work.)

**Circles:** (x − a)² + (y − b)² = r² → 3D parameter space (a, b, r). Edge pixels vote for centres and radii; peaks = circles.

```python
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
lines = cv2.HoughLines(edges, 1, np.pi/180, 150)                     # (rho, theta), infinite lines
segs = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=50, maxLineGap=10)   # segments
for x1, y1, x2, y2 in segs.reshape(-1, 4):
    cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

circles = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
                           param1=120, param2=40, minRadius=15, maxRadius=80)
print("Coins:", 0 if circles is None else len(circles[0]))
```

Circle parameters: `minDist` stops duplicate circles; `param1` = Canny high threshold; lower `param2` = more circles (more false ones); radius limits = expected size.

### SIFT — Scale-Invariant Feature Transform

Finds keypoints that survive **scale, rotation and lighting** changes. Uses: object recognition, image stitching, tracking.

1. **Scale-space extrema:** blur the image at many scales; **DoG** = difference of two Gaussian-blurred images, DoG = L(x, y, kσ) − L(x, y, σ).
2. **Keypoint localization:** a point must be a max/min among its **26 neighbours** (8 in its layer + 9 above + 9 below); refine with a 3D quadratic fit; drop weak / edge points.
3. **Orientation assignment:** dominant gradient direction → **rotation invariance**.
4. **Descriptor:** 4×4 sub-regions × 8-bin orientation histograms = **128 numbers**.
5. **Matching:** Euclidean distance between descriptors (FLANN or brute force). **Lowe's ratio test** keeps a match only if best < 0.7 × second best.
6. **Outlier rejection:** **RANSAC** keeps only geometrically consistent matches.
7. **Homography:** estimate the transform from the inliers → stitching, locating objects.

```python
sift = cv2.SIFT_create()
kp, des = sift.detectAndCompute(gray, None)          # keypoints + (N, 128) descriptors
out = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

# Lab task: find a reference object in a scene
kp1, des1 = sift.detectAndCompute(ref_gray, None)
kp2, des2 = sift.detectAndCompute(scene_gray, None)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
good = [m for m, n in flann.knnMatch(des1, des2, k=2) if m.distance < 0.7 * n.distance]
if len(good) >= 10:
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    box = cv2.perspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2), H)
    cv2.polylines(scene, [np.int32(box)], True, (0, 255, 0), 3)
```

### Lab 6 tasks — extra code

```python
# Panorama with the built-in stitcher (features, matching, warping, seams, exposure)
status, pano = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch([img1, img2, img3])
if status == cv2.Stitcher_OK:
    x, y, w_, h_ = cv2.boundingRect(cv2.findNonZero(cv2.threshold(cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY), 1, 255, 0)[1]))
    pano = pano[y:y+h_, x:x+w_]                       # crop black border

# Lane detection: trapezoid ROI -> HoughLinesP -> split by slope -> average -> draw
mask = np.zeros_like(edges)
cv2.fillPoly(mask, np.array([[(0, h), (int(w*0.45), int(h*0.6)), (int(w*0.55), int(h*0.6)), (w, h)]]), 255)
roi = cv2.bitwise_and(edges, mask)
# slope < 0 -> left lane, slope > 0 -> right lane; blend with cv2.addWeighted(img, 0.8, lanes, 1, 0)

# Screen detection: contours -> 4-corner polygons
cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
for c in cnts:
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    if len(approx) == 4: x, y, w_, h_ = cv2.boundingRect(approx)

# Security system: background subtraction + zone check, frame by frame
bg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
cap = cv2.VideoCapture("video.mp4")
while True:
    ok, frame = cap.read()
    if not ok: break
    fg = bg.apply(frame)
    _, fg = cv2.threshold(fg, 254, 255, cv2.THRESH_BINARY)            # remove shadows (127)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) > 800:                                   # ignore small noise
            x, y, w_, h_ = cv2.boundingRect(c)                         # check overlap with zone -> ALARM
```

## Lab 7 — Transformations, camera calibration and 3D reconstruction

### Quick recap of transformations

- **2D:** change position/shape in x and y — translation (move), rotation, scaling (resize), shearing (tilt).
- **3D:** adds z (depth); move, rotate, resize 3D objects. Rotation about the x, y or z axis; 4×4 homogeneous matrices; a chain of moves = one matrix `M = T @ Rz @ Ry @ Rx`.
- **Homogeneous coordinates:** (x, y) → (x, y, 1) so every transform is a matrix multiplication. Go back by dividing by the last number: (X, Y, W) → (X/W, Y/W).
- **Affine:** translation + rotation + scaling + shear; parallel lines stay parallel; 3 point pairs.
- **Projective / homography:** changes perspective; parallel lines can meet; 4 point pairs; e.g. an angled book photo → top-down view.

### Pinhole camera model

Maps a 3D world point X = \[X, Y, Z, 1\]ᵀ to a 2D pixel x = \[u, v, 1\]ᵀ:

```latex
\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \, [R \mid t] \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}, \qquad K = \begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad P = K[R \mid t]
```

- **λ** = scale factor (depth). **P** = 3×4 projection matrix.
- **Intrinsic K** (inside the camera): fₓ, fᵧ = focal lengths in pixels (differ if pixels aren't square); **s** = skew (usually 0); (cₓ, cᵧ) = **principal point** (image centre).
- **Extrinsic \[R | t\]** (where the camera is): rigid transform world → camera, X\_c = R·X\_w + t. R = 3×3 rotation, t = 3×1 translation.

### Lens distortion

Real lenses bend straight lines. OpenCV stores **\[k1, k2, p1, p2, k3\]** (k4–k6, thin prism and tilt in bigger models). Distortion is applied in **normalized** coordinates \[xₙ, yₙ, 1\]ᵀ = K⁻¹\[u, v, 1\]ᵀ, then mapped back with K.

- **Radial** (k1, k2, k3): lines bulge out (**barrel**) or pinch in (**pincushion**); grows with distance r from the centre.
- **Tangential** (p1, p2): lens not exactly parallel to the sensor (decentering).

```latex
x_d = x(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + [2p_1xy + p_2(r^2 + 2x^2)]
```

```latex
y_d = y(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + [p_1(r^2 + 2y^2) + 2p_2xy]
```

### Calibration goal and reprojection error

Given known 3D checkerboard corners (on the **Z = 0** plane) and their detected 2D pixels, find **K, R, t and distortion** that minimize the total squared reprojection error:

```latex
\min_{K, R_i, t_i, d} \sum_i \sum_j \left\| x_{ij} - \hat{x}(K, d, R_i, t_i, X_j) \right\|^2
```

**Reprojection error** = distance between a detected corner and where the model projects it. Report the mean; **below 0.5–1.0 px is good**.

**Materials:** a camera, a printed checkerboard (**6×9 or 9×6 inner corners**), a tripod (optional), Python + OpenCV, 10–20+ images.

### Calibration procedure

1. Print the checkerboard; record square size and number of inner corners.
2. Capture **15–30 images**: different angles, distances and positions in the frame; no motion blur.
3. Detect corners: `cv2.findChessboardCorners`.
4. Refine to **sub-pixel** accuracy: `cv2.cornerSubPix`.
5. Object points: (0,0,0), (1,0,0), (2,0,0)… × square size, Z = 0.
6. `cv2.calibrateCamera` → camera matrix, distortion, rvecs, tvecs (per image).
7. Evaluate: reprojection error, check distortion, `cv2.undistort` a sample.
8. Save mtx, dist, rvecs, tvecs.

```python
import glob
CHECKERBOARD = (6, 9)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[0, :, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objpoints, imgpoints = [], []

for fname in glob.glob('./images/*.jpg'):
    gray = cv2.cvtColor(cv2.imread(fname), cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        cv2.drawChessboardCorners(gray, CHECKERBOARD, corners2, ret)

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

# reprojection error per image
for i in range(len(objpoints)):
    proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
    err = cv2.norm(imgpoints[i], proj, cv2.NORM_L2) / len(proj)

np.savez("camera_params.npz", mtx=mtx, dist=dist)                 # save, later np.load
undist = cv2.undistort(img, mtx, dist)
newK, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), alpha=1)   # 0 = crop, 1 = keep all pixels
map1, map2 = cv2.initUndistortRectifyMap(mtx, dist, None, newK, (w, h), cv2.CV_32FC1)
undist_fast = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)         # faster for video
```

### Perspective projection

How the 3D world becomes a 2D image (pinhole camera / human eye): **far objects look smaller**. A homography can imitate a view from another angle, or undo one.

```python
def apply_perspective_transform(img, h, w, src, dst):
    M = cv2.getPerspectiveTransform(src, dst)          # homography
    return cv2.warpPerspective(img, M, (w, h))

pts1 = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])                  # TL, TR, BR, BL
offset_x, offset_y = w // 5, h // 4
pts2 = np.float32([[offset_x, offset_y], [w-1-offset_x, offset_y], [w-1, h-1], [0, h-1]])
tilted = apply_perspective_transform(img, h, w, pts1, pts2)     # "tilted view from below": top edge squeezed
flat = apply_perspective_transform(tilted, h, w, pts2, pts1)    # swap src/dst = inverse (unwarp)
```

Lab task (unwarp a document automatically): gray → blur → Otsu → largest contour → `approxPolyDP` to 4 corners → order TL, TR, BR, BL (smallest x+y = TL, largest = BR) → warp to a rectangle.

### COLMAP and Structure-from-Motion (SfM)

**COLMAP** = general-purpose **SfM + MVS (Multi-View Stereo)** software (GUI and command line) for ordered or unordered image collections. **SfM** input: overlapping photos of one object from different viewpoints. Output: **3D reconstruction** (point cloud) + **intrinsic and extrinsic parameters** of every camera.

Three stages: (1) feature detection and extraction, (2) feature matching + geometric verification, (3) structure and motion reconstruction.

1. **Correspondence search**
   1. **Feature extraction** — find distinctive points (SIFT) in every image.
   2. **Matching** — find the same points across images.
   3. **Geometric verification** — keep only matches that are physically possible (fundamental / essential matrix + RANSAC).
2. **Incremental reconstruction**
   1. **Initialization** — start from a good image pair → first 3D model.
   2. **Image registration** — add images one by one (PnP).
   3. **Triangulation** — compute 3D points from matched 2D points.
   4. **Bundle adjustment** — optimize all camera poses and 3D points together (minimize reprojection error).
   5. **Outlier filtering** — remove bad points/matches.
3. **Output** — sparse point cloud + camera poses (MVS can make it dense).

```python
# Two-view version of the same idea in OpenCV
E, mask = cv2.findEssentialMat(pts1, pts2, K, cv2.RANSAC)       # geometric verification
_, R, t, mask = cv2.recoverPose(E, pts1, pts2, K)                 # relative camera pose
P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = K @ np.hstack([R, t])
X = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T); X = (X[:3] / X[3]).T   # 3D points

# Full COLMAP via pycolmap
import pycolmap
pycolmap.extract_features("db.db", "images/")
pycolmap.match_exhaustive("db.db")
maps = pycolmap.incremental_mapping("db.db", "images/", "sparse/")
```

## Lab 8 — Object detection: R-CNN, Fast R-CNN, Faster R-CNN

**Object detection** = find **what** objects are in an image and **where** (bounding box + class + confidence). The R-CNN family are **two-stage** detectors: first propose regions, then classify them.

### R-CNN (Region-based CNN)

1. **Selective search** proposes \~**2000 regions of interest (RoIs)** — merges similar small segments (color, texture, size) into candidate boxes.
2. **Warp** each region to a fixed size.
3. Pass **each region separately** through the CNN → features.
4. **SVMs** classify each region; **bounding-box regressors** refine the box.

**Problem:** very slow (\~40–50 s per image) — the CNN runs 2000 times, and it uses **3 separate models** (CNN, SVM, regressor).

```python
# Selective search region proposals (opencv-contrib)
ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
ss.setBaseImage(img)
ss.switchToSelectiveSearchFast()
rects = ss.process()                         # (x, y, w, h) proposals
regions = [cv2.resize(img[y:y+h, x:x+w], (224, 224)) for x, y, w, h in rects[:2000]]   # warp
```

### Fast R-CNN

1. Pass the **whole image once** through the CNN → "conv5" **feature map**.
2. Take region proposals (still selective search) on the feature map.
3. **RoI Pooling** (single-level SPP) turns every region into the **same fixed size** (e.g. 7×7, max-pool per cell).
4. Fully connected layers → two outputs: **softmax classifier** + **bounding-box regressor**.

**Better:** one CNN pass and **one single model** → \~2 s per image. **Problem:** selective search is still slow.

### Faster R-CNN

Replaces selective search with a **Region Proposal Network (RPN)** — a small network that shares the same feature maps and proposes boxes directly (using **anchors** of several sizes and shapes at each location, each with an objectness score). Trained end-to-end → \~**0.2 s** per image.

**Workflow:** input image → conv layers → **feature maps** → **RPN** → proposals → **RoI pooling** (all proposals same size) → fully connected layer → **class + bounding box**.

### Comparison

| Algorithm | Features | Time / image | Limitation |
| --- | --- | --- | --- |
| CNN (sliding regions) | splits image into many regions, classifies each | high | needs many regions → huge computation |
| R-CNN | selective search, \~2000 regions, CNN per region | 40–50 s | each region through CNN separately; 3 models |
| Fast R-CNN | one CNN pass, RoI pooling, combines the 3 models | 2 s | selective search still slow |
| Faster R-CNN | RPN replaces selective search | 0.2 s | proposal still takes time; stages depend on each other |

### Problem statement and data exploration (BCCD)

**Goal:** detect **RBCs, WBCs and Platelets** in microscope images. Cell density tells us about the immune system and hemoglobin → helps diagnosis. Dataset: **BCCD** (Blood Cell Count and Detection).

- `train_images/` — images with classes + boxes.
- `test_images/` — images for prediction (no labels).
- `train.csv` — `image_names, cell_type, xmin, xmax, ymin, ymax`; **one row per object**, so one image can have many rows.
- 254 training images; RBC 2909, WBC 262, Platelets 252 (class imbalance).

```python
import pandas as pd
from matplotlib import patches
train = pd.read_csv('train.csv')
train.head()
train['image_names'].nunique()           # 254 images
train['cell_type'].value_counts()        # objects per class

# draw ground-truth boxes
fig = plt.figure(); ax = fig.add_axes([0, 0, 1, 1])
plt.imshow(plt.imread('images/1.jpg'))
colors = {'RBC': 'r', 'WBC': 'b', 'Platelets': 'g'}
for _, row in train[train.image_names == '1.jpg'].iterrows():
    ax.add_patch(patches.Rectangle((row.xmin, row.ymin), row.xmax - row.xmin, row.ymax - row.ymin,
                                   edgecolor=colors[row.cell_type], facecolor='none'))
    ax.annotate(row.cell_type, xy=(row.xmax - 40, row.ymin + 20))
```

### Implementing Faster R-CNN (keras-frcnn)

Input format: **`filepath,x1,y1,x2,y2,class_name`** (x1 = xmin, y1 = ymin, x2 = xmax, y2 = ymax).

```python
data = pd.DataFrame()
data['format'] = 'train_images/' + train['image_names'] + ',' + train['xmin'].astype(str) + ',' + \
                 train['ymin'].astype(str) + ',' + train['xmax'].astype(str) + ',' + \
                 train['ymax'].astype(str) + ',' + train['cell_type']
data.to_csv('annotate.txt', header=None, index=None, sep=' ')
```

```bash
git clone https://github.com/kbardool/keras-frcnn.git
cd keras-frcnn
python train_frcnn.py -o simple -p annotate.txt     # train
python test_frcnn.py -p test_images                # predict
```

In `test_frcnn.py`: uncomment the last line (`cv2.imwrite` saves results) and comment out `cv2.imshow('img', img)` and `cv2.waitKey(0)`.

### Lab task: R-CNN on your own dataset (not BCCD)

The repo solution used the **Penn-Fudan pedestrian** dataset with torchvision **Faster R-CNN (ResNet-50 + FPN)**, COCO-pretrained, fine-tuned (**transfer learning**).

```python
import torch, torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# mask -> boxes: each object ID in the mask gives one box
for oid in np.unique(mask)[1:]:
    ys, xs = np.where(mask == oid)
    boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])

model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_f = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_f, 2)        # background + pedestrian
optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
for images, targets in loader:                                     # training loop
    loss = sum(model(images, targets).values())                    # RPN + classifier + box losses
    optimizer.zero_grad(); loss.backward(); optimizer.step()

model.eval()
with torch.no_grad():
    pred = model([img_tensor])[0]                                  # boxes, labels, scores
```

### Evaluation: IoU, precision, recall, NMS

- **IoU** = overlap area / union area. A prediction is correct if confidence ≥ 0.5 **and** IoU ≥ 0.5 with a ground-truth box.
- **Precision** = TP / (TP + FP); **Recall** = TP / (TP + FN); **F1** = 2PR / (P + R).
- **NMS (Non-Max Suppression):** keep the highest-score box, remove others overlapping it above an IoU limit.

```python
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold=0.5, nms_threshold=0.5)
```

## Lab 9 — YOLO, other detectors, few-shot learning and pose estimation

### YOLO (You Only Look Once)

- By **Joseph Redmon** and team (University of Washington); first written in **Darknet**.
- **One-stage** detector: looks at the **whole image in a single pass** and predicts all boxes + classes together (R-CNN needs a proposal stage first). Much faster.
- Uses: self-driving cars, security systems, video analysis. Frameworks: Darknet, TensorFlow, PyTorch.

| Version | Year | Backbone | Key improvement |
| --- | --- | --- | --- |
| YOLOv1 | 2016 | custom CNN | first one-stage detector; very fast, low accuracy |
| YOLOv2 (YOLO9000) | 2017 | Darknet-19 | BatchNorm, anchor boxes, multi-scale training; 9000+ classes |
| YOLOv3 | 2018 | Darknet-53 | residual connections, multi-scale prediction; industry standard |
| YOLOv4 | 2020 | CSPDarknet-53 | Mish, SPP, Mosaic augmentation, CIoU loss |
| YOLOv5 | 2020 | CSPNet (PyTorch, Ultralytics) | auto-anchors, easy export (ONNX, CoreML) |
| YOLOv6 | 2022 | EfficientRep | efficiency, distillation, quantization; edge devices |
| YOLOv7 | 2022 | E-ELAN | re-parameterization, dynamic label assignment |
| YOLOv8 | 2023 | CSPDarknet + ConvNeXt | detection + segmentation + pose in one easy API |
| YOLOv9 | 2024 | GELAN | better generalization and small objects, new loss |
| YOLOv10 | 2024 | unified decoupled head | **no NMS**, end-to-end; fastest at launch |
| YOLOv11 | 2024–25 | GELAN + CBNet | transformer attention; best accuracy + speed |

v1–v3: foundations (Darknet). v4–v7: accuracy and augmentation (move to PyTorch). v8–v11: multi-task, transformers, hardware-optimized (Ultralytics).

### YOLO implementation (webcam)

```python
# pip install ultralytics
from ultralytics import YOLO
import math
model = YOLO("yolo-Weights/yolov8n.pt")      # n = nano: smallest, fastest
classNames = ["person", "bicycle", "car", ...]   # 80 COCO classes

cap = cv2.VideoCapture(0)
cap.set(3, 640); cap.set(4, 480)                 # width, height
while True:
    success, img = cap.read()
    results = model(img, stream=True)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])                 # bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            confidence = math.ceil(box.conf[0] * 100) / 100         # e.g. 0.87
            cls = int(box.cls[0])                                   # class id
            cv2.putText(img, classNames[cls], (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) == ord('q'):
        break
cap.release(); cv2.destroyAllWindows()
```

Manual tasks: (1) **car detection** on a street dataset — count boxes of class `car`; (2) **safety monitor** — detect person, bike, helmet; a rider is compliant if a helmet box overlaps the top (head) part of the person box.

### SSD (Single Shot MultiBox Detector)

- **One-stage**; predicts boxes + class probabilities from **several feature maps of different resolutions** in one forward pass (big maps → small objects, small maps → big objects).
- Backbone: **VGG16 or MobileNet**. Uses **default boxes (anchors)** at each feature-map location.
- Fast and efficient → real-time.

```python
import tensorflow as tf
detector = tf.saved_model.load("ssd_mobilenet_v2_fpnlite_320x320/saved_model")
detections = detector(tf.convert_to_tensor([img]))
print(detections['detection_classes'])
```

### RetinaNet

- One-stage detector by **Facebook AI Research (FAIR), 2017**.
- Backbone: **ResNet + FPN** (Feature Pyramid Network).
- **Focal Loss** fixes **class imbalance** (thousands of easy background boxes vs few objects) by focusing training on **hard, misclassified** examples.
- Accuracy close to two-stage detectors (Faster R-CNN), but faster.

```latex
FL(p_t) = -\alpha (1 - p_t)^{\gamma} \log(p_t)
```

γ = 0 gives normal cross-entropy; bigger γ (e.g. 2) shrinks the loss of easy examples (pₜ close to 1).

```python
from torchvision.models.detection import retinanet_resnet50_fpn
model = retinanet_resnet50_fpn(pretrained=True)     # newer torchvision: weights="DEFAULT"
model.eval()
```

### Learning with little data

| Type | Examples per new class | How |
| --- | --- | --- |
| **Zero-shot (ZSL)** | 0 | uses **semantic info** — attributes, text descriptions, embeddings |
| **One-shot (OSL)** | 1 | **Siamese network** / metric learning: compare similarity, not predict a label |
| **Few-shot (FSL)** | 2–50 | transfer learning or meta-learning: **prototypical networks**, **MAML** |

**Zero-shot example:** trained on dog, cat, horse; tested on **zebra** → recognized from attributes (stripes, four legs). Used in detection, NLP, image generation.

```python
# manual's idea: detect classes by name. In Ultralytics this works with YOLO-World:
model = YOLO("yolov8s-world.pt")
model.set_classes(["dog", "cat", "zebra"])
results = model.predict(source="test_images/", show=True)
```

**One-shot: Siamese network** = two inputs go through the **same** network (shared weights) → two embeddings → distance. **Contrastive loss** pulls similar pairs together and pushes different pairs at least `margin` apart.

```python
import torch, torch.nn as nn, torch.nn.functional as F
class SiameseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Sequential(nn.Linear(32 * 6 * 6, 128), nn.ReLU(), nn.Linear(128, 64))
    def forward_one(self, x):
        return self.fc(self.conv(x).view(x.size(0), -1))
    def forward(self, input1, input2):
        return self.forward_one(input1), self.forward_one(input2)

def contrastive_loss(out1, out2, label, margin=1.0):     # label 0 = same, 1 = different
    dist = F.pairwise_distance(out1, out2)
    loss = (1 - label) * dist**2 + label * torch.clamp(margin - dist, min=0.0)**2
    return loss.mean()
```

**Few-shot: prototypes** = mean feature vector of each class's few examples; a query gets the class with the highest **cosine similarity**.

```python
def compute_prototypes(features, labels):
    return torch.stack([features[labels == c].mean(dim=0) for c in torch.unique(labels)])

def classify_query(query_feat, prototypes):
    sims = F.cosine_similarity(query_feat.unsqueeze(0), prototypes)
    return sims.argmax()
```

### Pose estimation

- Detects **keypoints (joints)** of a person or object: head, shoulders, elbows, knees, feet.
- **2D** (image plane) or **3D** (space). Tools: CNNs, **OpenPose, MediaPipe, HRNet** (and YOLOv8-Pose: 17 COCO keypoints).
- Uses: fitness tracking (count reps), gesture recognition, sports analytics.
- **Joint angle** at B (between A–B–C): angle = arccos( (BA · BC) / (|BA| |BC|) ). Elbow ≈ 180° straight, ≈ 90° bent.

```python
import mediapipe as mp
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)
results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
if results.pose_landmarks:
    mp.solutions.drawing_utils.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

def joint_angle(a, b, c):
    ba, bc = np.array(a) - np.array(b), np.array(c) - np.array(b)
    return np.degrees(np.arccos(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))))
```

(New MediaPipe versions removed `mp.solutions`; then use YOLOv8-Pose: `YOLO("yolov8n-pose.pt")` and `r.keypoints`.)

### Lab task

1. Detect lab assets with any YOLO on a live webcam.
2. Run **YOLOv3, SSD and RetinaNet** on the same images/video; show boxes, labels, confidence.
3. Measure **FPS**, **confidence per object type**, **model size** and **inference time per frame** (warm-up run first, then average several runs; FPS = 1 / mean time).
4. Discuss the best model for each case:

| Use case | Best | Why |
| --- | --- | --- |
| Real-time | YOLO (v8n) | single pass, tiny model, highest FPS |
| Small objects | RetinaNet (or RT-DETR) | FPN + focal loss keeps small, rare objects |
| CPU-only / limited resources | YOLOv8n or SSD-MobileNet | smallest and fastest |

5. **Real-time pose from webcam:** open the webcam → pose estimation each frame → draw skeleton → optional joint angles → live coordinates.

```python
import time, os
model(img, verbose=False)                        # warm-up (first run is slow)
start = time.perf_counter()
for _ in range(20):
    model(img, verbose=False)
ms = (time.perf_counter() - start) / 20 * 1000   # mean inference time per frame
print(f"{ms:.1f} ms/frame, {1000/ms:.1f} FPS, size {os.path.getsize('yolov8n.pt')/1e6:.1f} MB")
```

## Exam revision — which technique for which problem

| Problem | Technique | Key function |
| --- | --- | --- |
| Dark image | log, gamma < 1 | `np.log1p`, `cv2.LUT` |
| Too bright | gamma > 1 | `(img/255)**g` |
| Low contrast | contrast stretching, histogram equalization | `cv2.normalize`, `cv2.equalizeHist` |
| Uneven contrast | CLAHE | `cv2.createCLAHE` |
| Rotate / scale / shear / move | affine matrix | `getRotationMatrix2D`, `warpAffine` |
| Fix a tilted page / bird's-eye view | homography (4 points) | `getPerspectiveTransform`, `warpPerspective` |
| Shape descriptor | HOG | `skimage.feature.hog` |
| Texture descriptor | LBP, texture energy/contrast | `local_binary_pattern` |
| Smooth / sharpen / emboss | convolution | `cv2.filter2D`, `GaussianBlur` |
| Edges | Sobel, LoG, Canny | `cv2.Sobel`, `cv2.Laplacian`, `cv2.Canny` |
| Object vs background | global / Otsu threshold | `cv2.threshold` |
| Uneven lighting | adaptive threshold | `cv2.adaptiveThreshold` |
| Known color | HSV range | `cv2.inRange` |
| Touching objects | watershed | `distanceTransform`, `watershed` |
| Group colors | K-Means | `cv2.kmeans` |
| Denoise / compress / anomalies | wavelets (DWT) | `pywt.wavedec` |
| Lines / circles | Hough | `HoughLinesP`, `HoughCircles` |
| Match / find an object, stitch | SIFT + ratio test + RANSAC | `SIFT_create`, `findHomography` |
| Remove lens distortion | calibration | `calibrateCamera`, `undistort` |
| 3D from photos | SfM (COLMAP) | `findEssentialMat`, `triangulatePoints` |
| Accurate detection | Faster R-CNN | `fasterrcnn_resnet50_fpn` |
| Real-time detection | YOLO, SSD | `YOLO("yolov8n.pt")` |
| Class imbalance in detection | RetinaNet (focal loss) | `retinanet_resnet50_fpn` |
| Very little data | zero / one / few-shot | Siamese, prototypes |
| Human joints | pose estimation | MediaPipe, YOLOv8-Pose |

### Likely viva questions

- Geometric vs photometric transformation?
- Why does gamma < 1 brighten an image? When do you use log?
- What does histogram equalization do? How is CLAHE different?
- Why can't a 2×2 matrix translate? What do homogeneous coordinates solve?
- Affine vs projective: which keeps parallel lines? How many point pairs does each need (3 vs 4)?
- Local vs global features? How do HOG and LBP work?
- What is convolution? Valid vs same convolution? What does stride do?
- The 4 steps of Canny? Why blur first? What is hysteresis?
- 1st derivative (Sobel) vs 2nd derivative (LoG, zero-crossing)?
- Global vs adaptive vs Otsu threshold? When is Otsu best (bimodal)?
- Why HSV for color segmentation? What is a mask?
- How does region growing work? Why is watershed good for touching objects? What is a marker?
- What is K in K-Means? Steps of K-Means?
- CWT vs DWT vs WPT? What does the inverse transform do?
- How does the Hough transform vote? Parameters of a line and a circle?
- The SIFT steps? Why 128 numbers? What are the ratio test and RANSAC for?
- Intrinsic vs extrinsic parameters? What is in K? Radial vs tangential distortion?
- What is reprojection error and what is a good value?
- The stages of SfM / COLMAP? What is bundle adjustment?
- R-CNN vs Fast R-CNN vs Faster R-CNN (selective search, RoI pooling, RPN, times)?
- What is IoU, NMS, precision, recall?
- One-stage vs two-stage detector? Why is YOLO fast?
- SSD vs RetinaNet? What problem does focal loss solve?
- Zero-shot vs one-shot vs few-shot? What is a Siamese network?
- What is pose estimation, and how do you compute a joint angle?
