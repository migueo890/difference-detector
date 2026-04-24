# Image Difference Detector

This project detects visual differences between two images using classical computer vision techniques.

The system aligns two images, compares them, and highlights regions where meaningful changes occur.

---

## How to Run

1. Make sure you have Python installed (Python 3.8 or higher recommended)

2. Install the required libraries:

pip install opencv-python numpy

3. Place your images in the same folder as the script and name them:

frame1.jpg  
frame2.jpg

4. Run the program:

python main.py

5. The program will open windows showing:
- Image 1 (aligned)
- Image 2
- Difference mask
- Final result with detected differences

---

## Project Structure

image-difference-detector/

- main.py        (main script)
- frame1.jpg     (first image)
- frame2.jpg     (second image)
- README.md      (this file)

---

## Dependencies

- OpenCV → image processing  
- NumPy → numerical operations  

Install with:

pip install opencv-python numpy

---

## Method Overview

The system follows these steps:

1. Load and resize images  
2. Normalize brightness  
3. Convert to grayscale  
4. Align images using ORB + homography  
5. Compute pixel difference  
6. Apply threshold  
7. Clean mask with morphology  
8. Detect contours  
9. Draw bounding boxes  

---

## Limitations

- Works best with small camera movement  
- Sensitive to perspective changes  
- May detect false positives in complex scenes  

---

## Purpose

This project demonstrates how classical computer vision can detect differences between images.

Applications:
- film continuity checking  
- surveillance  
- visual inspection
