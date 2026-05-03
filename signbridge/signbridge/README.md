# SignBridge — Browser-Based ASL Translator

A real-time American Sign Language (ASL) translator that runs 100% in the browser using machine learning. No backend required, no data sent anywhere.

## Tech Stack

- **TensorFlow.js** — ML inference in the browser
- **MediaPipe HandPose** (via @tensorflow-models/hand-pose-detection) — 21-point hand landmark detection
- **Geometric Classifier** — Rule-based ASL sign recognition from landmark positions
- Pure HTML/CSS/JS — no build step needed

## How to Run

Just open `index.html` in a modern browser (Chrome or Edge recommended for best WebGL performance).

> **Note:** Must be served over HTTPS or localhost for camera access. You can use:
> ```bash
> npx serve .
> # or
> python3 -m http.server 8080
> ```

## How It Works

1. MediaPipe HandPose detects 21 landmarks on your hand in real-time
2. The geometric classifier analyzes finger extension, curl, and inter-finger distances
3. Signs are matched to ASL letters using biomechanical rules
4. A 1.4-second hold buffer prevents accidental letter registration
5. Letters build into words; press SPACE to commit a word to the sentence

## Supported Signs

All 26 ASL alphabet letters (A–Z) plus number toggle (1–9).

Static signs (high accuracy): A, B, I, L, V, Y
Motion signs (lower accuracy, require movement): J, Z

## File Structure

```
signbridge/
├── index.html   — Main app shell + styles
├── app.js       — ML detection, classifier, UI logic
└── README.md    — This file
```

## Accuracy Notes

The geometric classifier handles most static ASL signs well. Ambiguous pairs (M/N, U/V) may confuse the classifier. For production-grade accuracy, replace the rule-based classifier with a trained neural network on a labeled hand landmark dataset (e.g., the ASL Alphabet dataset on Kaggle).

## Privacy

All processing happens locally in your browser. No video, images, or landmark data ever leave your device.
