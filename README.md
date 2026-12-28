# 📖 VerseVision

VerseVision is a Python computer vision app that detects a person's emotion through their webcam and recommends a Bible verse to match it. I trained my own convolutional neural network (CNN) on FER-2013 and built a live app around it with OpenCV.

---

## How it works

1. OpenCV reads the live webcam feed and finds the face.
2. The face is cropped, converted to greyscale and resized to 48x48 to match the training images.
3. The trained model predicts one of seven emotions: angry, disgust, fear, happy, neutral, sad or surprise.
4. The emotion is matched to a verse theme and the app picks a verse from that theme at random.

### Key features

- Detects faces and predicts emotions in real time
- Groups the seven emotions into five verse themes so each verse fits its context
- Shows an everyday verse when the model is less than 50% confident, rather than guessing
- Waits for an emotion to hold steady before changing the verse, so it doesn't flicker
- Press `n` for a new verse from the same theme

### Verse themes

| Emotion | Verse theme |
|---|---|
| Happy | Joy |
| Sad | Comfort |
| Angry, disgust | Peace |
| Fear | Courage |
| Neutral, surprise or low confidence | Everyday |

Rather than writing a list for every emotion, I grouped them into themes so no verse is taken out of context. All verses are from the King James Version (KJV), which is in the public domain. Where a verse continues into the next one, it ends with "..." to show the thought carries on.

---

## Built with

- **Python**
- **OpenCV** for the webcam feed and face detection
- **TensorFlow/Keras** for building and training the model
- **scikit-learn** for the classification report and confusion matrix
- **Google Colab** (T4 GPU) for training

---

## Dataset

The model was trained on [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013), a public dataset of 48x48 greyscale face images sorted into seven emotions.

| Set | Images | Used for |
|---|---|---|
| Training | 22,968 | Teaching the model |
| Validation | 5,741 | Comparing versions and deciding when to stop training |
| Test | 7,178 | One final check on the finished model |

I split the original training folder 80/20 for training and validation and only used the test set once, on the final model.

The classes are very uneven. The training folder has around 7,000 happy images but only about 400 for disgust.

---

## Training process

I trained three versions and used the results of each one to decide what to try next.

| Version | Main change | Validation accuracy | Validation loss | Best epoch |
|---|---|---|---|---|
| 1 | Baseline CNN | 56.47% | 1.1450 | 35 |
| 2 | Larger network with Batch Normalisation | 60.15% | 1.0664 | 21 |
| 3 (final) | Learning rate scheduler | **64.27%** | **0.9813** | 29 |

### Version 1: baseline

**The model:**
- Three convolutional blocks with 32, 64 then 128 filters, each followed by max pooling
- A Rescaling layer inside the model to convert pixel values from 0-255 to 0-1
- Random flips, rotation and zoom to add variety to the training images
- Dropout of 0.5 to reduce overfitting
- Early stopping after 5 epochs without improvement, restoring the best weights

**What I learnt:** the model wasn't overfitting, but it was slow to improve and then levelled off. It was too simple for the task, so I made the network bigger.

### Version 2: a larger network

**What changed:**
- Two convolutional layers per block instead of one
- More filters: 64, 128 then 256
- Batch Normalisation after each convolutional layer
- Extra dropout of 0.25 after each block

**What I learnt:** the bigger network helped, adding 3.7 percentage points in fewer epochs. The validation loss jumped around more though and the model was just starting to overfit when early stopping kicked in.

### Version 3: a learning rate scheduler

**What changed:**
- The same network as version 2
- `ReduceLROnPlateau`, which halves the learning rate after 3 epochs without improvement
- Early stopping patience raised from 5 to 8 epochs

**What I learnt:** a bigger network isn't the only way to improve a model. Just changing how it was trained added another 4.1 percentage points.

---

## Results

| Emotion | Precision | Recall | F1 score |
|---|---|---|---|
| Happy | 86% | 86% | 86% |
| Surprise | 79% | 74% | 76% |
| Neutral | 57% | 67% | 61% |
| Angry | 53% | 59% | 56% |
| Sad | 52% | 52% | 52% |
| Disgust | 67% | 37% | 48% |
| Fear | 51% | 41% | 46% |

- **Test accuracy:** 64.52%, almost the same as the 64.27% on validation
- **Human accuracy:** around 65% (±5%), as [reported for FER-2013](https://arxiv.org/abs/1307.0414), so this is a tricky dataset even for people
- **Macro-average recall:** 59%, which counts every emotion equally

*Precision is how often a prediction was right. Recall is how many of an emotion's images the model found. F1 combines the two.*

### What the results show

- **Happy and surprise** were the easiest to recognise. Smiles are distinctive and happy had the most training images.
- **Sad and neutral** often got confused, with 21% of sad faces predicted as neutral. This was the largest single error in the matrix.
- **Neutral** acted as a fallback. It found 67% of neutral faces but was only right 57% of the time it was predicted, as the model leaned on it when an expression was unclear.
- **Fear** was the most scattered, often mistaken for sad (20%) or angry (15%) and sometimes for surprise, which shares wide eyes and raised eyebrows.
- **Disgust** had the lowest recall, with 35% of its faces predicted as angry. It also had the fewest training images, so the model rarely predicted it, though it was usually right when it did (67% precision).

### Real-world testing

I tested the app on my own face through the webcam and, for the demo, on stock photos from Pexels. On my webcam, some sad expressions were correctly predicted as sad, while others were read as neutral. In the Pexels demo, I used one photo per emotion: the disgusted face was classified as angry and the angry face as fear.

These results follow the same patterns as the confusion matrix, but they also show how subjective facial expressions can be. Looking at those photos again, I could see why the model made those calls, as the angry face could reasonably be read as fearful and the disgusted face as angry. Two people might label the same face differently, which is the same ambiguity behind the noisy labels in FER-2013 and the human accuracy of around 65%. Some expressions genuinely sit between two emotions.

### How this shaped the app

The results fed directly into my design decisions. Disgust was often confused with anger, so grouping them under the same "peace" theme means a mix-up between them still shows a fitting verse. The 50% confidence threshold covers the uncertain cases, such as the sad and neutral overlap, by showing an everyday verse instead of a wrong guess.

---

## What I learnt overall

- **Start each run with a fresh callback.** Version 2 stopped after only 5 epochs the first time because I'd reused version 1's early stopping callback, which still remembered version 1's best score.
- **Accuracy doesn't tell the whole story.** 64.5% looked decent, but it hid that the model found only 37% of disgusted faces.
- **Only scale the images once.** The model already rescales pixel values itself, so the webcam app sends it plain greyscale face crops.
- **Emotion labels are subjective.** Some of the model's "mistakes" were expressions that people could reasonably read either way.

---

## Limitations

- The model reads facial expressions, which don't always match how someone really feels.
- It gets roughly one in three test images wrong, so the verse won't always fit the mood.
- FER-2013 has noisy labels. While exploring the data, I found images where the labelled emotion looked like a different one.
- The images are small and greyscale, so subtle expressions lose detail.
- Webcam results can vary with lighting, angle and distance.
- The Pexels demo used only one photo per emotion, so it shows how the model behaves rather than proving how accurate it is.
- I haven't tested whether accuracy varies across skin tones, ages or genders.

---

## Run it locally

You'll need **Python 3.12** and a webcam. TensorFlow doesn't support the newest Python versions yet, so 3.12 is recommended.

```bash
git clone https://github.com/Ferfer8/verse-vision.git
cd verse-vision

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python verse_vision_app.py
```

The app uses OpenCV 4. OpenCV 5 moved the face detector used here out of the main package.

| Key | Action |
|---|---|
| `n` | Show a new verse from the same theme |
| `q` | Quit |

---

## Credits

- **Dataset:** [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013), via Kaggle
- **Bible verses:** King James Version (public domain)

---

## License

© 2026 Jennifer Nggada. All rights reserved.

This project is shared publicly as part of my portfolio. You're welcome to view it, but please don't copy, modify or reuse it without permission. To ask, contact me through GitHub or LinkedIn.

The FER-2013 dataset belongs to its original creators and isn't covered by this notice.

---

## Author

**Jennifer Nggada**
