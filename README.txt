MANGOCARE FIXED CLASSIFIER

This version matches the preprocessing in your uploaded Colab notebook:
- SVM: OpenCV RGB resize 128x128, grayscale HOG (9 orientations, 8x8 cells, 2x2 blocks, L2-Hys), HSV 8x8x8 histogram, cv2.normalize, then the saved sklearn Pipeline.
- MobileNetV2: RGB image resized to metadata image_size (224), float32 0..255; the saved Keras model contains its own Rescaling(-1..1) layer.
- Verification: separate Mango_Fruit vs Non_Mango model and metadata threshold.

Deploy:
1. Replace app.py and requirements.txt in your existing GitHub MangoCare repository with these files.
2. Commit changes.
3. Streamlit Cloud should automatically redeploy.
4. Upload MangoDHDS_Models_Updated.zip in the app.
5. Test both MobileNetV2 and SVM on the same clear mango fruit photos.

Important:
- Your notebook trained SVC without probability=True, so SVM class prediction works but calibrated confidence percentage is unavailable.
- SVM prediction must use exactly the same HOG + HSV feature extraction. This app implements the notebook's get_features() steps.
- If you change the model or preprocessing in the notebook, retrain/export and update the app to match.
