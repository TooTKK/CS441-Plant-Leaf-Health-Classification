# LeafCheck for Android

[See the real-device screenshots and follow the two-photo gallery walkthrough.](../reports/final/README.md#leafcheck-on-android)

The app runs the context classifier on the phone. It has no Internet permission. Take a photo with the system camera or select an image through the Android document picker. These system screens follow the phone's language settings. The LeafCheck interface is in English. The native app targets 64-bit ARM devices running Android 9 or newer. This build was tested on a Xiaomi 15 Pro running Android 16.

## Using the app

1. Fill about half the frame with an apple, grape or tomato leaf in natural light.
2. Tap **Take photo** or **Gallery**. After analysis, a local web page opens in the app. Tap a yellow ring or its number to inspect the area. Use **Full photo** to zoom out and **Hide rings** to examine the unmarked image.
3. If the result says **One more view**, use **Retake** for a second angle of the same leaf. For a second image from the gallery, tap **Done**, then **Gallery**. The report keeps the final verdict in place while you switch between the two photos. Two unclear views can still leave the result uncertain.
4. Use **Done** or Android Back to close the page. Tap **View results** to reopen it, or choose **New check** to start fresh.
5. Try **Tomato** for a multiple-ring example. **About** offers a two-photo example, photo credits and **Run offline sample check**. The sample results page lets you switch among all five bundled photos.

LeafCheck screens for visible symptoms. It cannot establish the health of an entire plant or diagnose a pathogen. There is no crop recognition step. The app uses temporary private cache files for the camera and for restoring a pending retake. The system camera and other photo apps may store their own copies.

## Interpreting the rings

The first ring marks the highest scoring patch in the model's 32 by 32 map, subject to the existing display threshold. The results page can show up to two more local maxima. Each additional peak must clear the display threshold, fall within 0.8 score units of the highest peak, have at least three cells above threshold in its 3 by 3 neighborhood, and be at least 0.20 units from the other centers in normalized image coordinates. These are display choices. They leave the classifier and retake decisions unchanged. A flagged photo can have no ring when the local evidence is weak.

The circles are approximate inspection guides. Their sizes do not measure lesion boundaries, and their count does not estimate how many leaves or spots are affected. The extra locations have not been independently evaluated. The app re-encodes camera and gallery previews without the original EXIF metadata. The WebView blocks network requests and uses the packaged HTML, CSS and JavaScript in [leaf_results.html](../scripts/leaf_results.html).

## Reproducing the local APK

Run these commands from the project root. Use an environment with PyTorch 2.4, Pillow, NumPy, ONNX 1.16.2 and the project's saved context checkpoint and model metadata in `runs/detail_review`. The build also uses four original v1 photos, the second view with iNaturalist photo ID 313391865 and the DINOv2 license. The builder checks the original photo digests against the two manifests and writes a credits file.

```sh
python android/export_model.py
mkdir -p runs/android/tools
curl -fL https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar -o runs/android/tools/ort.aar
curl -fL https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/LICENSE -o runs/android/assets/ort-license.txt
curl -fL https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/ThirdPartyNotices.txt -o runs/android/assets/ort-notices.txt
python android/build.py
```

Set `ANDROID_HOME` to an Android SDK with platform 34 and build tools 35.0.0. Set `JAVA_HOME` to a JDK such as Android Studio's JBR 21. On WSL, use Linux paths to the Windows SDK and JDK and set `LEAFCHECK_STAGE` to a writable temporary directory on the Windows drive. Resource compilation needs a local drive path. Output goes to `runs/android/LeafCheck.apk`. The signing key and password stay in the ignored `runs/android/local-signing` directory. Keep them private and use the same key for updates.

For an authorized device, install with `adb install -r runs/android/LeafCheck.apk`. On WSL with Windows ADB use `adb.exe install -r "$(wslpath -w "$PWD/runs/android/LeafCheck.apk")"`.

After building the APK, run `python android/sample_results.py` with Pillow, NumPy and ONNX Runtime to generate `runs/android/LeafCheck-results.html`. Open this single file in a browser for a five-photo demo. It uses the desktop ONNX runtime and the same page template as the Android app. No server is needed.

## Model verification

The model expects one RGB image resized to 448 pixels square. It returns a signed classification score and a 32 by 32 localization map. Metadata from the locked classifier supplies the display and retake thresholds. The export precomputes the positional grid at the fixed resolution. The app uses the original two-view score rule and checks for similar photos with a mobile approximation of the difference hash.

Use `python android/verify_model.py --prepare` in the training environment. In an environment with ONNX Runtime 1.23.2, run `python android/verify_model.py --same-inputs` to isolate network conversion and `python android/verify_model.py` to include image decoding and resizing. With identical tensors all 48 predictions, retake flags and marker locations matched the recorded desktop results. In a separate desktop preprocessing environment, classifications and retakes matched and two marker locations differed. These 48 cases were checked on the computer. The phone smoke test used five bundled images and included one retake. It does not establish accuracy for new camera photos.

The encoder is [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2). The mobile runtime is [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/tree/v1.23.2). The app includes license notices for both.
