package com.example.image_classification_app_with_custom_tensorflow_model;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.media.ThumbnailUtils;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;

import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "MainActivity";

    private static final int CAMERA_PERMISSION_REQUEST = 100;

    private Button cameraButton, galleryButton;
    private ImageView imageView;
    private TextView resultText;

    private int imageSize = 32;

    private final ActivityResultLauncher<Intent> cameraLauncher =
            registerForActivityResult(
                    new ActivityResultContracts.StartActivityForResult(),
                    activityResult -> {
                        if (activityResult.getResultCode() == RESULT_OK
                                && activityResult.getData() != null) {

                            Bundle extras = activityResult.getData().getExtras();
                            if (extras != null) {
                                Bitmap image = (Bitmap) extras.get("data");
                                if (image != null) {
                                    int dimension = Math.min(image.getWidth(), image.getHeight());
                                    image = ThumbnailUtils.extractThumbnail(
                                            image, dimension, dimension);
                                    imageView.setImageBitmap(image);

                                    image = Bitmap.createScaledBitmap(
                                            image, imageSize, imageSize, false);
                                    classifyImage(image);
                                }
                            }
                        }
                    });

    private final ActivityResultLauncher<Intent> galleryLauncher =
            registerForActivityResult(
                    new ActivityResultContracts.StartActivityForResult(),
                    activityResult -> {
                        if (activityResult.getResultCode() == RESULT_OK
                                && activityResult.getData() != null) {

                            Uri uri = activityResult.getData().getData();
                            if (uri != null) {
                                Bitmap image = null;
                                try {
                                    image = MediaStore.Images.Media.getBitmap(
                                            this.getContentResolver(), uri);
                                } catch (IOException e) {
                                    Log.e(TAG, "Error reading image from gallery", e);
                                }
                                if (image != null) {
                                    imageView.setImageBitmap(image);
                                    image = Bitmap.createScaledBitmap(
                                            image, imageSize, imageSize, false);
                                    classifyImage(image);
                                }
                            }
                        }
                    });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        cameraButton = findViewById(R.id.button);
        galleryButton = findViewById(R.id.button2);
        imageView = findViewById(R.id.imageView);
        resultText = findViewById(R.id.result);

        cameraButton.setOnClickListener(view -> {
            if (checkSelfPermission(Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED) {

                openCamera();
            } else {
                requestPermissions(
                        new String[]{Manifest.permission.CAMERA},
                        CAMERA_PERMISSION_REQUEST
                );
            }
        });

        galleryButton.setOnClickListener(view -> openGallery());
    }

    private void openCamera() {
        Intent cameraIntent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        cameraLauncher.launch(cameraIntent);
    }

    private void openGallery() {
        Intent galleryIntent = new Intent(
                Intent.ACTION_PICK,
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        );
        galleryLauncher.launch(galleryIntent);
    }

    // Handle permission result so camera really opens after user presses Allow
    @Override
    public void onRequestPermissionsResult(
            int requestCode,
            @NonNull String[] permissions,
            @NonNull int[] grantResults
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);

        if (requestCode == CAMERA_PERMISSION_REQUEST) {
            if (grantResults.length > 0
                    && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                openCamera();
            } else {
                Log.e(TAG, "Camera permission denied");
            }
        }
    }

    // ====== TFLite inference ======

    public void classifyImage(Bitmap image) {
        Interpreter interpreter = null;
        try {
            interpreter = new Interpreter(loadModelFile());

            // Log model input and output details
            int[] inputShape = interpreter.getInputTensor(0).shape();
            Log.d(TAG, "Model Input Shape: " + Arrays.toString(inputShape));

            // Input tensor buffer (1,32,32,3) float32
            ByteBuffer byteBuffer =
                    ByteBuffer.allocateDirect(4 * imageSize * imageSize * 3);
            byteBuffer.order(ByteOrder.nativeOrder());

            int[] intValues = new int[imageSize * imageSize];
            image.getPixels(intValues, 0, image.getWidth(),
                    0, 0, image.getWidth(), image.getHeight());

            int pixel = 0;
            for (int i = 0; i < imageSize; i++) {
                for (int j = 0; j < imageSize; j++) {
                    int val = intValues[pixel++];

                    // Normalize the pixel to a float value between -1 and 1
                    float r = (((val >> 16) & 0xFF) / 127.5f) - 1.0f;
                    float g = (((val >> 8) & 0xFF) / 127.5f) - 1.0f;
                    float b = ((val & 0xFF) / 127.5f) - 1.0f;

                    byteBuffer.putFloat(r);
                    byteBuffer.putFloat(g);
                    byteBuffer.putFloat(b);
                }
            }

            // Rewind the buffer before running inference
            byteBuffer.rewind();

            // Output tensor (1,3) – 3 classes
            float[][] output = new float[1][3];

            interpreter.run(byteBuffer, output);

            float[] confidences = output[0];
            Log.d(TAG, "Confidences: "
                    + confidences[0] + ", "
                    + confidences[1] + ", "
                    + confidences[2]);

            int maxPos = 0;
            float maxConfidence = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < confidences.length; i++) {
                if (confidences[i] > maxConfidence) {
                    maxConfidence = confidences[i];
                    maxPos = i;
                }
            }

            String[] classes = {"Apple", "Banana", "Orange"};
            resultText.setText(classes[maxPos]);

        } catch (IOException e) {
            Log.e(TAG, "Error loading or running model", e);
        } finally {
            if (interpreter != null) {
                interpreter.close();
            }
        }
    }

    private MappedByteBuffer loadModelFile() throws IOException {
        AssetFileDescriptor fileDescriptor = getAssets().openFd("model.tflite");
        FileInputStream inputStream =
                new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                startOffset,
                declaredLength
        );
    }
}
