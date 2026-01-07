#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>

// Constants
const float INPUT_WIDTH = 640.0;
const float INPUT_HEIGHT = 640.0;
const float SCORE_THRESHOLD = 0.25; // Lowered for testing
const float NMS_THRESHOLD = 0.45;  // To remove duplicate boxes

// Function to format the image for the AI
cv::Mat format_yolov8(const cv::Mat& source) {
    int col = source.cols;
    int row = source.rows;
    int _max = MAX(col, row);
    cv::Mat result = cv::Mat::zeros(_max, _max, CV_8UC3);
    source.copyTo(result(cv::Rect(0, 0, col, row)));
    return result;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./FireDetector <image_path> [model_path]" << std::endl;
        return -1;
    }
    
    std::string img_path = argv[1];
    std::string model_path = (argc > 2) ? argv[2] : "best.onnx";

    // 1. Load the Image
    cv::Mat image = cv::imread(img_path);
    if (image.empty()) {
        std::cout << "Error: Could not load '" << img_path << "'. Is the path correct?" << std::endl;
        return -1;
    }
    std::cout << "Successfully loaded image: " << img_path << " (" << image.cols << "x" << image.rows << ")" << std::endl;

    // 2. Load the AI Model (ONNX)
    cv::dnn::Net net = cv::dnn::readNet(model_path);
    if (net.empty()) {
        std::cout << "Error: Could not load '" << model_path << "'." << std::endl;
        return -1;
    }

    // 3. Prepare Image for AI
    cv::Mat modelInput = format_yolov8(image);
    cv::Mat blob;
    cv::dnn::blobFromImage(modelInput, blob, 1.0/255.0, cv::Size(INPUT_WIDTH, INPUT_HEIGHT), cv::Scalar(), true, false);
    net.setInput(blob);

    // 4. Run Inference (The "Thinking" Part)
    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    // 5. Process Results
    float* data = (float*)outputs[0].data;
    
    int dimensions = outputs[0].size[1];
    int rows = outputs[0].size[2];
    
    cv::Mat output_data = cv::Mat(dimensions, rows, CV_32F, data);
    cv::Mat transpose_data;
    cv::transpose(output_data, transpose_data);
    data = (float*)transpose_data.data;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    float x_factor = modelInput.cols / INPUT_WIDTH;
    float y_factor = modelInput.rows / INPUT_HEIGHT;

    for (int i = 0; i < rows; ++i) {
        float* row_ptr = data + (i * dimensions);
        float confidence = row_ptr[4];

        if (confidence >= SCORE_THRESHOLD) {
            float cx = row_ptr[0];
            float cy = row_ptr[1];
            float w = row_ptr[2];
            float h = row_ptr[3];

            int left = int((cx - 0.5 * w) * x_factor);
            int top = int((cy - 0.5 * h) * y_factor);
            int width = int(w * x_factor);
            int height = int(h * y_factor);

            boxes.push_back(cv::Rect(left, top, width, height));
            confidences.push_back(confidence);
            class_ids.push_back(0);
        }
    }

    // 6. Clean up Duplicate Boxes (NMS)
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, SCORE_THRESHOLD, NMS_THRESHOLD, indices);

    for (int i : indices) {
        cv::Rect box = boxes[i];
        cv::rectangle(image, box, cv::Scalar(0, 0, 255), 3);
        
        std::string label = "FIRE: " + std::to_string(confidences[i]).substr(0, 4);
        cv::putText(image, label, cv::Point(box.x, box.y - 10), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);
        std::cout << "🔥 DETECTED FIRE! Confidence: " << confidences[i] << std::endl;
    }

    // 8. Show Result
    if (indices.empty()) {
        float max_conf = 0.0f;
        for(float c : confidences) max_conf = std::max(max_conf, c);
        std::cout << "No fire detected. Max confidence: " << max_conf << " (Threshold: " << SCORE_THRESHOLD << ")" << std::endl;
    }
    
    cv::imshow("Bastos AI", image);
    cv::waitKey(0);
    return 0;
}