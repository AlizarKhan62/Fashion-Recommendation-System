# Fashion Recommendation System

A deep learning-based fashion recommendation system that uses ResNet50 to extract features from fashion images and finds similar items using k-nearest neighbors algorithm.

## 🎯 Overview

This project builds a content-based recommendation system for fashion items. It extracts visual features from fashion images using a pre-trained ResNet50 model and recommends similar items based on visual similarity.

## 🚀 Features

- **Deep Feature Extraction**: Uses ResNet50 (pre-trained on ImageNet) to extract 2048-dimensional feature vectors
- **Visual Similarity Search**: Implements k-nearest neighbors for finding similar fashion items
- **Scalable Architecture**: Processes large datasets efficiently with batch processing
- **Pickle Serialization**: Saves computed features to avoid reprocessing
- **Interactive Jupyter Notebook**: Easy-to-use interface for experimentation
- **Web Application**: Streamlit-based web interface for real-time recommendations

## 📁 Project Structure

```
fashion-recommendation-system/
├── Fashion_Recomendation_System.ipynb  # Main Jupyter notebook
├── app.py                              # Streamlit web application
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── image_features.pkl                  # Serialized image features
├── filenames.pkl                       # Serialized file paths
├── 2649.jpg                           # Sample input image
├── images/                            # Dataset images directory
│   ├── 10000.jpg
│   ├── 10001.jpg
│   └── ...
├── myntradataset/                     # Raw dataset
├── sample/                            # Sample images
├── upload/                            # User uploaded images
└── clean_tf/                          # Virtual environment
```

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd fashion-recommendation-system
   ```

2. **Create virtual environment**
   ```bash
   python -m venv clean_tf
   source clean_tf/bin/activate  # On Windows: clean_tf\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Required packages**
   ```bash
   pip install tensorflow
   pip install scikit-learn
   pip install numpy
   pip install pandas
   pip install streamlit
   pip install pillow
   pip install jupyter
   ```

## 📊 Dataset

The system works with fashion images in JPG format. The current dataset contains approximately 44,485 fashion items.

### Dataset Structure
- Images should be placed in the `images/` directory
- Supported formats: JPG, JPEG, PNG
- Recommended image size: 224x224 pixels (auto-resized)

## 🔧 Usage

### 1. Feature Extraction (One-time Setup)

Run the Jupyter notebook to extract features from your dataset:

```bash
jupyter notebook Fashion_Recomendation_System.ipynb
```

**Important**: Feature extraction takes 5+ hours for large datasets. The process saves features to pickle files to avoid reprocessing.

### 2. Web Application

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

### 3. Programmatic Usage

```python
import pickle as pkl
import numpy as np
from sklearn.neighbors import NearestNeighbors

# Load pre-computed features
image_features = pkl.load(open('image_features.pkl','rb'))
filenames = pkl.load(open('filenames.pkl','rb'))

# Initialize recommendation model
neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
neighbors.fit(image_features)

# Get recommendations for an image
input_features = extract_features_from_images('path/to/image.jpg', model)
distances, indices = neighbors.kneighbors([input_features])

# Get similar image paths
similar_images = [filenames[idx] for idx in indices[0][1:]]  # Exclude first (itself)
```

## 🏗️ Architecture

### 1. Feature Extraction Pipeline
```
Input Image (224x224) → ResNet50 → GlobalMaxPool2D → Feature Vector (2048-dim) → L2 Normalization
```

### 2. Similarity Search
```
Query Image → Feature Extraction → KNN Search → Similar Items → Display Results
```

### 3. Model Components
- **ResNet50**: Pre-trained CNN for feature extraction
- **GlobalMaxPool2D**: Reduces spatial dimensions to create fixed-size vectors
- **K-Nearest Neighbors**: Finds similar items based on Euclidean distance

## 📈 Performance

- **Feature Vector Size**: 2048 dimensions per image
- **Processing Time**: ~1.3 seconds per image on CPU
- **Memory Usage**: ~350MB for 44,485 images (features only)
- **Search Time**: <1 second for finding 5 similar items

## 🔄 Workflow

1. **Data Preparation**: Load and preprocess fashion images
2. **Feature Extraction**: Extract deep features using ResNet50
3. **Model Training**: Fit KNN model on extracted features
4. **Recommendation**: Find similar items for query images
5. **Visualization**: Display recommended items

## 🐛 Troubleshooting

### Common Issues

1. **Memory Error during feature extraction**
   - Process images in smaller batches
   - Use the batch processing code provided in the notebook

2. **Long processing time**
   - Features are computed once and saved to pickle files
   - Always load from pickle files after initial processing

3. **Shape mismatch errors**
   - Ensure all images are properly loaded and preprocessed
   - Check that pickle files contain the expected number of features

### Performance Tips

- Use GPU acceleration for faster feature extraction
- Implement batch processing for large datasets
- Cache features to avoid recomputation
- Use appropriate image preprocessing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **ResNet50**: Pre-trained model from Keras Applications
- **TensorFlow/Keras**: Deep learning framework
- **Scikit-learn**: Machine learning library for KNN implementation
- **Streamlit**: Web application framework

## 📞 Support

For questions or issues, please:
1. Check the troubleshooting section
2. Search existing issues
3. Create a new issue with detailed description

---

**Note**: This is a computer vision-based recommendation system focused on visual similarity. For production use, consider combining with collaborative filtering and other recommendation techniques for better results.
