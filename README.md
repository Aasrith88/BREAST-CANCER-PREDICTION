# BREAST-CANCER-PREDICTION

This project focuses on building an ensemble-based machine learning pipeline to classify breast cancer tumors as malignant (cancerous) or benign (non-cancerous). It uses the Breast Cancer Wisconsin dataset available in scikit-learn, which contains 30 numerical features describing cell nuclei characteristics. The target labels indicate whether the tumor is malignant or benign.

The project is implemented in Python and makes use of several libraries including NumPy and Pandas for data handling, Matplotlib for visualization, Scikit-learn for preprocessing, Random Forest, SVM, and dataset loading, XGBoost for gradient boosting classification, and TensorFlow/Keras for constructing the neural network meta-model.

The workflow begins with loading the dataset, applying standard scaling for normalization, and splitting the data into training and testing sets in an 80:20 ratio. Three base models are trained: Random Forest, Support Vector Machine with RBF kernel, and XGBoost. Predictions from these base models are then combined to form stacked inputs, which are fed into a neural network acting as the meta-model. This stacking approach allows the ensemble to leverage the strengths of each individual classifier. The neural network is trained to learn from the combined outputs and ultimately improve classification accuracy.

The results of the project show the accuracy of each individual model as well as the overall ensemble model. Typically, the ensemble model outperforms the individual classifiers, demonstrating the effectiveness of stacking. (You can replace this section with the exact accuracy values obtained from your notebook.)

To run this project, clone the repository, install the required dependencies, and open the Jupyter Notebook file breast-cancer-wisconsin-88.ipynb. The notebook contains the entire workflow, from preprocessing to model training and evaluation. Future improvements may include applying cross-validation for more robust evaluation, performing hyperparameter tuning using GridSearchCV or Optuna, extending the approach to other medical datasets, and deploying the trained model with Flask or Streamlit for real-time predictions.

This project acknowledges the use of open-source libraries such as Scikit-learn, XGBoost, and TensorFlow/Keras, which made the implementation of this ensemble model possible.
