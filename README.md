# Code for the BiSID-5k Dataset

The **[BiSID-5k](https://doi.org/10.25532/OPARA-810)** dataset processing pipeline consists of several steps to prepare the dataset for training classifiers on bimodal images (RGB + hyperspectral). This repository provides scripts and instructions to segment images, build datasets, and train various classifiers.

---

### 1. Segmenting Images

Use the **[Segment Anything Model (SAM)](https://github.com/tirthasheshpatel/segment_anything_keras)** to segment bimodal images (RGB + hyperspectral) in the BiSID-5k dataset.

---

### 2. Building the Dataset

- **Spectroscopic Classification**:  
  Extract spectral signatures from segmented images and save them in a format suitable for training 1D classifiers.
  ```bash
    python build_spectroscopic_dataset.py
  ```

- **HS/RGB Classification**:  
  Convert segmented images into a TensorFlow [tfrecords](https://www.tensorflow.org/tutorials/load_data/tfrecord) dataset format.
  ```bash
    python build_tfrecords_dataset.py
  ```
---

### 3. Training Classifiers

- **1D Classifiers** (for spectroscopic data):  
  - Logistic Regression  
  - Multi-Layer Perceptron (MLP)  
  - Random Forest  
  - Decision Tree

    To run the 1D classifier, use:
    ```bash
    python run_1d_classifier.py
    ```

- **2D Classifiers** (RGB images):  
  - 2D-ResNet-18  
  - 2D-ResNet-34  
  - 2D-ResNet-50

    To run the 2D classifier, use:
    ```bash
    python run_2d_classifier.py
    ```
- **3D Classifiers** (Hyperspectral/multispectral images):  
  - 3D-ResNet-18  
  - 3D-ResNet-34  
  - 3D-ResNet-50
    To run the 3D classifier, use:
    ```bash
    python run_3d_classifier.py
    ```
### Example Pipeline
We also provide an example pipeline in the Jupyter Notebook format, which demonstrates the entire process from segmentation to classification. You can find it in the `example_pipeline.ipynb` file.


### Citation

To cite the BiSID-5k dataset in your work, please use the following BibTeX entry:

```bibtex
@misc{kukushkin2025bisid5k,
  doi = {10.25532/OPARA-810},
  url = {https://opara.zih.tu-dresden.de/handle/123456789/1410},
  author = {Kukushkin,  Maksim and Bogdan,  Martin and Goertz,  Simon and Callsen,  Jan-Ole and Oldenburg,  Eric and Enders,  Matthias and Schmid,  Thomas},
  keywords = {2::23::207},
  title = {BiSID-5k: A Bimodal Image Dataset for Seed Classification from the Visible and Near-Infrared Spectrum},
  publisher = {Universit\"{a}t Leipzig},
  year = {2025},
  copyright = {Creative Commons Attribution 4.0 International}
}
```

### Aknowledgements
The BiSID-5k dataset was created as part of the [KIRa project](https://www.npz-innovation.de/projectKIRA.html) (Grant No. 28DK116C20). This project, funded by the Federal Ministry of Food and Agriculture (BMEL) based on a decision of the Parliament of the Federal Republic of Germany, aims to develop a novel approach for seed classification using hyperspectral and RGB imaging and machine learning techniques. Coordinating support for artificial intelligence (AI) in agriculture is provided by the German Federal Office for Agriculture and Food (BLE).

![BiSID-5k Dataset Pipeline](/images/footer.png)
