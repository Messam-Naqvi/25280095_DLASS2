# Deep learning assignment 2: Quick, Draw! sketch classification

Coursework. One notebook, `25280095_PA2.ipynb`, that classifies 28x28 sketches from 15 Quick, Draw! categories with a small MLP-Mixer style network.

The dataset class loads preprocessed `.npz` files (60,000 training images, 15,000 test images) and splits the training set 80/20 into 48,000 and 12,000 for validation. The model is built from `MixerBlock` modules, each a token-mixing MLP over image patches followed by a channel-mixing MLP, with layer norm. Training uses mixup (alpha 0.2), batch size 256, and ran for 40 epochs in the saved log. The model has 295,635 parameters, which the notebook checks against the assignment's parameter limit.

The training log ends around 84.5% accuracy with loss near 0.9 (the mixup loss is not directly comparable to a plain cross-entropy). Predictions on the test set are written to `submission.txt` for the course portal, so there is no test accuracy in the notebook.

## Running it

The `.npz` files are read from Google Drive and are not in this repository. Point `TRAIN_FILE` and `TEST_FILE` at your own copies of the processed data. Needs PyTorch, NumPy, pandas, scikit-learn and matplotlib.

## Reference

- Tolstikhin et al. MLP-Mixer: An all-MLP architecture for vision. NeurIPS 2021.
- Zhang et al. mixup: Beyond empirical risk minimization. ICLR 2018.
