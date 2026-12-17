# Face similarity — siamese network

> Training a **siamese network** to measure how similar two faces are, then finding the closest match to any photo.

## How it works

1. Downloads a face dataset and builds pairs of images (same person / different people).
2. Trains a siamese network: two branches with shared weights map each face to an embedding, and the distance between embeddings measures similarity.
3. Saves the model and evaluates it on another dataset.
4. Given your own picture, returns the closest people among a reference set (by default, the training set).

Everything runs from the notebook `Face similarity.ipynb`; helpers are in `utils.py`.

## Example

Closest matches found for a personal picture:

<img src="example.png" alt="Closest matches for a personal picture" width="600">

**Stack**: Python · PyTorch · Jupyter
