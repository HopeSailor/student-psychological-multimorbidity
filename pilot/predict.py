"""Pure prediction: nine item scores in, probabilities out; never fits a model."""
import numpy as np
from scipy.special import softmax, expit, logit


def predict(frame, model):
    x = frame[model["columns"]].to_numpy(float)
    x = np.where(np.isnan(x), np.asarray(model["median"]), x)
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    states = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    pairs = np.column_stack([states[:, 0] * states[:, 1], states[:, 0] * states[:, 2],
                             states[:, 1] * states[:, 2], states.prod(axis=1)])
    energy = (z @ np.asarray(model["weights"]) + model["intercepts"]) @ states.T
    profiles = softmax(energy + pairs @ np.asarray(model["interactions"]), axis=1)
    score = 1 - profiles[:, 0]
    a, b = model["calibrator"]
    probability = expit(a + b * logit(np.clip(score, 1e-7, 1 - 1e-7)))
    return {"score": score, "probability": probability,
            "marginals": profiles @ states, "profiles": profiles}
