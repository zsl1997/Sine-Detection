"""Training diagnostics. Uses a non-interactive backend on headless machines."""

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt


class Visualizer:
    @staticmethod
    def plot_training_history(history, save_path):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout='constrained')
        for ax, metric, label in zip(axes, ('loss', 'acc'), ('Loss', 'Accuracy')):
            epochs = history['epoch']
            ax.plot(epochs, history[f'train_{metric}'], label='Training')
            ax.plot(epochs, history[f'val_{metric}'], label='Validation')
            ax.set(xlabel='Epoch', ylabel=label)
            ax.legend()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def plot_confusion_matrix(matrix, save_path):
        fig, ax = plt.subplots(figsize=(3.7, 3.4), layout='constrained')
        image = ax.imshow(matrix, cmap='Blues')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Real', 'Generated'],
               yticklabels=['Real', 'Generated'], xlabel='Predicted', ylabel='True')
        threshold = max(max(row) for row in matrix) / 2
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha='center', va='center',
                        color='white' if value > threshold else 'black')
        fig.colorbar(image, ax=ax)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
