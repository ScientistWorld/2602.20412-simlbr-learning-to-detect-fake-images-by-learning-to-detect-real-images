"""Run the no-LBR MLP ablation baseline.

The baseline intentionally reuses the same detector architecture and optimizer
as SimLBR while removing only latent blending regularization.
"""

from method.train_baseline import main


if __name__ == "__main__":
    main()
