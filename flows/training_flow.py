"""Full training pipeline.
Run it from the repo root:
    python -m flows.training_flow --data data/crimes_montreal_en.csv
"""
import argparse

from prefect import flow, task

from src.data import load_crimes, preprocess
from src.train import MODELS, compare, promote_best, train

# Model type -> settings to try, taken from src/train.py so the grids
# live in one place.
DEFAULT_GRIDS = {name: grid for name, (_, _, grid) in MODELS.items()}


@task
def load_data(path: str):
    return load_crimes(path)


@task
def build_features(raw):
    return preprocess(raw)


@task
def train_model(df, params: dict, model: str, register: bool = True) -> str:
    return train(df, params, register=register, model=model)


@task
def promote_champion():
    return promote_best()


@task
def compare_models():
    table = compare()
    print("Best run of each model type:")
    print(table.round(2).to_string(index=False))
    return table


@flow(name="training-flow")
def training_flow(
    data_path: str = "data/crimes_montreal_en.csv",
    grids: dict[str, list[dict]] | None = None,
    register: bool = True,
) -> list[str]:
    """Run the pipeline and return the MLflow run ids."""
    df = build_features(load_data(data_path))
    run_ids = [
        train_model(df, params, model, register)
        for model, grid in (grids or DEFAULT_GRIDS).items()
        for params in grid
    ]
    if register:
        promote_champion()
    compare_models()
    return run_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/crimes_montreal_en.csv")
    args = parser.parse_args()
    training_flow(data_path=args.data)
