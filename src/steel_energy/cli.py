"""Command-line interface for steel-energy."""

from pathlib import Path

import typer

from steel_energy.config import load_data_config
from steel_energy.data.ingest import download_raw
from steel_energy.data.load import build_processed, read_raw_csv, write_processed_parquet

app = typer.Typer(help="Steel Industry Energy: data, training and evaluation commands.")


@app.callback()
def main() -> None:
    """Steel Industry Energy command-line interface."""


@app.command()
def ingest(
    force: bool = False,
    config: Path = Path("configs/data.yaml"),
) -> None:
    """Download the raw dataset, validate it, and write the processed Parquet."""
    cfg = load_data_config(config)
    raw_path = download_raw(cfg, force=force)
    df = build_processed(read_raw_csv(raw_path), expected_rows=cfg.expected_rows)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.processed_dir / "steel.parquet"
    write_processed_parquet(df, out)
    typer.echo(f"ingested {len(df)} rows -> {out}")
