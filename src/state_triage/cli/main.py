from __future__ import annotations

import json
from pathlib import Path

import click

from state_triage.pipeline.collect import run_collect
from state_triage.pipeline.github_actions_collect import run_github_actions_collect
from state_triage.pipeline.github_actions_derive_sha_group import run_github_actions_derive_sha_group
from state_triage.pipeline.github_actions_merge import run_github_actions_merge
from state_triage.pipeline.eval import run_eval
from state_triage.pipeline.features import run_features
from state_triage.pipeline.label import run_label
from state_triage.pipeline.smoke import run_replay_check, run_smoke
from state_triage.pipeline.train import run_train


@click.group()
def cli() -> None:
    """State-aware flaky test triage experiment pipeline."""


@cli.command("smoke")
def smoke_cmd() -> None:
    result = run_smoke()
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("collect")
@click.option("--experiment-conf", type=click.Path(path_type=Path), default=None)
@click.option("--feature-conf", type=click.Path(path_type=Path), default=None)
def collect_cmd(experiment_conf: Path | None, feature_conf: Path | None) -> None:
    result = run_collect(experiment_conf=experiment_conf, feature_conf=feature_conf)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("label")
@click.option("--experiment-conf", type=click.Path(path_type=Path), default=None)
def label_cmd(experiment_conf: Path | None) -> None:
    result = run_label(experiment_conf=experiment_conf)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("features")
@click.option("--experiment-conf", type=click.Path(path_type=Path), default=None)
@click.option("--feature-conf", type=click.Path(path_type=Path), default=None)
def features_cmd(experiment_conf: Path | None, feature_conf: Path | None) -> None:
    result = run_features(experiment_conf=experiment_conf, feature_conf=feature_conf)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("train")
@click.option("--experiment-conf", type=click.Path(path_type=Path), default=None)
@click.option("--model-conf", type=click.Path(path_type=Path), default=None)
def train_cmd(experiment_conf: Path | None, model_conf: Path | None) -> None:
    result = run_train(experiment_conf=experiment_conf, model_conf=model_conf)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("eval")
@click.option("--experiment-conf", type=click.Path(path_type=Path), default=None)
@click.option("--model-conf", type=click.Path(path_type=Path), default=None)
def eval_cmd(experiment_conf: Path | None, model_conf: Path | None) -> None:
    result = run_eval(experiment_conf=experiment_conf, model_conf=model_conf)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("all")
@click.option("--experiment-conf", type=click.Path(path_type=Path), default=None)
@click.option("--feature-conf", type=click.Path(path_type=Path), default=None)
@click.option("--model-conf", type=click.Path(path_type=Path), default=None)
def all_cmd(experiment_conf: Path | None, feature_conf: Path | None, model_conf: Path | None) -> None:
    run_collect(experiment_conf=experiment_conf, feature_conf=feature_conf)
    run_label(experiment_conf=experiment_conf)
    run_features(experiment_conf=experiment_conf, feature_conf=feature_conf)
    run_train(experiment_conf=experiment_conf, model_conf=model_conf)
    result = run_eval(experiment_conf=experiment_conf, model_conf=model_conf)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("replay")
def replay_cmd() -> None:
    result = run_replay_check()
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("gha-collect")
@click.option("--repo", "repos", multiple=True, required=True, help="GitHub repo in owner/repo form. Repeatable.")
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory. Default: artifacts/github_actions",
)
@click.option("--days", type=int, default=180, show_default=True)
@click.option("--per-page", type=int, default=100, show_default=True)
@click.option("--max-pages", type=int, default=200, show_default=True)
@click.option("--max-reruns", type=int, default=3, show_default=True)
@click.option("--horizon-hours", type=float, default=24.0, show_default=True)
@click.option(
    "--label-mode",
    type=click.Choice(["attempt_proxy", "sha_group"], case_sensitive=False),
    default="attempt_proxy",
    show_default=True,
    help="How to build rerun labels from GitHub data. attempt_proxy scales without per-attempt API calls.",
)
def gha_collect_cmd(
    repos: tuple[str, ...],
    out_dir: Path | None,
    days: int,
    per_page: int,
    max_pages: int,
    max_reruns: int,
    horizon_hours: float,
    label_mode: str,
) -> None:
    """Collect a GitHub Actions external dataset (metadata-only, no logs)."""
    result = run_github_actions_collect(
        repos=list(repos),
        out_dir=out_dir,
        days=int(days),
        per_page=int(per_page),
        max_pages=int(max_pages),
        max_reruns=int(max_reruns),
        horizon_hours=float(horizon_hours),
        label_mode=str(label_mode),
    )
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("gha-merge")
@click.option("--in-dir", "in_dirs", multiple=True, required=True, type=click.Path(path_type=Path))
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory. Default: artifacts/github_actions_merged",
)
def gha_merge_cmd(in_dirs: tuple[Path, ...], out_dir: Path | None) -> None:
    """Merge multiple GitHub Actions collected datasets into one."""
    result = run_github_actions_merge(in_dirs=list(in_dirs), out_dir=out_dir)
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("gha-derive-sha")
@click.option(
    "--in-dir",
    "in_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="Directory containing runs.parquet (from a previous gha-collect).",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory for derived sha-group episodes. Default: artifacts/github_actions_sha_group",
)
@click.option("--max-reruns", type=int, default=3, show_default=True)
@click.option("--horizon-hours", type=float, default=24.0, show_default=True)
@click.option("--copy-runs/--no-copy-runs", default=True, show_default=True)
def gha_derive_sha_cmd(
    in_dir: Path,
    out_dir: Path | None,
    max_reruns: int,
    horizon_hours: float,
    copy_runs: bool,
) -> None:
    """Derive sha-group rerun episodes from an existing GitHub Actions runs.parquet (offline, no API calls)."""
    result = run_github_actions_derive_sha_group(
        in_dir=in_dir,
        out_dir=out_dir,
        max_reruns=int(max_reruns),
        horizon_hours=float(horizon_hours),
        copy_runs=bool(copy_runs),
    )
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli()
