import modal
import subprocess

app = modal.App("miniple-setup")

# Configure the remote environment
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        index_url="https://download.pytorch.org/whl/cu128"
    )
    .pip_install_from_requirements("requirements.txt")
    .pip_install(
        "packaging",
        "ninja",
        "psutil",
        "einops==0.8.2"
    )
    .pip_install(
        "liger-kernel==0.8.4",
        extra_options="--no-deps"
    )
    .pip_install(
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
        extra_options="--no-deps"
    )
    .add_local_dir(
        ".",
        remote_path="/workspace/miniple",
        ignore=[
            ".git",
            "__pycache__",
            ".venv",
            "data",
            "runs",
            "*.pt"
        ]
    )
)
volume = modal.Volume.from_name(
    "miniple-data",
    create_if_missing=True
)

@app.function(
    image=image,
    volumes={"/storage": volume},
    cpu=4,
    memory=8192,
    timeout=7200
)


def download_training_data():
    import shutil
    from pathlib import Path

    root = Path("/workspace/miniple")
    source = root / "data/ultrafineweb_3b"
    destination = Path("/storage/ultrafineweb_3b")


    import tempfile

    root.joinpath("data").mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(dir=root / "data") as tmp:
        test = Path(tmp) / "test.part"
        test.write_text("test")
        import os
        os.link(test, Path(tmp) / "test.complete")

    print("Filesystem check passed!")


    if destination.exists():
        raise FileExistsError(
            "Dataset already exists in storage. Check it before overwriting."
        )

    # Download the dataset onto Modal's normal disk
    subprocess.run(
        ["python", "scripts/download_data.py"],
        cwd=root,
        check=True
    )

    # Validate the downloaded dataset
    subprocess.run(
        [
            "python", "train.py",
            "--data-dir", str(source),
            "--validate-data-only"
        ],
        cwd=root,
        check=True
    )

    # Verify the canonical hashes
    subprocess.run(
        ["sha256sum", "--check",
         "../../baselines/3b/data.sha256"],
        cwd=source,
        check=True
    )

    # Copy the verified dataset to persistent storage
    print("Copying dataset to persistent storage...")
    shutil.copytree(source, destination)

    # Verify the persistent copy
    subprocess.run(
        ["sha256sum", "--check",
         str(root / "baselines/3b/data.sha256")],
        cwd=destination,
        check=True
    )

    volume.commit()

    print("Training dataset downloaded and verified!")

@app.function(
    image=image,
    volumes={"/storage": volume},
    cpu=2,
    memory=4096,
    timeout=1800
)
def download_checkpoint():
    import shutil
    from pathlib import Path

    root = Path("/workspace/miniple")

    subprocess.run(
        ["python", "scripts/download_checkpoints.py",
         "--checkpoint", "3b"],
        cwd=root,
        check=True
    )

    subprocess.run(
        ["python", "scripts/verify_artifacts.py",
         "--checkpoints", "3b"],
        cwd=root,
        check=True
    )

    destination = Path("/storage/checkpoints/3b")
    destination.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        root / "baselines/3b/final_l3_mix.pt",
        destination / "final_l3_mix.pt"
    )

    volume.commit()

    print("3B checkpoint downloaded and verified!")

@app.function(
    image=image,
    volumes={"/storage": volume},
    gpu="A10",
    cpu=4,
    memory=16384,
    timeout=1800
)
def evaluate_checkpoint():
    subprocess.run(
        [
            "python", "scripts/evaluate_loss.py",
            "--checkpoint",
            "/storage/checkpoints/3b/final_l3_mix.pt",
            "--data-dir", "baselines/validation",
            "--batch-size", "20",
            "--out", "/storage/reference_3b_validation.json"
        ],
        cwd="/workspace/miniple",
        check=True
    )

    volume.commit()

    print("Baseline evaluation complete!")

@app.function(
    image=image,
    volumes={"/storage": volume},
    gpu="A10",
    cpu=4,
    memory=16384,
    timeout=21600
)
def train_model(
    run_name: str,
    pilot_steps: int,
    lr: float,
    muon_lr: float,
    warmup_tokens: int,
    resume: str = ""
):
    import shutil
    import sys
    from pathlib import Path

    root = Path("/workspace/miniple")
    out_dir = root / "runs" / run_name
    destination = Path("/storage/runs") / run_name

    if destination.exists():
        raise FileExistsError(
            f"Experiment already exists: {run_name}"
        )

    destination.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    command = [
        sys.executable, "-u", "train.py",
        "--data-dir", "/storage/ultrafineweb_3b",
        "--out-dir", str(out_dir),
        "--pilot-steps", str(pilot_steps),
        "--micro-batch", "20",
        "--grad-accum", "4",
        "--seq-len", "2048",
        "--lr", str(lr),
        "--muon-lr", str(muon_lr),
        "--warmup-tokens", str(warmup_tokens),
        "--attn", "flash",
        "--loss-backend", "liger",
        "--dtype", "bf16",
        "--sampled-softmax", "pr360",
        "--full-softmax-at-decay",
        "--compile",
        "--compile-mode", "max-autotune-no-cudagraphs",
        "--log-interval", "10",
        "--eval-interval", "250",
        "--eval-sequences", "128",
        "--save-interval", "250",
        "--seed", "1337"
    ]
    if resume:
        if not Path(resume).is_file():
            raise FileNotFoundError(resume)

        command.extend(["--resume", resume])

    try:
        with open(out_dir / "train.log", "w") as log:
            process = subprocess.Popen(
                command,
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            for line in process.stdout:
                print(line, end="")
                log.write(line)
                log.flush()

            if process.wait() != 0:
                raise RuntimeError("Training failed")

        subprocess.run(
            [sys.executable, "loss_plots.py", str(out_dir)],
            cwd=root,
            check=True
        )

    finally:
        shutil.copytree(
            out_dir, destination, dirs_exist_ok=True
        )
        volume.commit()


@app.local_entrypoint()
def main(
    run_name: str = "pilot_baseline",
    pilot_steps: int = 1830,
    lr: float = 0.0006,
    muon_lr: float = 0.0008,
    warmup_tokens: int = 10000000,
    resume: str = ""
):
    call = train_model.spawn(
        run_name,
        pilot_steps,
        lr,
        muon_lr,
        warmup_tokens,
        resume
    )

    print(f"Training submitted: {call.object_id}")
    