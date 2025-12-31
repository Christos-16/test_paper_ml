#!/usr/bin/env python3
"""
🚀 ML Pipeline - Complete IoT Energy Forecasting System
========================================================

Interactive terminal-based system για:
1. Dataset selection
2. Automatic cleaning (αν χρειάζεται)
3. Model selection (17 models διαθέσιμα)
4. Training & evaluation
5. Results visualization

Usage:
    python3 ml_pipeline.py
"""

import os
import sys
import subprocess
import json
from pathlib import Path
from datetime import datetime
import time

# Try to import blessed for terminal UI
try:
    from blessed import Terminal
    HAS_BLESSED = True
except ImportError:
    print("📦 Installing 'blessed' for terminal UI...")
    subprocess.run([sys.executable, "-m", "pip", "install", "blessed", "-q"])
    try:
        from blessed import Terminal
        HAS_BLESSED = True
    except:
        HAS_BLESSED = False

# Base directory
BASE_DIR = Path(__file__).resolve().parent
VENV_PYTHON = BASE_DIR / ".venv" / "bin" / "python3"

# Standard horizons (hardcoded as requested)
HORIZONS = [1, 5, 12]  # H1=5min, H5=25min, H12=60min

# Available models with metadata
AVAILABLE_MODELS = [
    # Fast ML (< 5 min)
    {"name": "Ridge", "key": "ridge", "time": 2, "category": "Linear"},
    {"name": "ElasticNet", "key": "enet", "time": 2, "category": "Linear"},
    {"name": "Naive", "key": "naive", "time": 1, "category": "Baseline"},

    # Medium ML (5-10 min)
    {"name": "CatBoost", "key": "cat", "time": 8, "category": "Gradient Boosting"},
    {"name": "LightGBM", "key": "lgbm", "time": 6, "category": "Gradient Boosting"},
    {"name": "XGBoost", "key": "xgb", "time": 8, "category": "Gradient Boosting"},
    {"name": "RandomForest", "key": "rf", "time": 7, "category": "Ensemble"},
    {"name": "ExtraTrees", "key": "extratrees", "time": 5, "category": "Ensemble"},
    {"name": "KNN", "key": "knn", "time": 4, "category": "Instance-based"},

    # Slow ML (10-20 min)
    {"name": "NGBoost", "key": "ngboost", "time": 18, "category": "Probabilistic"},
    {"name": "Prophet", "key": "prophet", "time": 12, "category": "Statistical"},
    {"name": "SARIMAX", "key": "sarimax", "time": 15, "category": "Statistical"},

    # Deep Learning (20-40 min)
    {"name": "LSTM", "key": "lstm", "time": 30, "category": "RNN"},
    {"name": "GRU", "key": "gru", "time": 25, "category": "RNN"},
    {"name": "BiLSTM", "key": "bilstm", "time": 35, "category": "RNN"},
    {"name": "PatchTST", "key": "patchtst", "time": 30, "category": "Transformer"},
    {"name": "TFT", "key": "tft", "time": 35, "category": "Transformer"},
]


class MLPipeline:
    """Complete ML pipeline orchestrator."""

    def __init__(self):
        self.term = Terminal() if HAS_BLESSED else None
        self.base_dir = BASE_DIR
        self.venv_python = VENV_PYTHON
        self.selected_dataset = None
        self.selected_models = []

    def clear_screen(self):
        """Clear terminal screen."""
        if self.term:
            print(self.term.clear())
        else:
            os.system('clear' if os.name != 'nt' else 'cls')

    def print_header(self, title):
        """Print styled header."""
        width = 80
        print("=" * width)
        print(f"  {title}")
        print("=" * width)
        print()

    def print_section(self, title):
        """Print section divider."""
        print(f"\n{'─' * 80}")
        print(f"  {title}")
        print(f"{'─' * 80}\n")

    def get_available_datasets(self):
        """Scan for available datasets."""
        cleaned_dir = self.base_dir / "cleaned_data"
        if not cleaned_dir.exists():
            return []

        datasets = []
        for dataset_dir in sorted(cleaned_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue

            clean_csv = dataset_dir / "clean_full.csv"
            is_cleaned = clean_csv.exists()

            # Extract readable name
            name = dataset_dir.name.replace("_", " ")

            datasets.append({
                "name": name,
                "short_name": dataset_dir.name,
                "path": dataset_dir,
                "csv_path": clean_csv,
                "is_cleaned": is_cleaned
            })

        return datasets

    def select_dataset(self):
        """Interactive dataset selection."""
        self.clear_screen()
        self.print_header("🗂️  STEP 1: SELECT DATASET")

        datasets = self.get_available_datasets()

        if not datasets:
            print("❌ No datasets found in cleaned_data/")
            print("   Please run data preprocessing first.")
            sys.exit(1)

        print("Available datasets:\n")

        for i, ds in enumerate(datasets, 1):
            status = "✅ Cleaned" if ds["is_cleaned"] else "⚠️  Needs cleaning"
            print(f"  [{i}] {ds['name']}")
            print(f"      Status: {status}")
            print(f"      Path: {ds['path']}")
            print()

        while True:
            try:
                choice = input(f"\nSelect dataset [1-{len(datasets)}]: ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(datasets):
                    self.selected_dataset = datasets[idx]
                    break
                else:
                    print(f"❌ Please enter a number between 1 and {len(datasets)}")
            except (ValueError, KeyboardInterrupt):
                print("\n\n❌ Cancelled by user")
                sys.exit(0)

        print(f"\n✅ Selected: {self.selected_dataset['name']}")
        time.sleep(1)

    def clean_dataset_if_needed(self):
        """Clean dataset if not already cleaned."""
        if self.selected_dataset["is_cleaned"]:
            print(f"\n✅ Dataset already cleaned: {self.selected_dataset['csv_path']}")
            time.sleep(1)
            return

        self.clear_screen()
        self.print_header("🧹 STEP 2: CLEANING DATASET")

        print(f"Dataset: {self.selected_dataset['name']}")
        print(f"Status: ⚠️  Needs cleaning\n")

        response = input("Run cleaning now? [Y/n]: ").strip().lower()

        if response in ['n', 'no']:
            print("\n❌ Cannot proceed without cleaned data")
            sys.exit(1)

        print("\n🚀 Running data cleaning pipeline...")
        print("   (This may take several minutes)\n")

        # TODO: Integrate with actual cleaning script
        # For now, check if script exists
        cleaning_script = self.base_dir / "data_preprocessing.py"  # or whatever it's called

        if not cleaning_script.exists():
            print("❌ Cleaning script not found!")
            print("   Please clean the dataset manually and re-run.")
            sys.exit(1)

        # Run cleaning
        try:
            result = subprocess.run(
                [str(self.venv_python), str(cleaning_script)],
                cwd=str(self.base_dir),
                capture_output=True,
                text=True
            )

            if result.returncode == 0:
                print("✅ Cleaning completed successfully!")
                self.selected_dataset["is_cleaned"] = True
            else:
                print(f"❌ Cleaning failed:")
                print(result.stderr)
                sys.exit(1)
        except Exception as e:
            print(f"❌ Error during cleaning: {e}")
            sys.exit(1)

        time.sleep(2)

    def select_models(self):
        """Interactive model selection with categories."""
        self.clear_screen()
        self.print_header("🤖 STEP 3: SELECT MODELS")

        print("Use space to toggle, 'a' for all, 'n' for none, Enter to confirm\n")

        # Group by category
        categories = {}
        for model in AVAILABLE_MODELS:
            cat = model["category"]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(model)

        # Simple selection (no fancy UI, just checkboxes)
        selected_indices = []

        print("Available models:\n")
        idx = 0
        for cat_name, models in sorted(categories.items()):
            print(f"📁 {cat_name}:")
            for model in models:
                idx += 1
                print(f"  [{idx:2d}] [ ] {model['name']:<15} (~{model['time']:2d} min)")
            print()

        print("Enter model numbers separated by spaces (e.g., '1 4 8 12')")
        print("Or enter 'all' to select all models")

        while True:
            try:
                choice = input(f"\nSelect models [1-{len(AVAILABLE_MODELS)}] or 'all': ").strip().lower()

                if choice == 'all':
                    self.selected_models = AVAILABLE_MODELS.copy()
                    break

                # Parse space-separated numbers
                indices = [int(x) - 1 for x in choice.split()]

                if all(0 <= i < len(AVAILABLE_MODELS) for i in indices):
                    self.selected_models = [AVAILABLE_MODELS[i] for i in indices]
                    break
                else:
                    print(f"❌ Please enter numbers between 1 and {len(AVAILABLE_MODELS)}")
            except (ValueError, KeyboardInterrupt):
                if choice == '':
                    print("\n❌ No models selected!")
                    continue
                print("\n\n❌ Cancelled by user")
                sys.exit(0)

        if not self.selected_models:
            print("\n❌ No models selected!")
            sys.exit(1)

        # Show summary
        total_time = sum(m["time"] for m in self.selected_models)
        print(f"\n✅ Selected {len(self.selected_models)} models")
        print(f"   Estimated total time: ~{total_time} minutes ({total_time/60:.1f} hours)")

        for model in self.selected_models:
            print(f"     • {model['name']} ({model['category']})")

        input("\nPress Enter to continue...")

    def confirm_and_run(self):
        """Show summary and confirm before running."""
        self.clear_screen()
        self.print_header("📋 SUMMARY & CONFIRMATION")

        print("Configuration:")
        print(f"  Dataset:  {self.selected_dataset['name']}")
        print(f"  CSV:      {self.selected_dataset['csv_path']}")
        print(f"  Models:   {len(self.selected_models)} selected")
        print(f"  Horizons: H{HORIZONS[0]}, H{HORIZONS[1]}, H{HORIZONS[2]}")
        print()

        print("Models to run:")
        for i, model in enumerate(self.selected_models, 1):
            print(f"  {i:2d}. {model['name']:<15} (~{model['time']:2d} min, {model['category']})")

        total_time = sum(m["time"] for m in self.selected_models)
        print(f"\n⏱️  Estimated total time: ~{total_time} minutes ({total_time/60:.1f} hours)")
        print()

        response = input("Proceed with training? [Y/n]: ").strip().lower()

        if response in ['n', 'no']:
            print("\n❌ Cancelled by user")
            sys.exit(0)

        print("\n🚀 Starting experiments...\n")
        time.sleep(1)

    def run_experiments(self):
        """Run selected models sequentially."""
        results = []

        for i, model in enumerate(self.selected_models, 1):
            self.print_section(f"Running {i}/{len(self.selected_models)}: {model['name']}")

            print(f"Model: {model['name']}")
            print(f"Category: {model['category']}")
            print(f"Estimated time: ~{model['time']} minutes")
            print()

            # Prepare output directory
            output_suffix = f"{model['key']}_h{'_h'.join(map(str, HORIZONS))}"
            output_dir = self.base_dir / "ml_results_multi_horizon" / output_suffix

            # Prepare log file
            log_dir = self.base_dir / "experiment_logs"
            log_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"{output_suffix}_{timestamp}.log"

            # Build command
            cmd = [
                str(self.venv_python),
                str(self.base_dir / "analysis" / "walkforward_backtest.py"),
                "--clean-csv", str(self.selected_dataset["csv_path"]),
                "--timestamp-col", "timestamp",
                "--horizons"] + [str(h) for h in HORIZONS] + [
                "--n-folds", "3",
                "--train-ratio", "0.60",
                "--val-ratio", "0.10",
                "--test-ratio", "0.30",
                "--output-dir", str(output_dir),
                "--model", model["key"]
            ]

            print(f"Command: {' '.join(cmd[:5])}... --model {model['key']}")
            print(f"Log file: {log_file}")
            print(f"\nTraining started at {datetime.now().strftime('%H:%M:%S')}")
            print("─" * 80)

            start_time = datetime.now()

            # Run command
            with open(log_file, "w") as f:
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Start time: {start_time}\n\n")
                f.flush()

                try:
                    # Show live output
                    process = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1
                    )

                    # Stream output
                    for line in process.stdout:
                        print(line, end='')
                        f.write(line)
                        f.flush()

                    process.wait()

                    end_time = datetime.now()
                    duration = (end_time - start_time).total_seconds() / 60

                    if process.returncode == 0:
                        print(f"\n{'─' * 80}")
                        print(f"✅ SUCCESS: {model['name']} completed in {duration:.1f} minutes")
                        f.write(f"\n\n✅ SUCCESS - Duration: {duration:.1f} minutes\n")

                        results.append({
                            "model": model["name"],
                            "status": "success",
                            "duration": duration,
                            "output_dir": output_dir
                        })
                    else:
                        print(f"\n{'─' * 80}")
                        print(f"❌ FAILED: {model['name']} (exit code {process.returncode})")
                        f.write(f"\n\n❌ FAILED - Exit code: {process.returncode}\n")

                        results.append({
                            "model": model["name"],
                            "status": "failed",
                            "duration": duration
                        })

                except KeyboardInterrupt:
                    print(f"\n\n⚠️  Interrupted by user")
                    f.write(f"\n\n⚠️  Interrupted by user\n")
                    process.kill()

                    response = input("\nContinue with remaining models? [y/N]: ").strip().lower()
                    if response != 'y':
                        print("\n❌ Stopping all experiments")
                        return results

                    results.append({
                        "model": model["name"],
                        "status": "interrupted"
                    })

                except Exception as e:
                    print(f"\n❌ ERROR: {model['name']}")
                    print(f"   {str(e)}")
                    f.write(f"\n\n❌ ERROR: {str(e)}\n")

                    results.append({
                        "model": model["name"],
                        "status": "error",
                        "error": str(e)
                    })

            print()
            time.sleep(1)

        return results

    def show_results(self, results):
        """Display final results summary."""
        self.clear_screen()
        self.print_header("📊 RESULTS SUMMARY")

        print(f"Dataset: {self.selected_dataset['name']}\n")

        success_count = sum(1 for r in results if r["status"] == "success")
        failed_count = sum(1 for r in results if r["status"] == "failed")

        print(f"Total models: {len(results)}")
        print(f"  ✅ Success: {success_count}")
        print(f"  ❌ Failed:  {failed_count}")
        print()

        print("Individual results:\n")
        for r in results:
            status_icon = {
                "success": "✅",
                "failed": "❌",
                "interrupted": "⚠️",
                "error": "❌"
            }.get(r["status"], "❓")

            duration_str = f"({r['duration']:.1f} min)" if "duration" in r else ""
            print(f"  {status_icon} {r['model']:<15} {duration_str}")

        print()

        if success_count > 0:
            print("✅ Results saved to: ml_results_multi_horizon/")
            print("📄 Logs saved to: experiment_logs/")
            print()
            print("Next steps:")
            print("  1. Compare results: Check summary_h*.csv files")
            print("  2. View metrics: Check avg_metrics.csv")
            print("  3. Analyze: Generate comparison plots")
        else:
            print("⚠️  No successful runs. Check logs in experiment_logs/")

    def run(self):
        """Main pipeline execution."""
        try:
            self.clear_screen()
            self.print_header("🚀 ML PIPELINE - IoT Energy Forecasting")

            print("Welcome to the complete ML pipeline!")
            print()
            print("This system will guide you through:")
            print("  1. Dataset selection")
            print("  2. Data cleaning (if needed)")
            print("  3. Model selection (17 models available)")
            print("  4. Training & evaluation")
            print("  5. Results summary")
            print()

            input("Press Enter to start...")

            # Step 1: Select dataset
            self.select_dataset()

            # Step 2: Clean if needed
            self.clean_dataset_if_needed()

            # Step 3: Select models
            self.select_models()

            # Step 4: Confirm
            self.confirm_and_run()

            # Step 5: Run experiments
            results = self.run_experiments()

            # Step 6: Show results
            self.show_results(results)

            print("\n🎉 Pipeline completed!")

        except KeyboardInterrupt:
            print("\n\n❌ Cancelled by user")
            sys.exit(0)
        except Exception as e:
            print(f"\n\n❌ Unexpected error: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    pipeline = MLPipeline()
    pipeline.run()
