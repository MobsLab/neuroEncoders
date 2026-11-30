#!/usr/bin/env python
import fnmatch
import gc
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import psutil

from neuroencoders.utils.MOBS_Functions import path_for_experiments_df

win_values = [
    [0.036, 0.108],
    [0.036, 0.108, 0.252],
    [0.504],
    # [0.036],
    # [0.036, 0.108, 0.252, 0.504],
]

win_values = [
    # [0.036],
    [0.036, 0.108],
    # [0.108, 0.252],
    # [0.504],
    # [0.036, 0.108, 0.252, 0.504],
]  # only kept for new dataset

# Mice name
mice_nb = [
    "M1199_PAG",
    "M994_PAG",
    "M1182_PAG",
    "M1239_PAG",
    "M1162_PAG",
    "M1186_PAG",
    "M905_PAG",
    "M1239_MFB",
    "M1162_MFB",
    "M1117_MFB",
    "M1168_MFB",
    "M1199_MFB",
    "M1230_Known",
    "M1230_Novel",
    "M1199_reversal",
    "M1334_MFB",
    "M1317MFB",
    "M1257MFB",
    "M1161PAG",
    "M1124PAG",
    "M1336_known",
    "M1334_Known",
    "M1168_Novel",
    "M1161_Novel",
    "M1336_MFB",
    "M1281_MFB",
    "M994_reversal",
    "M906_PAG",
    "M911_PAG",
    "M1168_PAG",
    "M1117_PAG",
    "M1223_MFB",
    "M912_PAG",
    "M1182_MFB",
    "M1161_MFB",
    "M1230_PAG",
]

####
nameExp = "highmask_high_speed_mask_posandheaddirection_contrastiveLoss_DenseLayer"
nameExp = "more_windows_loweri_speed_multi_token_high_dim_factor_high_embedding"
nameExp = (
    "random_padding_more_windows_lower_speed_multi_token_high_dim_factor_high_embedding"
)
nameExp = "leaking_VQ_random_padding_more_windows_lower_dim_multi_token"
nameExp = "VAE_leaking_VQ_random_padding_more_windows_lower_dim_multi_token"
nameExp = "higher_dim_safe_kl_dropout_normalized_selfAttention_OrdinalVAE_leaking_VQ_more_windows"
nbEpochs = str(50)
run_ann = True
target = "PosAndHeadDirection"
target_bayes = "pos"
phase = "pre"
useStridingFactor = True
stridingFactor = 4
if useStridingFactor:
    nameExp = f"STRIDE_{stridingFactor}_{nameExp}"


def check_memory_usage():
    """Monitor memory usage and print warnings if getting high"""
    memory = psutil.virtual_memory()
    if memory.percent > 80:
        print(f"WARNING: Memory usage at {memory.percent:.1f}%")
        return True
    return False


def cleanup_memory():
    """Force garbage collection and print memory stats"""
    gc.collect()
    memory = psutil.virtual_memory()
    print(f"Memory usage after cleanup: {memory.percent:.1f}%")


def process_directory(
    dir,
    win,
    force,
    redo,
    lstmAndTransfo=False,
    run_ann=True,
    run_bayes=False,
    sleep=False,
):
    xml_file = None
    for pattern in [
        "*SpikeRef*.xml",
        f"*{os.path.basename(dir)[:4]}*.xml",
        f"*{os.path.basename(os.path.dirname(dir))[:4]}*.xml",
        "*amplifier*.xml",
        "*.xml",
    ]:
        xml_file = next(
            (
                os.path.join(dir, f)
                for f in os.listdir(dir)
                if f.endswith(".xml")
                and not (f.endswith("_fil.xml") or "filtered" in f)
                and fnmatch.fnmatch(f, pattern)
            ),
            None,
        )
        if xml_file:
            break

    if not xml_file:
        print(f"No .xml file found in {dir}")
        return None, None

    win_val = win if not isinstance(win, list) else max(win)
    win_ms = int(round(win_val * 1000))

    exp_root = os.path.join(dir, nameExp)
    lstm_root = os.path.join(dir, f"{nameExp}_LSTM")
    transfo_root = os.path.join(dir, f"{nameExp}_Transformer")

    def exp_path(*parts: str) -> str:
        return os.path.join(exp_root, *parts)

    def transfo_path(*parts: str) -> str:
        return os.path.join(transfo_root, *parts)

    def result_ready(result_dir: str, suffix: str = "", is_bayes: bool = False) -> bool:
        prefix = "bayes_" if is_bayes else ""
        return os.path.exists(
            os.path.join(result_dir, f"{prefix}featurePred{suffix}.csv")
        )

    main_result_dir = exp_path("results", str(win_ms))
    lstm_result_dir = os.path.join(lstm_root, "results", str(win_ms))
    transformer_result_dir = transfo_path("results", str(win_ms))

    sleep_base_dir = transfo_path("results_Sleep", str(win_ms))
    sleep_result_dir = os.path.join(sleep_base_dir, "PostSleep")
    presleep_result_dir = os.path.join(sleep_base_dir, "PreSleep")
    baselinesleep_result_dir = os.path.join(sleep_base_dir, "BaselineSleep")

    small_sleep_base_dir = transfo_path("results_Sleep", f"36_by_{win_ms}")
    small_presleep_result_dir = os.path.join(small_sleep_base_dir, "PreSleep")
    small_baselinesleep_result_dir = os.path.join(small_sleep_base_dir, "BaselineSleep")

    summary_card_path = transfo_path("figures", f"summary_id_card_{win_ms}ms.pdf")
    suffixes = ("", f"_{phase}", "_training")

    def has_ann_artifacts() -> bool:
        """True if ANN predictions / timeStepsPred exist on disk (ignores `force` so Bayes-only knows ANN ran)."""
        model_dir = lstm_result_dir if lstmAndTransfo else transformer_result_dir
        return any(
            result_ready(result_dir, suffix, is_bayes=False)
            or os.path.exists(os.path.join(result_dir, f"timeStepsPred{suffix}.csv"))
            for result_dir in (main_result_dir, model_dir)
            for suffix in suffixes
        )

    def has_ready_outputs(is_bayes: bool) -> bool:
        model_dir = lstm_result_dir if lstmAndTransfo else transformer_result_dir

        has_prediction = any(
            result_ready(result_dir, suffix, is_bayes=is_bayes)
            for result_dir in (main_result_dir, model_dir)
            for suffix in suffixes
        )
        if not has_prediction or force:
            return False

        if (
            not is_bayes
            and not lstmAndTransfo
            and not os.path.exists(summary_card_path)
        ):
            return False

        if not sleep:
            return True

        has_sleep = result_ready(sleep_result_dir, "", is_bayes=is_bayes) and (
            result_ready(presleep_result_dir, "", is_bayes=is_bayes)
            or result_ready(baselinesleep_result_dir, "", is_bayes=is_bayes)
        )
        has_small_sleep = is_bayes or (
            win_ms == 36
            or (
                result_ready(small_presleep_result_dir, "", is_bayes=is_bayes)
                or result_ready(small_baselinesleep_result_dir, "", is_bayes=is_bayes)
            )
        )
        return has_sleep and has_small_sleep

    ann_exists = has_ann_artifacts()
    ann_ready = has_ready_outputs(is_bayes=False)
    bayes_ready = run_bayes and has_ready_outputs(is_bayes=True)

    if ann_ready:
        print(f"featurePred+-{phase}.csv already exists in {dir}.")
    if bayes_ready:
        print(f"bayes_featurePred+-{phase}.csv already exists in {dir}.")

    want_ann = run_ann and not ann_ready
    # Only run Bayes if ANN results exist on disk (or ANN is scheduled right before it)
    can_run_bayes = ann_exists or want_ann
    want_bayes = run_bayes and not lstmAndTransfo and not bayes_ready and can_run_bayes

    if run_bayes and not can_run_bayes:
        print(
            f"Skipping Bayes in {dir}: ANN results (timeStepsPred / featurePred) not found."
        )

    if not want_ann and not want_bayes:
        print(f"Skipping {dir} (outputs already ready).")
        return None, None

    cmd_ann = None
    if want_ann:
        cmd_ann = [
            "/usr/bin/env",
            "/home/mickey/Documents/Theotime/neuroEncoders/.venv/bin/python",
            "/home/mickey/Documents/Theotime/neuroEncoders/neuroEncoder",
            "ann",
            xml_file,
            "--window",
        ]
        windows = win if isinstance(win, list) else [win]
        cmd_ann.extend(map(str, windows))
        cmd_ann.extend(
            [
                "-e",
                nbEpochs,
                "--gpu",
                "--target",
                target,
                "--early_stop",
                "--n_features",
                "32",
                "--dim_factor",
                "4",
                "--n_transformers",
                "2",
                "--loss_type",
                "safe_kl",
                "--plot_id",
                "--multi_token",
            ]
        )
        if lstmAndTransfo:
            cmd_ann += ["--lstm", "--name", nameExp + "_LSTM"]
        else:
            cmd_ann += ["--name", nameExp + "_Transformer"]
        if sleep:
            cmd_ann += ["--test_sleep"]
        if useStridingFactor:
            cmd_ann += ["--striding_factor", str(stridingFactor)]
        else:
            striding_window = max(win) if isinstance(win, list) else win
            cmd_ann += ["--striding", str(striding_window)]
        if redo:
            cmd_ann += ["--redo"]
        if "_test" not in xml_file:
            cmd_ann += ["--phase", phase]

    cmd_bayes = None
    if want_bayes:
        windows = max(win) if isinstance(win, list) else win
        cmd_bayes = [
            "/usr/bin/env",
            "/home/mickey/Documents/Theotime/neuroEncoders/.venv/bin/python",
            "/home/mickey/Documents/Theotime/neuroEncoders/neuroEncoder",
            "bayes",
            xml_file,
            "--n_features",
            "64",
            "--window",
            str(windows),
            "-e",
            nbEpochs,
            "--target",
            target_bayes,
            "--striding",
            str(windows),
            "--name",
            nameExp + "_Transformer",
        ]
        if sleep:
            cmd_bayes += ["--test_sleep"]
        if useStridingFactor:
            cmd_bayes += ["--striding_factor", str(stridingFactor)]
        if redo:
            cmd_bayes += ["--redo"]
        if "_test" not in xml_file:
            cmd_bayes += ["--phase", phase]

    return cmd_ann, cmd_bayes


def run_commands_for_mouse(commands):
    """Run all commands for a single mouse sequentially."""
    for cmd in commands:  # Check memory before running command
        if check_memory_usage():
            print("High memory usage detected, forcing cleanup...")
            cleanup_memory()
            time.sleep(2)
        subprocess.run(cmd)


def run_commands_sequentially(mouse_commands):
    """Run all commands sequentially for all mice."""
    for dir, commands in mouse_commands.items():
        print(f"Processing mouse directory: {dir}")
        for cmd in commands:
            print(f"Running command: {cmd}")
            if check_memory_usage():
                print("High memory usage detected, forcing cleanup...")
                cleanup_memory()
                time.sleep(2)
            subprocess.run(cmd)
            cleanup_memory()
            print(f"Finished command: {cmd}")


def _run_mouse_job(item):
    dir_path, commands = item
    if not commands:
        return dir_path, "skipped"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["NUMBA_NUM_THREADS"] = "1"

    print(f"[START] {dir_path} ({len(commands)} cmd)")
    for cmd in commands:
        while psutil.virtual_memory().percent > 90.0:
            time.sleep(5)
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0:
            print(f"[WARN] Command exited {res.returncode} in {dir_path}")
    print(f"[DONE]  {dir_path}")
    return dir_path, "done"


def run_commands_parallel(mouse_commands, max_workers: int = 24):
    """Run mouse pipelines in parallel across mice (sequentially within each mouse)."""
    non_empty = [(d, cmds) for d, cmds in mouse_commands.items() if cmds]
    print(
        f"Running {len(non_empty)} mouse jobs across {max_workers} parallel workers..."
    )
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(_run_mouse_job, non_empty))


if __name__ == "__main__":
    mode = "sequential"
    force = False
    lstm = False
    redo = "--redo" in sys.argv
    rsync = "--rsync" in sys.argv
    sleep = "--sleep" in sys.argv
    force = "--force" in sys.argv or "--redo" in sys.argv
    lstm = "--lstm" in sys.argv
    bayes_only = "--bayes-only" in sys.argv
    run_bayes = ("--bayes" in sys.argv) or bayes_only
    if bayes_only:
        run_ann = False

    max_workers = 24
    if "--workers" in sys.argv:
        w_idx = sys.argv.index("--workers")
        if w_idx + 1 < len(sys.argv):
            max_workers = int(sys.argv[w_idx + 1])

    if len(sys.argv) < 2:
        print("Usage: python runAllMice.py <mode> [force]")
        print(f"Mode: {mode}")
        print(f"Force: {force}")
        mode = "sequential"

    if len(sys.argv) > 1 and sys.argv[1].lower() == "sequential":
        mode = "sequential"
        print("Running in sequential mode")
    elif len(sys.argv) > 1 and sys.argv[1].lower() == "parallel":
        mode = "parallel"
        print("Running in parallel mode")
    elif len(sys.argv) > 1 and sys.argv[1].lower() == "force":
        force = True
        print("Running with force option")
    elif len(sys.argv) > 1 and sys.argv[1].lower() == "lstm":
        lstm = True
        print("Running with LSTM option")
    elif len(sys.argv) > 2 and sys.argv[2].lower() == "force":
        force = True
    elif len(sys.argv) > 2 and sys.argv[2].lower() == "lstm":
        lstm = True
        print("Running with LSTM and Transformer")

    if len(sys.argv) > 3 and sys.argv[3].lower() == "lstm":
        lstm = True
        print("Running with LSTM and Transformer")

    dirs = [
        os.path.abspath(os.path.expanduser(d))
        for d in os.listdir(".")
        if os.path.isdir(d)
    ]

    PathForExperiments = path_for_experiments_df("Sub", training_name=nameExp)

    # print(f"Found directories: {dirs}")
    mouse_commands = {}
    for directory in dirs:
        if (
            any((mouse in directory or mouse[:-1] in directory) for mouse in mice_nb)
            or not mice_nb
        ):
            if "M1199_MFB" not in directory and "M1230_PAG" not in directory:
                mouse_commands[directory] = []
                for win in win_values:
                    if lstm:
                        for lstmAndTransfo in [False, True]:
                            # print(
                            #     f"Processing {directory} with window {win} and lstmAndTransfo {lstmAndTransfo}"
                            # )
                            cmd_ann, cmd_bayes = process_directory(
                                dir=directory,
                                win=win,
                                force=force,
                                redo=redo,
                                lstmAndTransfo=lstmAndTransfo,
                                run_ann=run_ann,
                                run_bayes=run_bayes,
                                sleep=sleep,
                            )
                            if cmd_ann:
                                mouse_commands[directory].append(cmd_ann)
                            if cmd_bayes:
                                mouse_commands[directory].append(cmd_bayes)
                    else:
                        cmd_ann, cmd_bayes = process_directory(
                            directory,
                            win,
                            force,
                            redo,
                            lstmAndTransfo=False,
                            run_ann=run_ann,
                            run_bayes=run_bayes,
                            sleep=sleep,
                        )
                        if cmd_ann:
                            mouse_commands[directory].append(cmd_ann)
                        if cmd_bayes:
                            mouse_commands[directory].append(cmd_bayes)
            else:
                print(f"Processing dual exps mouse in directory: {directory}")
                list_exps = []
                if any("MFB1" in mouse for mouse in mice_nb):
                    list_exps.append("exp1")
                if any("MFB2" in mouse for mouse in mice_nb):
                    list_exps.append("exp2")
                if not list_exps:
                    list_exps = ["exp1", "exp2"]
                for dirmfb in list_exps:
                    mouse_commands[os.path.join(directory, dirmfb)] = []
                    for win in win_values:
                        cmd_ann, cmd_bayes = process_directory(
                            os.path.join(directory, dirmfb),
                            win,
                            force,
                            redo,
                            run_ann=run_ann,
                            run_bayes=run_bayes,
                            sleep=sleep,
                        )
                        if cmd_ann:
                            mouse_commands[os.path.join(directory, dirmfb)].append(
                                cmd_ann
                            )
                        if cmd_bayes:
                            mouse_commands[os.path.join(directory, dirmfb)].append(
                                cmd_bayes
                            )

            if rsync:
                PathForExperiments["realPath"] = PathForExperiments["path"].apply(
                    lambda x: os.path.realpath(x)
                )
                try:
                    Mouse = PathForExperiments[
                        PathForExperiments["realPath"] == os.path.realpath(directory)
                    ].iloc[0]["name"]
                    print(f"Mouse: {Mouse} from PathForExperiments")
                    SOURCE = os.path.realpath(directory)
                    DESTINATION = PathForExperiments[
                        PathForExperiments["name"] == Mouse
                    ].iloc[0]["network_path"]

                    runNasCMD = [
                        "/usr/bin/env",
                        "/home/mickey/Documents/Theotime/neuroEncoders/.venv/bin/python",
                        "/home/mickey/Documents/Theotime/neuroEncoders/utils/NAS.py",
                        SOURCE,
                        DESTINATION,
                        "--force",
                    ]
                    if "M1199_MFB" not in directory and "M1230_PAG" not in directory:
                        mouse_commands[directory].append(runNasCMD)
                    else:
                        for dirmfb in ["exp1", "exp2"]:
                            mouse_commands[os.path.join(directory, dirmfb)].append(
                                runNasCMD
                            )
                except (IndexError, KeyError) as e:
                    # Exception is expected when mouse directory structure is non-standard
                    # or when mouse is not found in PathForExperiments
                    print(f"Error finding mouse in PathForExperiments: {e}")
        else:
            print(
                f"Skipping directory {directory} as it does not match any mouse in mice_nb"
            )

    if mode == "sequential":
        run_commands_sequentially(mouse_commands)
    elif mode == "parallel":
        run_commands_parallel(mouse_commands)
